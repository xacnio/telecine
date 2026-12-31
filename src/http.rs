//! A small HTTP/1.1 client for playlists and segments: GET only, kept-alive
//! connections, chunked bodies handed out as they arrive, redirects.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::error::{Error, Result};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const READ_TIMEOUT: Duration = Duration::from_secs(20);
const REDIRECTS: usize = 10;
/// Idle connections kept for reuse.
const IDLE: usize = 4;

trait Stream: Read + Write + Send {}
impl<T: Read + Write + Send> Stream for T {}

type Connection = BufReader<Box<dyn Stream>>;
/// Connections waiting for their next request, by host.
type Idle = Arc<Mutex<Vec<(String, Connection)>>>;

/// An `http://` or `https://` address taken apart.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Address {
    pub tls: bool,
    pub host: String,
    pub port: u16,
    /// The path and query, from the first `/`.
    pub target: String,
}

impl Address {
    pub fn parse(url: &str) -> Result<Self> {
        let bad = || Error::Unsupported(format!("not an http:// or https:// address: {url}"));
        let (tls, rest) = if let Some(rest) = strip_prefix_ignore_case(url, "https://") {
            (true, rest)
        } else if let Some(rest) = strip_prefix_ignore_case(url, "http://") {
            (false, rest)
        } else {
            return Err(bad());
        };
        let rest = rest.split('#').next().unwrap_or_default();
        let (authority, target) = match rest.find(['/', '?']) {
            Some(i) if rest.as_bytes()[i] == b'?' => (&rest[..i], format!("/{}", &rest[i..])),
            Some(i) => (&rest[..i], rest[i..].to_string()),
            None => (rest, "/".to_string()),
        };
        // Credentials in the address aren't sent.
        let authority = authority.rsplit('@').next().unwrap_or_default();
        let default = if tls { 443 } else { 80 };
        let (host, port) = match authority.strip_prefix('[') {
            // An IPv6 literal.
            Some(rest) => {
                let (host, after) = rest.split_once(']').ok_or_else(bad)?;
                let port = after.strip_prefix(':').map(|p| p.parse().map_err(|_| bad())).transpose()?;
                (host, port.unwrap_or(default))
            }
            None => match authority.split_once(':') {
                Some((host, port)) => (host, port.parse().map_err(|_| bad())?),
                None => (authority, default),
            },
        };
        if host.is_empty() {
            return Err(bad());
        }
        Ok(Self { tls, host: host.to_string(), port, target })
    }

    fn key(&self) -> String {
        format!("{}:{}:{}", self.tls, self.host, self.port)
    }

    fn host_header(&self) -> String {
        let host = if self.host.contains(':') { format!("[{}]", self.host) } else { self.host.clone() };
        if self.port == if self.tls { 443 } else { 80 } { host } else { format!("{host}:{}", self.port) }
    }
}

fn strip_prefix_ignore_case<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    text.get(..prefix.len()).filter(|head| head.eq_ignore_ascii_case(prefix)).map(|_| &text[prefix.len()..])
}

/// `reference` resolved against `base`, as a browser resolves a link.
pub(crate) fn join(base: &str, reference: &str) -> String {
    let reference = reference.trim();
    if reference.contains("://") && reference.split("://").next().is_some_and(|s| s.chars().all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c))) {
        return reference.to_string();
    }
    let scheme_end = base.find("://").map_or(0, |i| i + 3);
    let scheme = &base[..scheme_end];
    if let Some(rest) = reference.strip_prefix("//") {
        return format!("{scheme}{rest}");
    }
    let after = &base[scheme_end..];
    let origin_end = scheme_end + after.find(['/', '?', '#']).unwrap_or(after.len());
    let origin = &base[..origin_end];
    let base_path = base[origin_end..].split(['?', '#']).next().unwrap_or_default();
    if reference.is_empty() {
        return base.split('#').next().unwrap_or_default().to_string();
    }
    if reference.starts_with('?') {
        return format!("{origin}{base_path}{reference}");
    }
    let (path, query) = match reference.find(['?', '#']) {
        Some(i) => (&reference[..i], &reference[i..]),
        None => (reference, ""),
    };
    let joined = if path.starts_with('/') {
        path.to_string()
    } else {
        let dir = &base_path[..base_path.rfind('/').map_or(0, |i| i + 1)];
        format!("{}{path}", if dir.is_empty() { "/" } else { dir })
    };
    // Dot segments out.
    let mut parts: Vec<&str> = Vec::new();
    let segments: Vec<&str> = joined.split('/').collect();
    for (i, part) in segments.iter().enumerate() {
        match *part {
            "." => {
                if i == segments.len() - 1 {
                    parts.push("");
                }
            }
            ".." => {
                if parts.len() > 1 {
                    parts.pop();
                }
                if i == segments.len() - 1 {
                    parts.push("");
                }
            }
            _ => parts.push(part),
        }
    }
    let mut path = parts.join("/");
    if !path.starts_with('/') {
        path.insert(0, '/');
    }
    format!("{origin}{path}{query}")
}

/// Connections kept open between requests, shared by the threads of one reader.
#[derive(Clone)]
pub(crate) struct Client {
    user_agent: Arc<str>,
    idle: Idle,
}

impl Client {
    pub fn new(user_agent: &str) -> Self {
        Self { user_agent: user_agent.into(), idle: Arc::default() }
    }

    /// Asks for `url`, or its bytes `range` (first byte, count), following
    /// redirects. Any status comes back; the caller judges it.
    pub fn get(&self, url: &str, range: Option<(u64, u64)>) -> Result<Response> {
        let mut url = url.to_string();
        for _ in 0..=REDIRECTS {
            let response = self.once(&url, range)?;
            if matches!(response.status, 301 | 302 | 303 | 307 | 308)
                && let Some(location) = response.header("location")
            {
                url = join(&url, location);
                continue;
            }
            return Ok(response);
        }
        Err(Error::Io(std::io::Error::other(format!("too many redirects from {url}"))))
    }

    /// Reads all of `url`, which must answer 200 (or 206 for a range).
    pub fn bytes(&self, url: &str, range: Option<(u64, u64)>) -> Result<Vec<u8>> {
        let mut response = self.get(url, range)?;
        response.ok(url)?;
        let mut body = Vec::new();
        response.body.read_to_end(&mut body)?;
        Ok(body)
    }

    fn once(&self, url: &str, range: Option<(u64, u64)>) -> Result<Response> {
        let address = Address::parse(url)?;
        let key = address.key();
        let reused = {
            let mut idle = self.idle.lock().unwrap();
            idle.iter().position(|(k, _)| *k == key).map(|i| idle.remove(i).1)
        };
        let mut request = format!(
            "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: {}\r\nAccept: */*\r\nAccept-Encoding: identity\r\nConnection: keep-alive\r\n",
            address.target,
            address.host_header(),
            self.user_agent
        );
        if let Some((first, count)) = range {
            request.push_str(&format!("Range: bytes={first}-{}\r\n", first + count.max(1) - 1));
        }
        request.push_str("\r\n");
        // A kept connection the server has closed fails at once: a new one is tried.
        if let Some(connection) = reused
            && let Ok(response) = self.exchange(connection, &request, &key)
        {
            return Ok(response);
        }
        self.exchange(connect(&address)?, &request, &key)
    }

    fn exchange(&self, mut connection: Connection, request: &str, key: &str) -> Result<Response> {
        connection.get_mut().write_all(request.as_bytes())?;
        connection.get_mut().flush()?;
        let mut line = String::new();
        if connection.read_line(&mut line)? == 0 {
            return Err(Error::Io(std::io::ErrorKind::UnexpectedEof.into()));
        }
        let status = line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| Error::Io(std::io::Error::other(format!("not an HTTP answer: {}", line.trim()))))?;
        let mut headers = Vec::new();
        loop {
            line.clear();
            if connection.read_line(&mut line)? == 0 {
                return Err(Error::Io(std::io::ErrorKind::UnexpectedEof.into()));
            }
            let text = line.trim_end();
            if text.is_empty() {
                break;
            }
            if let Some((name, value)) = text.split_once(':') {
                headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
            }
        }
        let header = |name: &str| headers.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str());
        let close = header("connection").is_some_and(|v| v.eq_ignore_ascii_case("close"));
        let mode = if header("transfer-encoding").is_some_and(|v| v.to_ascii_lowercase().contains("chunked")) {
            Mode::Chunked { left: 0, done: false }
        } else if let Some(length) = header("content-length").and_then(|v| v.parse().ok()) {
            Mode::Length(length)
        } else if status == 204 || status == 304 {
            Mode::Length(0)
        } else {
            Mode::Close
        };
        let keep = (!close && !matches!(mode, Mode::Close)).then(|| (self.idle.clone(), key.to_string()));
        let mut body = Body { connection: Some(connection), mode, keep };
        body.finish_if_done();
        Ok(Response { status, headers, body })
    }
}

fn connect(address: &Address) -> Result<Connection> {
    let mut last = None;
    for addr in (address.host.as_str(), address.port).to_socket_addrs()? {
        match TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT) {
            Ok(tcp) => {
                tcp.set_read_timeout(Some(READ_TIMEOUT))?;
                tcp.set_write_timeout(Some(READ_TIMEOUT))?;
                tcp.set_nodelay(true)?;
                let stream: Box<dyn Stream> = if address.tls { tls(&address.host, tcp)? } else { Box::new(tcp) };
                return Ok(BufReader::with_capacity(64 << 10, stream));
            }
            Err(err) => last = Some(err),
        }
    }
    Err(Error::Io(last.unwrap_or_else(|| std::io::Error::other(format!("{} has no address", address.host)))))
}

fn tls(host: &str, tcp: TcpStream) -> Result<Box<dyn Stream>> {
    let connector = native_tls::TlsConnector::new().map_err(|e| Error::Unsupported(format!("TLS: {e}")))?;
    let stream = connector.connect(host, tcp).map_err(|e| Error::Io(std::io::Error::other(format!("TLS: {e}"))))?;
    Ok(Box::new(stream))
}

pub(crate) struct Response {
    pub status: u16,
    headers: Vec<(String, String)>,
    pub body: Body,
}

impl Response {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }

    /// An error unless the server answered with the content.
    pub fn ok(&self, url: &str) -> Result<()> {
        match self.status {
            200..=299 => Ok(()),
            status => Err(Error::Io(std::io::Error::other(format!("HTTP {status} from {url}")))),
        }
    }
}

enum Mode {
    Length(u64),
    Chunked { left: u64, done: bool },
    Close,
}

/// A response's body, read as it arrives. Read to its end, its connection
/// goes back for the next request.
pub(crate) struct Body {
    connection: Option<Connection>,
    mode: Mode,
    keep: Option<(Idle, String)>,
}

impl Body {
    fn finish_if_done(&mut self) {
        let done = match self.mode {
            Mode::Length(left) => left == 0,
            Mode::Chunked { done, .. } => done,
            Mode::Close => false,
        };
        if done
            && let Some(connection) = self.connection.take()
            && let Some((idle, key)) = self.keep.take()
        {
            let mut idle = idle.lock().unwrap();
            if idle.len() >= IDLE {
                idle.remove(0);
            }
            idle.push((key, connection));
        }
    }

    fn chunk_size(connection: &mut Connection) -> std::io::Result<u64> {
        let mut line = String::new();
        if connection.read_line(&mut line)? == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        let size = line.trim().split(';').next().unwrap_or_default();
        u64::from_str_radix(size.trim(), 16).map_err(|_| std::io::Error::other("bad chunk size"))
    }
}

impl Read for Body {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let Some(connection) = self.connection.as_mut() else { return Ok(0) };
        let n = match &mut self.mode {
            Mode::Length(left) => {
                if *left == 0 {
                    return Ok(0);
                }
                let want = buf.len().min(*left as usize);
                let n = connection.read(&mut buf[..want])?;
                if n == 0 {
                    return Err(std::io::ErrorKind::UnexpectedEof.into());
                }
                *left -= n as u64;
                n
            }
            Mode::Chunked { left, done } => {
                if *done {
                    return Ok(0);
                }
                if *left == 0 {
                    let size = Self::chunk_size(connection)?;
                    if size == 0 {
                        // Trailers up to the empty line.
                        let mut line = String::new();
                        loop {
                            line.clear();
                            if connection.read_line(&mut line)? == 0 || line.trim().is_empty() {
                                break;
                            }
                        }
                        *done = true;
                        self.finish_if_done();
                        return Ok(0);
                    }
                    *left = size;
                }
                let want = buf.len().min(*left as usize);
                let n = connection.read(&mut buf[..want])?;
                if n == 0 {
                    return Err(std::io::ErrorKind::UnexpectedEof.into());
                }
                *left -= n as u64;
                if *left == 0 {
                    let mut end = [0u8; 2];
                    connection.read_exact(&mut end)?;
                }
                n
            }
            Mode::Close => connection.read(buf)?,
        };
        self.finish_if_done();
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_addresses() {
        let a = Address::parse("https://Host.example:8443/a/b.m3u8?x=1#f").unwrap();
        assert_eq!((a.tls, a.host.as_str(), a.port, a.target.as_str()), (true, "Host.example", 8443, "/a/b.m3u8?x=1"));
        let a = Address::parse("http://h?x").unwrap();
        assert_eq!((a.port, a.target.as_str()), (80, "/?x"));
        let a = Address::parse("HTTP://[::1]:9000/p").unwrap();
        assert_eq!((a.host.as_str(), a.port, a.host_header()), ("::1", 9000, "[::1]:9000".to_string()));
        assert!(Address::parse("rtmp://h/x").is_err());
    }

    #[test]
    fn joins_links() {
        let base = "https://cdn.example/live/a/index.m3u8?token=1";
        assert_eq!(join(base, "seg1.ts"), "https://cdn.example/live/a/seg1.ts");
        assert_eq!(join(base, "../b/seg.ts?x=2"), "https://cdn.example/live/b/seg.ts?x=2");
        assert_eq!(join(base, "/root.ts"), "https://cdn.example/root.ts");
        assert_eq!(join(base, "//other.example/x.ts"), "https://other.example/x.ts");
        assert_eq!(join(base, "http://abs.example/y.ts"), "http://abs.example/y.ts");
        assert_eq!(join("https://h.example", "a.ts"), "https://h.example/a.ts");
        assert_eq!(join(base, "./c/./d.ts"), "https://cdn.example/live/a/c/d.ts");
    }
}
