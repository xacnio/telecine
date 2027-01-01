//! Publishing to an RTMP server: the handshake, chunking, and the few AMF0
//! commands a publisher needs. `rtmps://` runs over TLS with the system's
//! certificate store.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

use crate::VideoCodec;
use crate::error::{Error, Result};

const TIMEOUT: Duration = Duration::from_secs(10);
const CHUNK_SIZE: usize = 4096;

const SET_CHUNK_SIZE: u8 = 1;
const ACK: u8 = 3;
const USER_CONTROL: u8 = 4;
const WINDOW_ACK_SIZE: u8 = 5;
pub(crate) const AUDIO: u8 = 8;
pub(crate) const VIDEO: u8 = 9;
pub(crate) const DATA: u8 = 18;
const COMMAND: u8 = 20;

/// Chunk stream ids.
const CS_CONTROL: u32 = 2;
const CS_COMMAND: u32 = 3;
const CS_AUDIO: u32 = 4;
const CS_VIDEO: u32 = 6;
const CS_DATA: u32 = 5;

/// An `rtmp[s]://host[:port]/app/key` address. As ffmpeg reads it, a path of
/// three or more parts keeps its first two as the app.
#[derive(Debug, PartialEq)]
pub(crate) struct Url {
    pub tls: bool,
    pub host: String,
    pub port: u16,
    pub app: String,
    pub key: String,
}

impl Url {
    pub fn parse(url: &str) -> Result<Self> {
        let bad = || Error::Unsupported(format!("not an RTMP address: {}", redact(url)));
        let (tls, rest) = if let Some(rest) = url.strip_prefix("rtmps://") {
            (true, rest)
        } else if let Some(rest) = url.strip_prefix("rtmp://") {
            (false, rest)
        } else {
            return Err(bad());
        };
        let (authority, path) = rest.split_once('/').ok_or_else(bad)?;
        let (host, port) = match authority.rsplit_once(':') {
            Some((host, port)) => (host, port.parse().map_err(|_| bad())?),
            None => (authority, if tls { 443 } else { 1935 }),
        };
        let parts: Vec<&str> = path.splitn(3, '/').collect();
        let (app, key) = match parts.as_slice() {
            [app, key] => (app.to_string(), key.to_string()),
            [first, second, key] => (format!("{first}/{second}"), key.to_string()),
            _ => return Err(bad()),
        };
        if host.is_empty() || app.is_empty() || key.is_empty() {
            return Err(bad());
        }
        Ok(Self { tls, host: host.to_string(), port, app, key })
    }

    fn tc_url(&self) -> String {
        let scheme = if self.tls { "rtmps" } else { "rtmp" };
        format!("{scheme}://{}:{}/{}", self.host, self.port, self.app)
    }
}

/// The address without its stream key, for messages.
pub(crate) fn redact(url: &str) -> String {
    match url.rfind('/') {
        Some(at) if url[..at].contains("://") && url[..at].matches('/').count() > 2 => format!("{}/…", &url[..at]),
        _ => url.to_string(),
    }
}

/// An AMF0 value.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Amf {
    Number(f64),
    Bool(bool),
    String(String),
    Object(Vec<(String, Amf)>),
    Null,
    /// An ECMA array, as `onMetaData` uses.
    Map(Vec<(String, Amf)>),
    Array(Vec<Amf>),
}

impl Amf {
    pub fn str(s: &str) -> Self {
        Self::String(s.to_string())
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        let key = |out: &mut Vec<u8>, key: &str| {
            out.extend_from_slice(&(key.len() as u16).to_be_bytes());
            out.extend_from_slice(key.as_bytes());
        };
        match self {
            Self::Number(n) => {
                out.push(0x00);
                out.extend_from_slice(&n.to_be_bytes());
            }
            Self::Bool(b) => out.extend_from_slice(&[0x01, *b as u8]),
            Self::String(s) => {
                out.push(0x02);
                key(out, s);
            }
            Self::Object(props) | Self::Map(props) => {
                if let Self::Map(_) = self {
                    out.push(0x08);
                    out.extend_from_slice(&(props.len() as u32).to_be_bytes());
                } else {
                    out.push(0x03);
                }
                for (name, value) in props {
                    key(out, name);
                    value.write(out);
                }
                out.extend_from_slice(&[0, 0, 0x09]);
            }
            Self::Null => out.push(0x05),
            Self::Array(items) => {
                out.push(0x0a);
                out.extend_from_slice(&(items.len() as u32).to_be_bytes());
                for item in items {
                    item.write(out);
                }
            }
        }
    }

    /// Reads one value; `None` for a type this module doesn't need.
    pub fn read(data: &mut &[u8]) -> Option<Self> {
        fn take<'a>(data: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
            if data.len() < n {
                return None;
            }
            let (head, rest) = data.split_at(n);
            *data = rest;
            Some(head)
        }
        fn string(data: &mut &[u8]) -> Option<String> {
            let len = u16::from_be_bytes(take(data, 2)?.try_into().ok()?) as usize;
            Some(String::from_utf8_lossy(take(data, len)?).into_owned())
        }
        fn props(data: &mut &[u8]) -> Option<Vec<(String, Amf)>> {
            let mut props = Vec::new();
            loop {
                let name = string(data)?;
                if name.is_empty() && data.first() == Some(&0x09) {
                    take(data, 1)?;
                    return Some(props);
                }
                props.push((name, Amf::read(data)?));
            }
        }
        let kind = take(data, 1)?[0];
        Some(match kind {
            0x00 => Self::Number(f64::from_be_bytes(take(data, 8)?.try_into().ok()?)),
            0x01 => Self::Bool(take(data, 1)?[0] != 0),
            0x02 => Self::String(string(data)?),
            0x03 => Self::Object(props(data)?),
            0x05 | 0x06 => Self::Null,
            0x08 => {
                take(data, 4)?;
                Self::Map(props(data)?)
            }
            0x0a => {
                let count = u32::from_be_bytes(take(data, 4)?.try_into().ok()?);
                Self::Array((0..count).map(|_| Self::read(data)).collect::<Option<_>>()?)
            }
            _ => return None,
        })
    }

    fn get(&self, name: &str) -> Option<&Amf> {
        match self {
            Self::Object(props) | Self::Map(props) => props.iter().find(|(n, _)| n == name).map(|(_, v)| v),
            _ => None,
        }
    }

    fn text(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }
}

fn encode(values: &[Amf]) -> Vec<u8> {
    let mut out = Vec::new();
    for value in values {
        value.write(&mut out);
    }
    out
}

trait Io: Read + Write + Send {}
impl<T: Read + Write + Send> Io for T {}

/// Header state of one incoming chunk stream.
#[derive(Default)]
struct InStream {
    timestamp: u32,
    delta: u32,
    length: usize,
    kind: u8,
    extended: bool,
    payload: Vec<u8>,
}

/// A message from the server.
struct Message {
    kind: u8,
    payload: Vec<u8>,
}

/// A connection publishing one stream.
pub(crate) struct Conn {
    io: Box<dyn Io>,
    tcp: TcpStream,
    url: Url,
    stream_id: u32,
    in_chunk: usize,
    streams: HashMap<u32, InStream>,
    received: u64,
    acked: u64,
    window: u64,
    transaction: f64,
    out: Vec<u8>,
    pub bytes_sent: u64,
}

impl Conn {
    /// Connects and starts publishing; fails with the server's reason.
    /// `multitrack`: more than one audio track will be sent.
    pub fn publish(url: &str, codec: VideoCodec, multitrack: bool) -> Result<Self> {
        let url = Url::parse(url)?;
        let addr = (url.host.as_str(), url.port)
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| Error::Unsupported(format!("no address for {}", url.host)))?;
        let tcp = TcpStream::connect_timeout(&addr, TIMEOUT)?;
        tcp.set_nodelay(true)?;
        tcp.set_read_timeout(Some(TIMEOUT))?;
        tcp.set_write_timeout(Some(TIMEOUT))?;
        let io: Box<dyn Io> = if url.tls { tls(&url.host, tcp.try_clone()?)? } else { Box::new(tcp.try_clone()?) };
        let mut conn = Self {
            io,
            tcp,
            url,
            stream_id: 0,
            in_chunk: 128,
            streams: HashMap::new(),
            received: 0,
            acked: 0,
            window: 2_500_000,
            transaction: 0.,
            out: Vec::new(),
            bytes_sent: 0,
        };
        conn.handshake()?;
        conn.start(codec, multitrack)?;
        Ok(conn)
    }

    fn handshake(&mut self) -> Result<()> {
        let mut c1 = vec![0u8; 1537];
        c1[0] = 3;
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
        let mut seed = now.map_or(1, |d| d.as_nanos() as u64) | 1;
        for byte in &mut c1[9..] {
            // xorshift: the bytes only have to vary.
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *byte = seed as u8;
        }
        self.io.write_all(&c1)?;
        self.io.flush()?;
        let mut s0s1 = vec![0u8; 1537];
        self.io.read_exact(&mut s0s1)?;
        if s0s1[0] != 3 {
            return Err(Error::Unsupported("the server doesn't speak RTMP".into()));
        }
        let mut s2 = vec![0u8; 1536];
        self.io.read_exact(&mut s2)?;
        // C2 echoes S1.
        self.io.write_all(&s0s1[1..])?;
        self.io.flush()?;
        Ok(())
    }

    fn start(&mut self, codec: VideoCodec, multitrack: bool) -> Result<()> {
        self.send(CS_CONTROL, SET_CHUNK_SIZE, 0, 0, &(CHUNK_SIZE as u32).to_be_bytes())?;
        let mut props = vec![
            ("app".to_string(), Amf::str(&self.url.app)),
            ("type".to_string(), Amf::str("nonprivate")),
            ("flashVer".to_string(), Amf::str("FMLE/3.0 (compatible; FMSc/1.0)")),
            ("tcUrl".to_string(), Amf::String(self.url.tc_url())),
        ];
        // Enhanced RTMP: announce the codecs a plain FLV server wouldn't know.
        let fourcc = match codec {
            VideoCodec::H264 => None,
            VideoCodec::Hevc => Some("hvc1"),
            VideoCodec::Av1 => Some("av01"),
            VideoCodec::Vp9 => Some("vp09"),
            VideoCodec::Vp8 => Some("vp08"),
            VideoCodec::Mpeg2 => Some("mp2v"),
            VideoCodec::ProRes => Some("apcn"),
            VideoCodec::Mjpeg => None,
        };
        if let Some(fourcc) = fourcc {
            props.push(("fourCcList".to_string(), Amf::Array(vec![Amf::str(fourcc)])));
        }
        if multitrack {
            // capsEx: Multitrack.
            props.push(("capsEx".to_string(), Amf::Number(2.)));
        }
        let connect = self.command("connect", vec![Amf::Object(props)], 0)?;
        self.wait_result(connect)?;

        let key = Amf::String(self.url.key.clone());
        self.command("releaseStream", vec![Amf::Null, key.clone()], 0)?;
        self.command("FCPublish", vec![Amf::Null, key.clone()], 0)?;
        let create = self.command("createStream", vec![Amf::Null], 0)?;
        let result = self.wait_result(create)?;
        self.stream_id = match result.get(3) {
            Some(Amf::Number(id)) => *id as u32,
            _ => 1,
        };
        self.command("publish", vec![Amf::Null, key, Amf::str("live")], self.stream_id)?;
        self.wait_publish()
    }

    /// Sends a command and returns its transaction id.
    fn command(&mut self, name: &str, args: Vec<Amf>, stream_id: u32) -> Result<f64> {
        self.transaction += 1.;
        let mut values = vec![Amf::str(name), Amf::Number(self.transaction)];
        values.extend(args);
        self.send(CS_COMMAND, COMMAND, stream_id, 0, &encode(&values))?;
        Ok(self.transaction)
    }

    fn wait_result(&mut self, transaction: f64) -> Result<Vec<Amf>> {
        let until = Instant::now() + TIMEOUT;
        while Instant::now() < until {
            let Some(values) = self.next_command()? else { continue };
            if values.get(1) != Some(&Amf::Number(transaction)) {
                continue;
            }
            match values.first().and_then(Amf::text) {
                Some("_result") => return Ok(values),
                Some("_error") => return Err(Error::Unsupported(format!("the server refused: {}", reason(&values)))),
                _ => {}
            }
        }
        Err(Error::Unsupported("the RTMP server didn't answer".into()))
    }

    fn wait_publish(&mut self) -> Result<()> {
        let until = Instant::now() + TIMEOUT;
        while Instant::now() < until {
            let Some(values) = self.next_command()? else { continue };
            if values.first().and_then(Amf::text) != Some("onStatus") {
                continue;
            }
            let info = values.get(3);
            let code = info.and_then(|i| i.get("code")).and_then(Amf::text).unwrap_or("");
            if code == "NetStream.Publish.Start" {
                return Ok(());
            }
            if info.and_then(|i| i.get("level")).and_then(Amf::text) == Some("error") || code.contains("Publish.") {
                return Err(Error::Unsupported(format!("the server refused the stream: {}", reason(&values))));
            }
        }
        Err(Error::Unsupported("the RTMP server didn't start the stream".into()))
    }

    /// The next command message, handling control messages on the way.
    fn next_command(&mut self) -> Result<Option<Vec<Amf>>> {
        let message = self.read_message()?;
        if message.kind != COMMAND {
            return Ok(None);
        }
        let mut data = message.payload.as_slice();
        let mut values = Vec::new();
        while !data.is_empty() {
            match Amf::read(&mut data) {
                Some(value) => values.push(value),
                None => break,
            }
        }
        Ok(Some(values))
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Result<()> {
        self.io.read_exact(buf)?;
        self.received += buf.len() as u64;
        Ok(())
    }

    fn read_message(&mut self) -> Result<Message> {
        loop {
            let mut first = [0u8; 1];
            self.read_exact(&mut first)?;
            let fmt = first[0] >> 6;
            let csid = match first[0] & 0x3f {
                0 => {
                    let mut b = [0u8; 1];
                    self.read_exact(&mut b)?;
                    64 + b[0] as u32
                }
                1 => {
                    let mut b = [0u8; 2];
                    self.read_exact(&mut b)?;
                    64 + b[0] as u32 + b[1] as u32 * 256
                }
                id => id as u32,
            };
            let mut header = [0u8; 11];
            let len = [11, 7, 3, 0][fmt as usize];
            self.read_exact(&mut header[..len])?;
            let mut state = self.streams.remove(&csid).unwrap_or_default();
            let starting = state.payload.is_empty();
            if fmt < 3 {
                let time = u32::from_be_bytes([0, header[0], header[1], header[2]]);
                state.extended = time == 0xff_ffff;
                if fmt < 2 {
                    state.length = u32::from_be_bytes([0, header[3], header[4], header[5]]) as usize;
                    state.kind = header[6];
                }
                let time = if state.extended {
                    let mut b = [0u8; 4];
                    self.read_exact(&mut b)?;
                    u32::from_be_bytes(b)
                } else {
                    time
                };
                if fmt == 0 {
                    state.timestamp = time;
                } else {
                    state.delta = time;
                    state.timestamp = state.timestamp.wrapping_add(time);
                }
            } else {
                if state.extended {
                    let mut b = [0u8; 4];
                    self.read_exact(&mut b)?;
                }
                if starting {
                    state.timestamp = state.timestamp.wrapping_add(state.delta);
                }
            }
            let take = (state.length - state.payload.len()).min(self.in_chunk);
            let at = state.payload.len();
            state.payload.resize(at + take, 0);
            let mut payload = std::mem::take(&mut state.payload);
            self.read_exact(&mut payload[at..])?;
            state.payload = payload;
            let done = state.payload.len() >= state.length;
            let message = done.then(|| Message { kind: state.kind, payload: std::mem::take(&mut state.payload) });
            self.streams.insert(csid, state);
            self.acknowledge()?;
            let Some(message) = message else { continue };
            match message.kind {
                SET_CHUNK_SIZE if message.payload.len() >= 4 => {
                    let size = u32::from_be_bytes(message.payload[..4].try_into().unwrap()) & 0x7fff_ffff;
                    self.in_chunk = size.max(1) as usize;
                }
                WINDOW_ACK_SIZE if message.payload.len() >= 4 => {
                    self.window = u32::from_be_bytes(message.payload[..4].try_into().unwrap()).max(1) as u64;
                }
                // Ping: answer with the same time.
                USER_CONTROL if message.payload.len() >= 6 && message.payload[..2] == [0, 6] => {
                    let mut pong = vec![0, 7];
                    pong.extend_from_slice(&message.payload[2..6]);
                    self.send(CS_CONTROL, USER_CONTROL, 0, 0, &pong)?;
                }
                _ => return Ok(message),
            }
        }
    }

    fn acknowledge(&mut self) -> Result<()> {
        if self.received - self.acked >= self.window {
            self.acked = self.received;
            self.send(CS_CONTROL, ACK, 0, 0, &(self.received as u32).to_be_bytes())?;
        }
        Ok(())
    }

    /// Reads what the server sent meanwhile, without waiting.
    pub fn poll(&mut self) -> Result<()> {
        loop {
            self.tcp.set_nonblocking(true)?;
            let ready = self.tcp.peek(&mut [0u8; 1]);
            self.tcp.set_nonblocking(false)?;
            match ready {
                Ok(0) => return Err(Error::Unsupported("the RTMP server closed the connection".into())),
                Ok(_) => {
                    let message = self.read_message()?;
                    if message.kind == COMMAND {
                        let mut data = message.payload.as_slice();
                        let name = Amf::read(&mut data);
                        let _ = Amf::read(&mut data);
                        let _ = Amf::read(&mut data);
                        let info = Amf::read(&mut data);
                        let level = info.as_ref().and_then(|i| i.get("level")).and_then(Amf::text);
                        if name.as_ref().and_then(Amf::text) == Some("onStatus") && level == Some("error") {
                            let values = [name.unwrap_or(Amf::Null), Amf::Null, Amf::Null, info.unwrap_or(Amf::Null)];
                            return Err(Error::Unsupported(format!("the server stopped the stream: {}", reason(&values))));
                        }
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => return Ok(()),
                Err(err) => return Err(err.into()),
            }
        }
    }

    /// Sends a media or data message on the published stream.
    pub fn media(&mut self, kind: u8, timestamp: u32, payload: &[u8]) -> Result<()> {
        let cs = match kind {
            AUDIO => CS_AUDIO,
            VIDEO => CS_VIDEO,
            _ => CS_DATA,
        };
        self.send(cs, kind, self.stream_id, timestamp, payload)
    }

    fn send(&mut self, cs: u32, kind: u8, stream_id: u32, timestamp: u32, payload: &[u8]) -> Result<()> {
        let out = &mut self.out;
        out.clear();
        let extended = timestamp >= 0xff_ffff;
        let stamp = if extended { 0xff_ffff } else { timestamp };
        out.push(cs as u8);
        out.extend_from_slice(&stamp.to_be_bytes()[1..]);
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes()[1..]);
        out.push(kind);
        out.extend_from_slice(&stream_id.to_le_bytes());
        if extended {
            out.extend_from_slice(&timestamp.to_be_bytes());
        }
        for (i, chunk) in payload.chunks(CHUNK_SIZE).enumerate() {
            if i > 0 {
                out.push(0xc0 | cs as u8);
                if extended {
                    out.extend_from_slice(&timestamp.to_be_bytes());
                }
            }
            out.extend_from_slice(chunk);
        }
        self.io.write_all(out)?;
        self.io.flush()?;
        self.bytes_sent += out.len() as u64;
        Ok(())
    }

    /// Ends the stream politely and closes the connection.
    pub fn close(mut self) {
        let key = Amf::String(self.url.key.clone());
        let _ = self.command("FCUnpublish", vec![Amf::Null, key], 0);
        let _ = self.command("deleteStream", vec![Amf::Null, Amf::Number(self.stream_id as f64)], 0);
        let _ = self.tcp.shutdown(Shutdown::Both);
    }
}

/// The `description` or `code` of a refusal.
fn reason(values: &[Amf]) -> String {
    let info = values.get(3);
    info.and_then(|i| i.get("description"))
        .or_else(|| info.and_then(|i| i.get("code")))
        .and_then(Amf::text)
        .unwrap_or("no reason given")
        .to_string()
}

#[cfg(feature = "rtmps")]
fn tls(host: &str, tcp: TcpStream) -> Result<Box<dyn Io>> {
    let connector = native_tls::TlsConnector::new().map_err(|e| Error::Unsupported(format!("TLS: {e}")))?;
    let stream = connector.connect(host, tcp).map_err(|e| Error::Unsupported(format!("TLS: {e}")))?;
    Ok(Box::new(stream))
}

#[cfg(not(feature = "rtmps"))]
fn tls(_: &str, _: TcpStream) -> Result<Box<dyn Io>> {
    Err(Error::Unsupported("rtmps:// needs the rtmps feature".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_addresses() {
        let url = Url::parse("rtmp://a.rtmp.youtube.com/live2/abcd-1234").unwrap();
        assert_eq!((url.tls, url.port, url.app.as_str(), url.key.as_str()), (false, 1935, "live2", "abcd-1234"));
        assert_eq!(url.tc_url(), "rtmp://a.rtmp.youtube.com:1935/live2");
        let url = Url::parse("rtmps://host:8443/app/inst/key?x=1").unwrap();
        assert_eq!((url.tls, url.port, url.app.as_str(), url.key.as_str()), (true, 8443, "app/inst", "key?x=1"));
        assert!(Url::parse("rtmp://host/app").is_err());
        assert!(Url::parse("http://host/app/key").is_err());
        assert_eq!(redact("rtmp://host/live2/secret"), "rtmp://host/live2/…");
    }

    #[test]
    fn amf_round_trips() {
        let value = Amf::Object(vec![
            ("code".into(), Amf::str("NetStream.Publish.Start")),
            ("n".into(), Amf::Number(1.5)),
            ("list".into(), Amf::Array(vec![Amf::Bool(true), Amf::Null])),
        ]);
        let data = encode(std::slice::from_ref(&value));
        assert_eq!(Amf::read(&mut data.as_slice()), Some(value));
    }
}
