//! The desktop portal's ScreenCast interface: the user picks a monitor or a
//! window, and the compositor hands over a PipeWire stream of it. The only
//! way to record the screen under Wayland.

use std::collections::HashMap;
use std::os::fd::OwnedFd;

use zbus::blocking::{Connection, Proxy};
use zbus::zvariant::{ObjectPath, OwnedObjectPath, OwnedValue, Value};

use crate::error::{Error, Result};

const DESTINATION: &str = "org.freedesktop.portal.Desktop";
const PATH: &str = "/org/freedesktop/portal/desktop";
const SCREEN_CAST: &str = "org.freedesktop.portal.ScreenCast";

const MONITOR: u32 = 1;
const WINDOW: u32 = 2;
const CURSOR_HIDDEN: u32 = 1;
const CURSOR_EMBEDDED: u32 = 2;
/// Remembered until revoked, so the picker shows once.
const PERSIST: u32 = 2;

fn failed(context: &'static str) -> impl Fn(zbus::Error) -> Error {
    move |err| Error::Os { context, message: err.to_string() }
}

/// A started screen cast. Dropping it ends the cast.
pub(crate) struct Cast {
    connection: Connection,
    session: OwnedObjectPath,
    /// The PipeWire node of the stream.
    pub node: u32,
    /// Its size as the portal gives it, when it does.
    pub size: Option<(u32, u32)>,
    /// Picks the same source next time without asking.
    pub token: Option<String>,
}

impl Cast {
    /// Asks the user for a monitor, or a window when `window`, and starts the
    /// cast. `token` from an earlier cast skips the question.
    pub fn start(window: bool, cursor: bool, token: Option<&str>) -> Result<Self> {
        let connection = Connection::session().map_err(failed("Connecting to the session bus"))?;
        let portal = Proxy::new(&connection, DESTINATION, PATH, SCREEN_CAST).map_err(failed("Finding the screen cast portal"))?;
        let version = portal.get_property::<u32>("version").unwrap_or(1);
        let cursors = portal.get_property::<u32>("AvailableCursorModes").unwrap_or(CURSOR_HIDDEN);
        let types = portal.get_property::<u32>("AvailableSourceTypes").unwrap_or(MONITOR);
        let kind = if window { WINDOW } else { MONITOR };
        if types & kind == 0 {
            return Err(Error::Unsupported(format!("the screen cast portal can't share a {}", if window { "window" } else { "monitor" })));
        }
        let mut requests = Requests::new(connection.clone())?;

        let mut options = requests.options();
        options.insert("session_handle_token", Value::from("telecine"));
        let results = requests.call(&portal, "CreateSession", &(options,))?;
        let session = match results.get("session_handle").map(|v| &**v) {
            Some(Value::Str(path)) => OwnedObjectPath::try_from(path.as_str()),
            Some(Value::ObjectPath(path)) => Ok(path.clone().into()),
            _ => return Err(Error::Unsupported("the portal gave no screen cast session".into())),
        }
        .map_err(|e| Error::Os { context: "Reading the screen cast session", message: e.to_string() })?;
        let mut cast = Self { connection, session, node: 0, size: None, token: None };

        let mut options = requests.options();
        options.insert("types", Value::from(kind));
        options.insert("multiple", Value::from(false));
        let cursor_mode = if cursor && cursors & CURSOR_EMBEDDED != 0 { CURSOR_EMBEDDED } else { CURSOR_HIDDEN };
        if cursors & cursor_mode != 0 {
            options.insert("cursor_mode", Value::from(cursor_mode));
        }
        if version >= 4 {
            options.insert("persist_mode", Value::from(PERSIST));
            if let Some(token) = token {
                options.insert("restore_token", Value::from(token));
            }
        }
        requests.call(&portal, "SelectSources", &(cast.session.as_ref(), options))?;

        let options = requests.options();
        let results = requests.call(&portal, "Start", &(cast.session.as_ref(), "", options))?;
        cast.token = match results.get("restore_token").map(|v| &**v) {
            Some(Value::Str(token)) => Some(token.to_string()),
            _ => None,
        };
        let Some(Value::Array(streams)) = results.get("streams").map(|v| &**v) else {
            return Err(Error::Unsupported("the portal started no stream".into()));
        };
        let Some(Value::Structure(stream)) = streams.first() else {
            return Err(Error::Unsupported("the portal started no stream".into()));
        };
        match stream.fields() {
            [Value::U32(node), Value::Dict(properties), ..] => {
                cast.node = *node;
                cast.size = properties.get::<&str, (i32, i32)>(&"size").ok().flatten().and_then(|(w, h)| {
                    (w > 0 && h > 0).then_some((w as u32, h as u32))
                });
            }
            _ => return Err(Error::Unsupported("the portal's stream has no node".into())),
        }
        Ok(cast)
    }

    /// A connection to the PipeWire server that sees only this cast.
    pub fn pipewire(&self) -> Result<OwnedFd> {
        let portal = Proxy::new(&self.connection, DESTINATION, PATH, SCREEN_CAST).map_err(failed("Finding the screen cast portal"))?;
        let options: HashMap<&str, Value> = HashMap::new();
        let fd: zbus::zvariant::OwnedFd =
            portal.call("OpenPipeWireRemote", &(self.session.as_ref(), options)).map_err(failed("Opening the screen cast stream"))?;
        Ok(fd.into())
    }
}

impl Drop for Cast {
    fn drop(&mut self) {
        if let Ok(session) = Proxy::new(&self.connection, DESTINATION, self.session.as_ref(), "org.freedesktop.portal.Session") {
            let _: zbus::Result<()> = session.call("Close", &());
        }
    }
}

/// The portal answers each call later, on a Request object whose path is
/// known in advance; listening starts before the call so no answer is missed.
struct Requests {
    connection: Connection,
    sender: String,
    next: u32,
}

impl Requests {
    fn new(connection: Connection) -> Result<Self> {
        let name = connection.unique_name().ok_or_else(|| Error::Unsupported("no name on the session bus".into()))?;
        let sender = name.as_str().trim_start_matches(':').replace('.', "_");
        Ok(Self { connection, sender, next: 0 })
    }

    /// Options with a fresh request token.
    fn options(&mut self) -> HashMap<&'static str, Value<'static>> {
        self.next += 1;
        HashMap::from([("handle_token", Value::from(format!("telecine{}_{}", std::process::id(), self.next)))])
    }

    /// Calls `method` and waits for its answer. The last argument must be
    /// options from [`Requests::options`].
    fn call<B>(&self, portal: &Proxy, method: &'static str, body: &B) -> Result<HashMap<String, OwnedValue>>
    where
        B: zbus::export::serde::Serialize + zbus::zvariant::DynamicType,
    {
        let path = format!("{PATH}/request/{}/telecine{}_{}", self.sender, std::process::id(), self.next);
        let path = ObjectPath::try_from(path).map_err(|e| Error::Os { context: "Naming the portal request", message: e.to_string() })?;
        let request = Proxy::new(&self.connection, DESTINATION, path, "org.freedesktop.portal.Request")
            .map_err(failed("Waiting for the screen cast portal"))?;
        let mut answers = request.receive_signal("Response").map_err(failed("Waiting for the screen cast portal"))?;
        let _: OwnedObjectPath = portal.call(method, body).map_err(failed("Asking the screen cast portal"))?;
        let answer = answers.next().ok_or(Error::Stopped("the screen cast portal"))?;
        let (code, results): (u32, HashMap<String, OwnedValue>) =
            answer.body().deserialize().map_err(failed("Reading the screen cast portal's answer"))?;
        match code {
            0 => Ok(results),
            1 => Err(Error::Unsupported("screen sharing was cancelled".into())),
            _ => Err(Error::Unsupported(format!("the screen cast portal refused {method}"))),
        }
    }
}
