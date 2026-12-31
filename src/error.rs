use std::fmt;

/// Errors from capturing, encoding or writing a recording.
#[derive(Debug)]
pub enum Error {
    /// A Windows API call failed.
    #[cfg(windows)]
    Windows {
        /// What was being done.
        context: &'static str,
        /// The call's error.
        source: windows_core::Error,
    },
    /// A macOS or Linux system call failed.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    Os {
        /// What was being done.
        context: &'static str,
        /// The system's message, or the status code it returned.
        message: String,
    },
    /// Reading or writing a file or stream failed.
    Io(std::io::Error),
    /// This machine can't do what was asked, such as a codec with no encoder.
    Unsupported(String),
    /// A worker thread ended before the recording did.
    Stopped(&'static str),
    /// The encoder failed while encoding, with its own reason.
    Encoder(String),
}

/// A result with telecine's [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            #[cfg(windows)]
            Self::Windows { context, source } => write!(f, "{context}: {source}"),
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            Self::Os { context, message } => write!(f, "{context}: {message}"),
            Self::Io(err) => write!(f, "I/O: {err}"),
            Self::Unsupported(what) => write!(f, "not supported: {what}"),
            Self::Stopped(what) => write!(f, "{what} stopped unexpectedly"),
            Self::Encoder(why) => write!(f, "the encoder failed: {why}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            #[cfg(windows)]
            Self::Windows { source, .. } => Some(source),
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

#[cfg(windows)]
impl From<windows_core::Error> for Error {
    fn from(source: windows_core::Error) -> Self {
        Self::Windows { context: "Windows call", source }
    }
}

#[cfg(windows)]
pub(crate) trait Context<T> {
    fn context(self, context: &'static str) -> Result<T>;
}

#[cfg(windows)]
impl<T> Context<T> for windows_core::Result<T> {
    fn context(self, context: &'static str) -> Result<T> {
        self.map_err(|source| Error::Windows { context, source })
    }
}
