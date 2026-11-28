//! How an action fails, and the exit code Prompting Time sees: the same codes and stderr text the
//! Python actions give (`plugin/commands.py` `run_plugin_action`, `cli.py` `main`).

use std::fmt;

#[derive(Debug)]
pub enum Failure {
    /// The action did nothing, for the reason given (Python's `Refused`): exit 1.
    Refused(String),
    /// A confirmed request changed after the user confirmed it (`RequestChanged`): exit 13.
    RequestChanged(String),
    /// Missing or invalid settings (`ConfigurationError`): exit 2.
    Configuration(String),
    /// CES didn't answer or answered an error (`cli.py`'s API error): exit 3.
    Ces(String),
    /// CES answered this HTTP status: exit 3.
    CesStatus(u16, String),
    /// Anything else: exit 1.
    Other(String),
    /// A Python exception the port reproduces, as `<Type>: <message>`: exit 1.
    Exception(String),
    /// A review decision lost the compare-and-swap on the review's revision (`ReviewConflict`):
    /// exit 10, so the page reads the run again and asks again.
    ReviewConflict(String),
    /// A terminal command that printed its own outcome and exits with this code.
    Silent(i32),
}

pub type Result<T> = std::result::Result<T, Failure>;

impl Failure {
    pub fn exit_code(&self) -> i32 {
        match self {
            Failure::Refused(_) | Failure::Other(_) | Failure::Exception(_) => 1,
            Failure::RequestChanged(_) => 13,
            Failure::ReviewConflict(_) => 10,
            Failure::Configuration(_) => 2,
            Failure::Ces(_) | Failure::CesStatus(..) => 3,
            Failure::Silent(code) => *code,
        }
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Failure::Refused(text)
            | Failure::RequestChanged(text)
            | Failure::ReviewConflict(text) => f.write_str(text),
            Failure::Configuration(text) => write!(f, "Configuration error: {text}"),
            Failure::Other(text) | Failure::Exception(text) => write!(f, "Error: {text}"),
            Failure::Ces(text) | Failure::CesStatus(_, text) => write!(f, "API error: {text}"),
            Failure::Silent(_) => Ok(()),
        }
    }
}

impl From<rusqlite::Error> for Failure {
    fn from(error: rusqlite::Error) -> Self {
        Failure::Other(error.to_string())
    }
}

impl From<std::io::Error> for Failure {
    fn from(error: std::io::Error) -> Self {
        Failure::Other(error.to_string())
    }
}

pub fn refused(text: impl Into<String>) -> Failure {
    Failure::Refused(text.into())
}

pub fn configuration(text: impl Into<String>) -> Failure {
    Failure::Configuration(text.into())
}
