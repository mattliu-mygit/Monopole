//! Prompting Time's confirmation convention for `confirm: true` actions (`plugin/confirm.py`).
//!
//! `--print` saves the request in `<state folder>/<action>-request.json`, names that file, and
//! prints `fingerprint: <sha256>` on its last line; nothing else happens. `--expect <sha256>` runs
//! only when the request, built again from what is current, still has that fingerprint; otherwise
//! the action exits 13 and Prompting Time previews again. `--expect` never reads the saved file.

use monopole_ces::canonical_json::{INDENTED, dumps};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::failure::{Failure, Result, refused};
use crate::state::{state_dir, write_atomic};

/// Prompting Time shows a confirmation from a request file of at most 1 MiB; this leaves room.
const REQUEST_LIMIT_BYTES: usize = 1_000_000;

/// `--print` or `--expect <fingerprint>`, one of which Prompting Time always passes.
#[derive(clap::Args, Debug)]
#[group(required = true, multiple = false)]
pub struct Flags {
    #[arg(long = "print")]
    pub print_only: bool,
    #[arg(long, value_name = "FINGERPRINT")]
    pub expect: Option<String>,
}

/// `--print` or `--expect`, or neither for a terminal run with no confirmation.
#[derive(clap::Args, Debug)]
#[group(required = false, multiple = false)]
pub struct OptionalFlags {
    /// Save the request for Prompting Time's confirmation; nothing runs
    #[arg(long = "print")]
    pub print_only: bool,
    /// Run the request confirmed with this fingerprint
    #[arg(long, value_name = "FINGERPRINT")]
    pub expect: Option<String>,
}

impl OptionalFlags {
    /// The confirmation flags, or None for a terminal run.
    pub fn given(&self) -> Option<Flags> {
        (self.print_only || self.expect.is_some()).then(|| Flags {
            print_only: self.print_only,
            expect: self.expect.clone(),
        })
    }
}

pub fn fingerprint(text: &str) -> String {
    hex::encode(Sha256::digest(text.as_bytes()))
}

/// The text the user confirms: one item's request, or one request that says how many items it
/// covers and lists each.
pub fn request_text(action: &str, mut requests: Vec<Value>) -> String {
    let request = if requests.len() == 1 {
        requests.remove(0)
    } else {
        let mut map = Map::new();
        map.insert("action".into(), Value::from(action));
        map.insert("count".into(), Value::from(requests.len()));
        map.insert("runs".into(), Value::Array(requests));
        Value::Object(map)
    };
    dumps(&request, &INDENTED) + "\n"
}

/// Python's `f"{size:,}"`.
fn thousands(size: usize) -> String {
    let digits = size.to_string();
    let mut out = String::new();
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

/// With `--print`, saves `text` for the user to confirm and returns false. Otherwise returns true
/// when `text` still has the fingerprint the user confirmed, and refuses when it does not.
pub fn confirmed(action: &str, text: &str, flags: &Flags, what: &str) -> Result<bool> {
    let size = text.len();
    if size > REQUEST_LIMIT_BYTES {
        return Err(refused(format!(
            "The request to {what} is {} bytes, more than the 1 MiB Prompting Time shows in a \
             confirmation; check fewer runs or sessions. Nothing ran.",
            thousands(size)
        )));
    }
    let request_file = state_dir().join(format!("{action}-request.json"));
    if flags.print_only {
        write_atomic(&request_file, text)?;
        println!(
            "Saved the request to {what} in {}; nothing ran yet.",
            request_file.display()
        );
        println!("fingerprint: {}", fingerprint(text));
        return Ok(false);
    }
    if flags.expect.as_deref() != Some(fingerprint(text).as_str()) {
        return Err(Failure::RequestChanged(format!(
            "The request to {what} changed after you confirmed; nothing ran."
        )));
    }
    let _ = std::fs::remove_file(&request_file);
    Ok(true)
}

#[cfg(test)]
mod tests {
    #[test]
    fn thousands_groups_digits_as_python() {
        assert_eq!(super::thousands(1_000_001), "1,000,001");
        assert_eq!(super::thousands(999), "999");
    }
}
