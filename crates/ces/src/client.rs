//! The blocking CES HTTP client: W&B basic auth, content-keyed creates, and the retry rules of
//! `CesClient._request`: a network error, 429, or 5xx retries up to ATTEMPTS times with waits of
//! 1, 2, 4, 8, and 16 s, each at least the response's Retry-After and at most MAX_RETRY_AFTER_S.
//! Creates carry an Idempotency-Key derived from their content (`keys`), so retrying them is safe.

use std::time::Duration;

use base64::Engine;
use serde_json::Value;

pub const ATTEMPTS: u32 = 6;
pub const MAX_RETRY_AFTER_S: f64 = 30.0;
const TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug)]
pub enum CesError {
    /// The last attempt failed before CES answered.
    Transport(String),
    /// CES answered with an error status, after any retries.
    Status { status: u16, body: String },
    /// CES answered 2xx with a body that isn't JSON.
    Decode(String),
}

impl std::fmt::Display for CesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CesError::Transport(message) => write!(f, "CES didn't answer: {message}"),
            CesError::Status { status, body } => write!(f, "CES answered HTTP {status}: {body}"),
            CesError::Decode(message) => write!(f, "CES answered with unreadable JSON: {message}"),
        }
    }
}

impl std::error::Error for CesError {}

pub struct CesClient {
    agent: ureq::Agent,
    /// `<url>/v1/namespaces/<namespace>/scopes/<scope, percent-encoded>`.
    base: String,
    authorization: String,
    sleep: Box<dyn Fn(Duration) + Send + Sync>,
}

impl CesClient {
    pub fn new(base_url: &str, scope_ref: &str, api_key: &str) -> Self {
        let agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_global(Some(TIMEOUT))
            .build()
            .into();
        let token = base64::engine::general_purpose::STANDARD.encode(format!("api:{api_key}"));
        CesClient {
            agent,
            base: format!(
                "{}/v1/namespaces/wandb/scopes/{}",
                base_url.trim_end_matches('/'),
                quote(scope_ref)
            ),
            authorization: format!("Basic {token}"),
            sleep: Box::new(std::thread::sleep),
        }
    }

    /// Replaces the wait between attempts, so tests don't sleep.
    pub fn with_sleep(mut self, sleep: impl Fn(Duration) + Send + Sync + 'static) -> Self {
        self.sleep = Box::new(sleep);
        self
    }

    pub fn get(&self, path: &str) -> Result<Value, CesError> {
        self.request("GET", path, None, None)
    }

    /// A create: `key` is its content-derived Idempotency-Key.
    pub fn post(&self, path: &str, body: &Value, key: Option<&str>) -> Result<Value, CesError> {
        self.request("POST", path, Some(body), key)
    }

    fn request(
        &self,
        method: &str,
        path: &str,
        body: Option<&Value>,
        key: Option<&str>,
    ) -> Result<Value, CesError> {
        let url = format!("{}{path}", self.base);
        for attempt in 1..=ATTEMPTS {
            let mut backoff = f64::from(1u32 << (attempt - 1));
            let sent = match method {
                "GET" => {
                    let mut request = self
                        .agent
                        .get(&url)
                        .header("Authorization", &self.authorization);
                    if let Some(key) = key {
                        request = request.header("Idempotency-Key", key);
                    }
                    request.call()
                }
                _ => {
                    let mut request = self
                        .agent
                        .post(&url)
                        .header("Authorization", &self.authorization);
                    if let Some(key) = key {
                        request = request.header("Idempotency-Key", key);
                    }
                    request.send_json(body.unwrap_or(&Value::Null))
                }
            };
            let mut response = match sent {
                Ok(response) => response,
                Err(error) if attempt < ATTEMPTS => {
                    let _ = error;
                    (self.sleep)(Duration::from_secs_f64(backoff));
                    continue;
                }
                Err(error) => return Err(CesError::Transport(error.to_string())),
            };
            let status = response.status().as_u16();
            let retryable = status == 429 || status >= 500;
            if !retryable || attempt == ATTEMPTS {
                let text = response
                    .body_mut()
                    .read_to_string()
                    .map_err(|error| CesError::Transport(error.to_string()))?;
                if status >= 400 {
                    return Err(CesError::Status { status, body: text });
                }
                return serde_json::from_str(&text)
                    .map_err(|error| CesError::Decode(error.to_string()));
            }
            if let Some(after) = response
                .headers()
                .get("Retry-After")
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.parse::<f64>().ok())
                .filter(|value| *value >= 0.0)
            {
                backoff = backoff.max(after);
            }
            (self.sleep)(Duration::from_secs_f64(backoff.min(MAX_RETRY_AFTER_S)));
        }
        unreachable!("the last attempt returns")
    }
}

/// Python's `urllib.parse.quote(value, safe="")`: every byte but `A-Za-z0-9_.-~` as `%XX`.
pub fn quote(value: &str) -> String {
    value
        .bytes()
        .map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'~' => {
                (byte as char).to_string()
            }
            _ => format!("%{byte:02X}"),
        })
        .collect()
}

/// `WANDB_API_KEY`, else the password of `~/.netrc`'s `api.wandb.ai` entry, as `auth.py` reads it.
pub fn api_key() -> Option<String> {
    if let Ok(key) = std::env::var("WANDB_API_KEY")
        && !key.is_empty()
    {
        return Some(key);
    }
    let home = std::env::var("HOME").ok()?;
    let text = std::fs::read_to_string(format!("{home}/.netrc")).ok()?;
    netrc_password(&text, "api.wandb.ai")
}

/// The `password` of `machine`'s entry in netrc text. Handles entries on one line or several;
/// a `default` entry or macros never name W&B, so they are skipped.
pub fn netrc_password(text: &str, machine: &str) -> Option<String> {
    let mut words = text.split_whitespace();
    let mut current: Option<&str> = None;
    while let Some(word) = words.next() {
        match word {
            "machine" => current = words.next(),
            "default" => current = None,
            "password" => {
                let password = words.next()?;
                if current == Some(machine) {
                    return Some(password.to_string());
                }
            }
            "login" | "account" => {
                words.next();
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quote_matches_python_with_nothing_safe() {
        assert_eq!(quote("wandb/team:proj ü"), "wandb%2Fteam%3Aproj%20%C3%BC");
        assert_eq!(quote("a-b_c.d~e"), "a-b_c.d~e");
    }

    #[test]
    fn netrc_finds_the_wandb_password_on_one_line_or_several() {
        let text = "machine github.com login x password gh\nmachine api.wandb.ai\n  login user\n  password secret\n";
        assert_eq!(
            netrc_password(text, "api.wandb.ai").as_deref(),
            Some("secret")
        );
        assert_eq!(
            netrc_password("machine other password p", "api.wandb.ai"),
            None
        );
    }
}
