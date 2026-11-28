//! The blocking CES HTTP client: W&B basic auth, content-keyed creates, and the retry rules of
//! `CesClient._request`: a network error, 429, or 5xx retries up to ATTEMPTS times with waits of
//! 1, 2, 4, 8, and 16 s, each at least the response's Retry-After and at most MAX_RETRY_AFTER_S.
//! Creates carry an Idempotency-Key derived from their content (`keys`), so retrying them is safe.

use std::sync::{Condvar, Mutex};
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
        self.send("GET", path, &[], None, None, false, false)
    }

    /// A create: `key` is its content-derived Idempotency-Key.
    pub fn post(&self, path: &str, body: &Value, key: Option<&str>) -> Result<Value, CesError> {
        self.send("POST", path, &[], Some(body), key, false, false)
    }

    pub fn patch(&self, path: &str, body: &Value) -> Result<Value, CesError> {
        self.send("PATCH", path, &[], Some(body), None, false, false)
    }

    /// One request with `CesClient._request`'s retries. A `slot` request holds one of
    /// QUERY_SLOTS while in flight; a `shrinkable` page returns 503 storage_capacity_exceeded at
    /// once, since the pager answers it with a smaller page.
    #[allow(clippy::too_many_arguments)]
    pub fn send(
        &self,
        method: &str,
        path: &str,
        params: &[(String, String)],
        body: Option<&Value>,
        key: Option<&str>,
        slot: bool,
        shrinkable: bool,
    ) -> Result<Value, CesError> {
        let mut url = format!("{}{path}", self.base);
        for (index, (name, value)) in params.iter().enumerate() {
            url.push(if index == 0 { '?' } else { '&' });
            url.push_str(&format!("{}={}", quote(name), quote(value)));
        }
        for attempt in 1..=ATTEMPTS {
            let mut backoff = f64::from(1u32 << (attempt - 1));
            let sent = {
                let _held = slot.then(QuerySlot::take);
                let request = ureq::http::Request::builder()
                    .method(method)
                    .uri(&url)
                    .header("Authorization", &self.authorization);
                let request = match key {
                    Some(key) => request.header("Idempotency-Key", key),
                    None => request,
                };
                match body {
                    Some(body) => {
                        let text = body.to_string();
                        let request = request
                            .header("Content-Type", "application/json")
                            .body(text)
                            .expect("a valid request");
                        self.agent.run(request)
                    }
                    None => self.agent.run(request.body(()).expect("a valid request")),
                }
            };
            let mut response = match sent {
                Ok(response) => response,
                Err(_) if attempt < ATTEMPTS => {
                    (self.sleep)(Duration::from_secs_f64(backoff));
                    continue;
                }
                Err(error) => return Err(CesError::Transport(error.to_string())),
            };
            let status = response.status().as_u16();
            let retryable = status == 429 || status >= 500;
            let after = response
                .headers()
                .get("Retry-After")
                .and_then(|value| value.to_str().ok())
                .and_then(retry_after);
            let text = response
                .body_mut()
                .with_config()
                .limit(512 * 1024 * 1024)
                .read_to_string()
                .map_err(|error| CesError::Transport(error.to_string()))?;
            let refused_page = shrinkable
                && status == 503
                && error_code(&text).as_deref() == Some("storage_capacity_exceeded");
            if !retryable || refused_page || attempt == ATTEMPTS {
                if status >= 400 {
                    return Err(CesError::Status { status, body: text });
                }
                return serde_json::from_str(&text)
                    .map_err(|error| CesError::Decode(error.to_string()));
            }
            if let Some(after) = after {
                backoff = backoff.max(after);
            }
            (self.sleep)(Duration::from_secs_f64(backoff.min(MAX_RETRY_AFTER_S)));
        }
        unreachable!("the last attempt returns")
    }
}

pub const PAGE_LIMIT: usize = 1000;
/// The smallest page the pager shrinks to (`CASE_PAGE_LIMIT`).
pub const CASE_PAGE_LIMIT: usize = 20;
/// A shrunken page doubles after this many accepted pages in a row.
pub const GROW_AFTER: usize = 3;

/// Where a paged read goes: a GET list with `params`, or a POST search with `body`.
pub enum Listing<'a> {
    Get(&'a [(String, String)]),
    Search(&'a Value),
}

impl CesClient {
    /// Each page of a list or search, passed to `each` until it returns false or the pages end
    /// (`CesClient._pages`): the page starts at PAGE_LIMIT, halves on 503
    /// storage_capacity_exceeded down to CASE_PAGE_LIMIT, where it gets the usual retries
    /// instead, and doubles again after GROW_AFTER accepted pages in a row.
    pub fn pages(
        &self,
        path: &str,
        listing: Listing,
        slot: bool,
        mut each: impl FnMut(&Value) -> bool,
    ) -> Result<(), CesError> {
        let (mut cursor, mut page_limit, mut accepted): (Option<String>, usize, usize) =
            (None, PAGE_LIMIT, 0);
        loop {
            let shrinkable = page_limit > CASE_PAGE_LIMIT;
            let sent = match &listing {
                Listing::Get(params) => {
                    let mut all: Vec<(String, String)> = params.to_vec();
                    all.push(("limit".into(), page_limit.to_string()));
                    if let Some(cursor) = &cursor {
                        all.push(("cursor".into(), cursor.clone()));
                    }
                    self.send("GET", path, &all, None, None, slot, shrinkable)
                }
                Listing::Search(body) => {
                    let mut body = (*body).clone();
                    body["limit"] = Value::from(page_limit);
                    if let Some(cursor) = &cursor {
                        body["cursor"] = Value::from(cursor.clone());
                    }
                    self.send("POST", path, &[], Some(&body), None, slot, shrinkable)
                }
            };
            let page = match sent {
                Ok(page) => page,
                Err(error)
                    if shrinkable
                        && error.code().as_deref() == Some("storage_capacity_exceeded") =>
                {
                    page_limit = (page_limit / 2).max(CASE_PAGE_LIMIT);
                    accepted = 0;
                    continue;
                }
                Err(error) => return Err(error),
            };
            if !each(&page) {
                return Ok(());
            }
            accepted += 1;
            if accepted == GROW_AFTER && page_limit < PAGE_LIMIT {
                page_limit = (page_limit * 2).min(PAGE_LIMIT);
                accepted = 0;
            }
            match page["next_cursor"].as_str().filter(|c| !c.is_empty()) {
                Some(next) => cursor = Some(next.to_string()),
                None => return Ok(()),
            }
        }
    }

    /// Every item of a list or search under `items`, or the first `limit` (`CesClient._rows`).
    pub fn rows(
        &self,
        path: &str,
        listing: Listing,
        limit: Option<usize>,
        items: &str,
        slot: bool,
    ) -> Result<Vec<Value>, CesError> {
        let mut rows = Vec::new();
        self.pages(path, listing, slot, |page| {
            rows.extend(page[items].as_array().cloned().unwrap_or_default());
            limit.is_none_or(|limit| rows.len() < limit)
        })?;
        if let Some(limit) = limit {
            rows.truncate(limit);
        }
        Ok(rows)
    }
}

/// Python's check `retry_after.replace(".", "", 1).isdigit()`: digits with at most one dot.
fn retry_after(text: &str) -> Option<f64> {
    let digits = text.replacen('.', "", 1);
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// The `error.code` of a CES error body.
pub fn error_code(body: &str) -> Option<String> {
    let parsed: Value = serde_json::from_str(body).ok()?;
    parsed["error"]["code"].as_str().map(str::to_string)
}

impl CesError {
    pub fn status(&self) -> Option<u16> {
        match self {
            CesError::Status { status, .. } => Some(*status),
            _ => None,
        }
    }

    pub fn code(&self) -> Option<String> {
        match self {
            CesError::Status { body, .. } => error_code(body),
            _ => None,
        }
    }

    pub fn body(&self) -> &str {
        match self {
            CesError::Status { body, .. } => body,
            _ => "",
        }
    }
}

/// CES runs at most 2 queries at a time per instance, and a request with none free gets 503;
/// Monopole sends at most QUERY_SLOTS of them at once from the whole process.
pub const QUERY_SLOTS: usize = 2;
static SLOTS: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());

struct QuerySlot;

impl QuerySlot {
    fn take() -> QuerySlot {
        let (count, freed) = &SLOTS;
        let mut used = count.lock().unwrap();
        while *used >= QUERY_SLOTS {
            used = freed.wait(used).unwrap();
        }
        *used += 1;
        QuerySlot
    }
}

impl Drop for QuerySlot {
    fn drop(&mut self) {
        let (count, freed) = &SLOTS;
        *count.lock().unwrap() -= 1;
        freed.notify_one();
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
