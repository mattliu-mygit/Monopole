//! Python's `re`, `str`, `int`, `float`, and `json` behavior where the scorers depend on it.
//!
//! Patterns are written as Python wrote them and translated (`pattern`): `\s` and `\S` add the
//! separators U+001C..U+001F that Python's `str.isspace` counts, and `\w` becomes letters,
//! numbers, and `_`, Python's `str.isalnum() or "_"`. Rust's `\b` uses its own word definition,
//! which differs from Python's next to combining marks, connector punctuation other than `_`,
//! and No-category numerics such as `²`: before matching, each character whose word-ness differs
//! is swapped for a stand-in with Python's word-ness (`haystack`), so `\b` decides as Python's
//! does. The one lookahead is checked by hand (`Py::not_followed`).

use std::borrow::Cow;
use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;

/// Python's `str.isspace` for one character.
pub fn isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python's `str.strip()`.
pub fn strip(text: &str) -> &str {
    text.trim_matches(isspace)
}

/// Python's `str.split()`.
pub fn split(text: &str) -> Vec<&str> {
    text.split(isspace).filter(|w| !w.is_empty()).collect()
}

/// A Python pattern in Rust's syntax, as the module comment describes.
pub fn pattern(python: &str) -> String {
    let mut out = String::new();
    let mut in_class = false;
    let mut chars = python.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' => {
                let next = chars.next().expect("no trailing backslash");
                match (next, in_class) {
                    ('s', false) => out.push_str(r"[\s\x1c-\x1f]"),
                    ('s', true) => out.push_str(r"\s\x1c-\x1f"),
                    ('S', false) => out.push_str(r"[^\s\x1c-\x1f]"),
                    ('w', false) => out.push_str(r"[\p{L}\p{N}_]"),
                    ('w', true) => out.push_str(r"\p{L}\p{N}_"),
                    ('S' | 'W', true) | ('W', false) => {
                        panic!("pattern {python:?} needs a translation it doesn't have")
                    }
                    _ => {
                        out.push('\\');
                        out.push(next);
                    }
                }
            }
            '[' if !in_class => {
                in_class = true;
                out.push(c);
                if chars.peek() == Some(&']') {
                    out.push(chars.next().unwrap());
                }
            }
            ']' if in_class => {
                in_class = false;
                out.push(c);
            }
            '$' if !in_class => out.push_str(r"(?:\n?\z)"),
            _ => out.push(c),
        }
    }
    out
}

/// Python's `re.MULTILINE` and `re.IGNORECASE`.
pub const MULTILINE: u8 = 1;
pub const IGNORECASE: u8 = 2;

/// One compiled Python pattern: the source text and flags, for the Python comparison, and its
/// Rust translation.
pub struct Py {
    pub source: &'static str,
    pub flags: u8,
    re: Regex,
    /// `\bmake\b(?!\s+(?:test|check|clean))`: the lookahead, matched at a match's end.
    not_followed: Option<Regex>,
}

/// One match: its span in characters, as Python counts, and its groups.
#[derive(Debug, PartialEq)]
pub struct Found<'t> {
    pub start: usize,
    pub end: usize,
    pub text: &'t str,
    pub groups: Vec<Option<&'t str>>,
}

impl Py {
    pub fn new(source: &'static str, flags: u8) -> Py {
        let (body, not_followed) = match source.split_once("(?!") {
            Some((body, ahead)) => {
                let ahead = ahead.strip_suffix(')').expect("lookahead ends the pattern");
                (body, Some(format!("^(?:{})", pattern(ahead))))
            }
            None => (source, None),
        };
        let mut prefix = String::new();
        if flags & MULTILINE != 0 {
            prefix.push_str("(?m)");
        }
        if flags & IGNORECASE != 0 {
            prefix.push_str("(?i)");
        }
        Py {
            source,
            flags,
            re: Regex::new(&(prefix.clone() + &pattern(body))).expect("valid pattern"),
            not_followed: not_followed
                .map(|ahead| Regex::new(&(prefix + &ahead)).expect("valid lookahead")),
        }
    }

    fn found<'t>(
        &self,
        text: &'t str,
        starts: &Option<Vec<usize>>,
        hay: &str,
        captures: &regex::Captures,
    ) -> Found<'t> {
        // Byte offsets in the haystack, as characters, then as bytes of the text.
        let chars = |byte: usize| hay[..byte].chars().count();
        let bytes = |at: usize| match starts {
            None => at,
            Some(starts) => starts[chars(at)],
        };
        let whole = captures.get(0).unwrap();
        let span = |m: regex::Match| &text[bytes(m.start())..bytes(m.end())];
        Found {
            start: chars(whole.start()),
            end: chars(whole.end()),
            text: span(whole),
            groups: captures.iter().skip(1).map(|g| g.map(span)).collect(),
        }
    }

    /// `re.search`.
    pub fn search<'t>(&self, text: &'t str) -> Option<Found<'t>> {
        self.finditer(text).into_iter().next()
    }

    /// `re.search(...) is not None`.
    pub fn is_match(&self, text: &str) -> bool {
        match &self.not_followed {
            None => self.re.is_match(&haystack(text).0),
            Some(_) => self.search(text).is_some(),
        }
    }

    /// `re.match`: a match starting at the text's start. The leftmost match starts at 0 when
    /// any does.
    pub fn match_start<'t>(&self, text: &'t str) -> Option<Found<'t>> {
        self.search(text).filter(|found| found.start == 0)
    }

    /// `re.finditer`, for patterns that can't match empty text.
    pub fn finditer<'t>(&self, text: &'t str) -> Vec<Found<'t>> {
        let (hay, starts) = haystack(text);
        self.re
            .captures_iter(&hay)
            .filter(|c| {
                let end = c.get(0).unwrap().end();
                self.not_followed
                    .as_ref()
                    .is_none_or(|ahead| !ahead.is_match(&hay[end..]))
            })
            .map(|c| self.found(text, &starts, &hay, &c))
            .collect()
    }
}

static PYTHON_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[\p{L}\p{N}_]$").unwrap());
static RUST_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\w$").unwrap());

/// The text to match: the text itself when every character is a word character to both
/// Python and Rust or to neither, else a copy where each one that differs is swapped for a
/// stand-in with Python's word-ness and nothing else a pattern matches (`ª` for a word
/// character, `¦` for another), with each original character's byte offset (one past the last
/// too), to map matches back.
fn haystack(text: &str) -> (Cow<'_, str>, Option<Vec<usize>>) {
    let differs = |c: char| {
        let mut buffer = [0; 4];
        let one = &*c.encode_utf8(&mut buffer);
        PYTHON_WORD.is_match(one) != RUST_WORD.is_match(one)
    };
    if text.is_ascii() || !text.chars().any(|c| !c.is_ascii() && differs(c)) {
        return (Cow::Borrowed(text), None);
    }
    let mut out = String::with_capacity(text.len());
    let mut starts = Vec::new();
    for (at, c) in text.char_indices() {
        starts.push(at);
        out.push(if c.is_ascii() || !differs(c) {
            c
        } else if PYTHON_WORD.is_match(&c.to_string()) {
            'ª'
        } else {
            '¦'
        });
    }
    starts.push(text.len());
    (Cow::Owned(out), Some(starts))
}

const DIGIT_ZEROS: [u32; 68] = [
    0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66,
    0xde6, 0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90,
    0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0, 0xff10,
    0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0, 0x11650,
    0x116c0, 0x11730, 0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x11f50, 0x16a60, 0x16ac0,
    0x16b50, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e4f0, 0x1e950,
    0x1fbf0,
];

/// A Unicode decimal digit's value (category Nd, Unicode 15.1, as Python 3.13 has it).
fn digit(c: char) -> Option<u32> {
    let code = c as u32;
    DIGIT_ZEROS
        .iter()
        .rev()
        .find(|zero| **zero <= code)
        .filter(|zero| code - **zero < 10)
        .map(|zero| code - zero)
}

/// Digits, with Python's single `_` between them, as ASCII; None when it isn't that.
fn ascii_digits(text: &str) -> Option<String> {
    let mut out = String::new();
    let mut last_underscore = true;
    for c in text.chars() {
        if c == '_' {
            if last_underscore {
                return None;
            }
            last_underscore = true;
            continue;
        }
        out.push(char::from_digit(digit(c)?, 10).unwrap());
        last_underscore = false;
    }
    (!out.is_empty() && !last_underscore).then_some(out)
}

/// Python's `int(text)` for a string: whitespace, a sign, and Unicode digits. Values past i64
/// fail, where Python's integers have no bound.
pub fn int(text: &str) -> Result<i64, String> {
    let fail = || format!("invalid literal for int() with base 10: {}", repr(text));
    let body = strip(text);
    let (negative, body) = match body.chars().next() {
        Some('-') => (true, &body[1..]),
        Some('+') => (false, &body[1..]),
        _ => (false, body),
    };
    let digits = ascii_digits(body).ok_or_else(fail)?;
    let signed = if negative {
        format!("-{digits}")
    } else {
        digits
    };
    signed
        .parse::<i64>()
        .map_err(|_| "integer past the 64-bit range".to_string())
}

/// Python's `float(text)` for what `[\d.]+` matches.
pub fn float(text: &str) -> Result<f64, String> {
    let fail = || format!("could not convert string to float: {}", repr(text));
    let ascii: String = text
        .chars()
        .map(|c| match c {
            '.' => Some('.'),
            c => digit(c).map(|d| char::from_digit(d, 10).unwrap()),
        })
        .collect::<Option<String>>()
        .ok_or_else(fail)?;
    if !ascii.chars().any(|c| c.is_ascii_digit()) || ascii.matches('.').count() > 1 {
        return Err(fail());
    }
    ascii.parse::<f64>().map_err(|_| fail())
}

/// Python's `repr` of a string: single quotes unless it holds only single quotes, with
/// backslash, quote, and control-character escapes.
pub fn repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python's `repr` of a decoded JSON value.
fn repr_value(value: &Value) -> String {
    match value {
        Value::String(text) => repr(text),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(repr_value).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", repr(k), repr_value(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => str_of(other),
    }
}

/// Python's `str` of a decoded JSON value.
pub fn str_of(value: &Value) -> String {
    match value {
        Value::Array(_) | Value::Object(_) => repr_value(value),
        other => crate::patterns::py_str(other),
    }
}

/// Python's type name of a decoded JSON value, for messages.
pub fn type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Python's truth value of a decoded JSON value.
pub fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `json.loads`, or None where it raises.
pub fn loads(text: &str) -> Option<Value> {
    serde_json::from_str(text).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_read_as_python_reads_them() {
        assert_eq!(int("42"), Ok(42));
        assert_eq!(int(" -7 "), Ok(-7));
        assert_eq!(int("1_000"), Ok(1000));
        assert_eq!(int("٣"), Ok(3));
        assert!(int("1__0").is_err());
        assert!(int("2.0").is_err());
        assert_eq!(float("1."), Ok(1.0));
        assert_eq!(float(".5"), Ok(0.5));
        assert_eq!(float("١.٥"), Ok(1.5));
        assert!(float(".").is_err());
        assert!(float("1.2.3").is_err());
    }

    #[test]
    fn translates_classes() {
        assert_eq!(pattern(r"a\s+b"), r"a[\s\x1c-\x1f]+b");
        assert_eq!(pattern(r"[\w/.-]+"), r"[\p{L}\p{N}_/.-]+");
        assert_eq!(pattern(r"x$"), r"x(?:\n?\z)");
    }
}
