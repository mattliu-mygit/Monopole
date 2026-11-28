//! JSON text byte-identical to Python's `json.dumps(value, sort_keys=True, separators=(",", ":"))`,
//! which Monopole hashes into idempotency keys, plan and bundle revisions, and artifact
//! authentication. Any byte that differs changes a key: CES then gets a duplicate write and saved
//! artifacts stop matching, so this follows CPython exactly:
//!
//! - keys sorted by code point (Rust's byte order on UTF-8 is the same order);
//! - `ensure_ascii`: every non-ASCII character as `\uXXXX` in lowercase hex, with a surrogate
//!   pair past U+FFFF; `"`, `\`, `\n`, `\r`, `\t`, `\b`, `\f` as their short escapes, and other
//!   control characters and DEL as `\u00XX` (Python escapes everything outside space to `~`);
//! - floats as Python's `repr`: the shortest digits that round-trip, in fixed notation for
//!   exponents -4 through 15 (with `.0` on a whole number), else `1e-05` / `1.5e+16`.
//!
//! Python's `default=str` turns a datetime into text such as `2026-11-28 12:00:00+00:00`;
//! callers pass that text already, since JSON values hold no datetimes. NaN and infinities can't
//! occur: a `serde_json::Value` holds none.

use serde_json::{Map, Number, Value};
use sha2::{Digest, Sha256};

/// The canonical text of `value`.
pub fn to_string(value: &Value) -> String {
    let mut out = String::new();
    write_value(&mut out, value);
    out
}

/// The first 16 hex digits of the canonical text's SHA-256: Python's `content_digest`, part of
/// every create's Idempotency-Key.
pub fn content_digest(value: &Value) -> String {
    let digest = Sha256::digest(to_string(value).as_bytes());
    hex::encode(digest)[..16].to_string()
}

fn write_value(out: &mut String, value: &Value) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(number) => write_number(out, number),
        Value::String(text) => write_string(out, text),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_value(out, item);
            }
            out.push(']');
        }
        Value::Object(map) => write_object(out, map),
    }
}

fn write_object(out: &mut String, map: &Map<String, Value>) {
    let mut keys: Vec<&String> = map.keys().collect();
    keys.sort();
    out.push('{');
    for (index, key) in keys.into_iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        write_string(out, key);
        out.push(':');
        write_value(out, &map[key]);
    }
    out.push('}');
}

fn write_number(out: &mut String, number: &Number) {
    if let Some(value) = number.as_i64() {
        out.push_str(&value.to_string());
    } else if let Some(value) = number.as_u64() {
        out.push_str(&value.to_string());
    } else if let Some(value) = number.as_f64() {
        out.push_str(&python_float_repr(value));
    }
}

/// CPython's `repr(float)` for a finite value.
pub fn python_float_repr(value: f64) -> String {
    // `{:e}` prints the shortest round-trip digits, such as "-1.5e-5" or "1e16".
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific.split_once('e').expect("{:e} has an exponent");
    let exponent: i32 = exponent.parse().expect("{:e} exponent is an integer");
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", mantissa),
    };
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    if !(-4..16).contains(&exponent) {
        let (first, rest) = digits.split_at(1);
        let fraction = if rest.is_empty() {
            String::new()
        } else {
            format!(".{rest}")
        };
        let exponent_sign = if exponent < 0 { '-' } else { '+' };
        return format!(
            "{sign}{first}{fraction}e{exponent_sign}{:02}",
            exponent.abs()
        );
    }
    // Fixed notation: the decimal point sits after `exponent + 1` digits.
    let point = exponent + 1;
    let text = if point <= 0 {
        format!("0.{}{digits}", "0".repeat((-point) as usize))
    } else if (point as usize) >= digits.len() {
        format!("{digits}{}.0", "0".repeat(point as usize - digits.len()))
    } else {
        let (whole, fraction) = digits.split_at(point as usize);
        format!("{whole}.{fraction}")
    };
    format!("{sign}{text}")
}

fn write_string(out: &mut String, text: &str) {
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn floats_print_as_python_repr() {
        let cases = [
            (1.0, "1.0"),
            (0.1, "0.1"),
            (1e-5, "1e-05"),
            (0.0001, "0.0001"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (-0.0, "-0.0"),
            (1.5e300, "1.5e+300"),
            (123.456, "123.456"),
            (5e-324, "5e-324"),
        ];
        for (value, expected) in cases {
            assert_eq!(python_float_repr(value), expected, "{value}");
        }
    }

    #[test]
    fn objects_sort_keys_and_strings_escape_as_ascii() {
        let value = json!({"b": 1, "a": ["é", "😀", "\u{7f}", "\u{1}"]});
        let expected = r#"{"a":["\u00e9","\ud83d\ude00","\u007f","\u0001"],"b":1}"#;
        assert_eq!(to_string(&value), expected);
    }
}
