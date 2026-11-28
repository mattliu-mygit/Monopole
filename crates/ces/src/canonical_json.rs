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
//! `dumps` prints the other ways Monopole calls `json.dumps` (`ensure_ascii=False`, `indent=2`).
//!
//! Python's `default=str` turns a datetime into text such as `2026-11-28 12:00:00+00:00`;
//! callers pass that text already, since JSON values hold no datetimes. NaN and infinities can't
//! occur: a `serde_json::Value` holds none.

use serde_json::{Map, Number, Value};
use sha2::{Digest, Sha256};

/// The canonical text of `value`.
pub fn to_string(value: &Value) -> String {
    dumps(value, &CANONICAL)
}

/// How Python's `json.dumps` was called: `sort_keys`, `ensure_ascii`, and `indent`, with the
/// separators Python picks for them unless `compact` (`separators=(",", ":")`).
#[derive(Clone, Copy, Debug)]
pub struct Style {
    pub sort_keys: bool,
    pub ensure_ascii: bool,
    pub indent: Option<usize>,
    pub compact: bool,
}

/// `json.dumps(value, sort_keys=True, separators=(",", ":"))`.
pub const CANONICAL: Style = Style {
    sort_keys: true,
    ensure_ascii: true,
    indent: None,
    compact: true,
};
/// `json.dumps(value, ensure_ascii=False)`: what the plugin actions print.
pub const PRINTED: Style = Style {
    sort_keys: false,
    ensure_ascii: false,
    indent: None,
    compact: false,
};
/// `json.dumps(value, indent=2, ensure_ascii=False)`: confirmation requests.
pub const INDENTED: Style = Style {
    sort_keys: false,
    ensure_ascii: false,
    indent: Some(2),
    compact: false,
};
/// `json.dumps(value, indent=2)`: the state folder's settings and provider check.
pub const INDENTED_ASCII: Style = Style {
    sort_keys: false,
    ensure_ascii: true,
    indent: Some(2),
    compact: false,
};

/// `value` as Python's `json.dumps` prints it in `style`.
pub fn dumps(value: &Value, style: &Style) -> String {
    let mut out = String::new();
    write_value(&mut out, value, style, 0);
    out
}

/// The first 16 hex digits of the canonical text's SHA-256: Python's `content_digest`, part of
/// every create's Idempotency-Key.
pub fn content_digest(value: &Value) -> String {
    let digest = Sha256::digest(to_string(value).as_bytes());
    hex::encode(digest)[..16].to_string()
}

fn newline(out: &mut String, style: &Style, depth: usize) {
    if let Some(indent) = style.indent {
        out.push('\n');
        out.push_str(&" ".repeat(indent * depth));
    }
}

fn item_separator(out: &mut String, style: &Style) {
    out.push(',');
    if !style.compact && style.indent.is_none() {
        out.push(' ');
    }
}

fn write_value(out: &mut String, value: &Value, style: &Style, depth: usize) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(number) => write_number(out, number),
        Value::String(text) => write_string(out, text, style.ensure_ascii),
        Value::Array(items) if items.is_empty() => out.push_str("[]"),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    item_separator(out, style);
                }
                newline(out, style, depth + 1);
                write_value(out, item, style, depth + 1);
            }
            newline(out, style, depth);
            out.push(']');
        }
        Value::Object(map) => write_object(out, map, style, depth),
    }
}

fn write_object(out: &mut String, map: &Map<String, Value>, style: &Style, depth: usize) {
    if map.is_empty() {
        out.push_str("{}");
        return;
    }
    let mut keys: Vec<&String> = map.keys().collect();
    if style.sort_keys {
        keys.sort();
    }
    out.push('{');
    for (index, key) in keys.into_iter().enumerate() {
        if index > 0 {
            item_separator(out, style);
        }
        newline(out, style, depth + 1);
        write_string(out, key, style.ensure_ascii);
        out.push_str(if style.compact { ":" } else { ": " });
        write_value(out, &map[key], style, depth + 1);
    }
    newline(out, style, depth);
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

fn write_string(out: &mut String, text: &str, ensure_ascii: bool) {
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
            c if (c as u32) < 0x20 || (ensure_ascii && (c as u32) > 0x7e) => {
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

    #[test]
    fn dumps_matches_pythons_other_styles() {
        let value: Value = serde_json::from_str(
            r#"{"b":[1,2.5,{}],"a":{"x":[],"é":"\u007f\n😀"},"n":null,"t":true}"#,
        )
        .unwrap();
        assert_eq!(
            dumps(&value, &PRINTED),
            "{\"b\": [1, 2.5, {}], \"a\": {\"x\": [], \"é\": \"\x7f\\n😀\"}, \"n\": null, \"t\": true}"
        );
        assert_eq!(
            dumps(&value, &INDENTED),
            "{\n  \"b\": [\n    1,\n    2.5,\n    {}\n  ],\n  \"a\": {\n    \"x\": [],\n    \"é\": \"\x7f\\n😀\"\n  },\n  \"n\": null,\n  \"t\": true\n}"
        );
        assert_eq!(
            dumps(&value, &INDENTED_ASCII),
            "{\n  \"b\": [\n    1,\n    2.5,\n    {}\n  ],\n  \"a\": {\n    \"x\": [],\n    \"\\u00e9\": \"\\u007f\\n\\ud83d\\ude00\"\n  },\n  \"n\": null,\n  \"t\": true\n}"
        );
    }
}
