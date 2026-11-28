//! Python's text and number rules where the plugin's output depends on them: `str.isspace`,
//! `strip`, `split`, `round(x, 4)`, and `f"{x:.2f}"`.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Number, Value};

/// Python's `str.isspace` for one character: Unicode White_Space plus the separators
/// U+001C through U+001F, which Python counts and Rust's `char::is_whitespace` does not.
pub fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

pub fn py_strip(text: &str) -> &str {
    text.trim_matches(py_isspace)
}

/// Python's `str.splitlines()`: lines split at every line boundary Python knows, without them.
pub fn py_splitlines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((index, c)) = chars.next() {
        if matches!(
            c,
            '\n' | '\r'
                | '\u{0b}'
                | '\u{0c}'
                | '\u{1c}'
                | '\u{1d}'
                | '\u{1e}'
                | '\u{85}'
                | '\u{2028}'
                | '\u{2029}'
        ) {
            lines.push(&text[start..index]);
            start = index + c.len_utf8();
            if c == '\r' && chars.peek().is_some_and(|(_, next)| *next == '\n') {
                chars.next();
                start += 1;
            }
        }
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

/// `text` with its whitespace collapsed to single spaces, cut to `limit` characters with "…".
pub fn one_line(text: Option<&str>, limit: usize) -> Option<String> {
    let flat = text?
        .split(py_isspace)
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if flat.is_empty() {
        return None;
    }
    if flat.chars().count() <= limit {
        return Some(flat);
    }
    let cut: String = flat.chars().take(limit - 1).collect();
    Some(format!("{}…", cut.trim_end_matches(py_isspace)))
}

static SENTENCE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(.+?[.!?])(\s|$)").expect("valid pattern"));

/// The first sentence of `text`, on one line, cut to `limit` characters.
pub fn first_sentence(text: Option<&str>, limit: usize) -> Option<String> {
    let line = one_line(text, 10_000)?;
    let sentence = SENTENCE
        .captures(&line)
        .map(|found| found[1].to_string())
        .unwrap_or_else(|| line.clone());
    one_line(Some(&sentence), limit)
}

/// Python's `str.capitalize` for ASCII words such as stage names.
pub fn capitalize(word: &str) -> String {
    let mut chars = word.chars();
    match chars.next() {
        Some(first) => first
            .to_uppercase()
            .chain(chars.flat_map(char::to_lowercase))
            .collect(),
        None => String::new(),
    }
}

/// Python's `round(value, 4)` for a float: the nearest double to the correctly rounded decimal.
pub fn round4(value: f64) -> f64 {
    format!("{value:.4}")
        .parse()
        .expect("a formatted float parses")
}

/// A JSON float or integer as Python's `f"{value:.2f}"` prints it.
pub fn fixed2(value: &Value) -> String {
    format!("{:.2}", value.as_f64().unwrap_or(f64::NAN))
}

/// A JSON number from a float, or null for NaN and infinities, which JSON can't hold.
pub fn float(value: f64) -> Value {
    Number::from_f64(value).map_or(Value::Null, Value::Number)
}

/// `round(b - a, 4)` on two JSON numbers, keeping Python's types: two integers give an integer.
pub fn rounded_difference(b: &Value, a: &Value) -> Value {
    match (b.as_i64(), a.as_i64()) {
        (Some(b), Some(a)) if b.checked_sub(a).is_some() => Value::from(b - a),
        _ => match (b.as_f64(), a.as_f64()) {
            (Some(b), Some(a)) => float(round4(b - a)),
            _ => Value::Null,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_line_collapses_whitespace_and_cuts_with_an_ellipsis() {
        assert_eq!(
            one_line(Some("  a\n\tb \u{1f} c "), 100).as_deref(),
            Some("a b c")
        );
        assert_eq!(one_line(Some("   "), 100), None);
        assert_eq!(one_line(None, 100), None);
        assert_eq!(one_line(Some("abc def"), 5).as_deref(), Some("abc…"));
        assert_eq!(one_line(Some("éééééé"), 4).as_deref(), Some("ééé…"));
    }

    #[test]
    fn first_sentence_stops_at_the_first_terminal_mark_before_a_space() {
        let text = "Targets outcome.command and outcome.test. It also trims prose.";
        assert_eq!(
            first_sentence(Some(text), 240).as_deref(),
            Some("Targets outcome.command and outcome.test.")
        );
        assert_eq!(
            first_sentence(Some("No mark"), 240).as_deref(),
            Some("No mark")
        );
    }

    #[test]
    fn rounding_and_fixed_digits_match_python() {
        assert_eq!(round4(0.625_000_01), 0.625);
        assert_eq!(fixed2(&float(0.625)), "0.62");
        assert_eq!(fixed2(&float(0.375)), "0.38");
        assert_eq!(fixed2(&Value::from(1)), "1.00");
        assert_eq!(
            rounded_difference(&Value::from(3), &Value::from(1)),
            Value::from(2)
        );
        assert_eq!(rounded_difference(&float(0.35), &float(0.15)), float(0.2));
    }
}
