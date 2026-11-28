//! Python's `json.loads` (CPython 3.13's C scanner) over writer output: the same values, and on
//! failure the same `JSONDecodeError` text, such as `Expecting value: line 1 column 1 (char 0)`,
//! since a rejection's message is persisted and goes back to the writer as its correction.
//!
//! Differences that can't matter to a proposal: `NaN`, `Infinity`, `-Infinity`, and floats out
//! of range parse as `null` (every proposal field rejects both alike); integers beyond 64 bits
//! parse as floats; a lone surrogate escape becomes U+FFFD.

use serde_json::{Map, Number, Value};

/// A `JSONDecodeError`'s `str()`.
pub type DecodeError = String;

struct Scanner {
    chars: Vec<char>,
}

enum Failure {
    /// `StopIteration(idx)`: no value starts here ("Expecting value").
    Stop(usize),
    /// A message at a position.
    At(&'static str, usize),
}

fn error_text(chars: &[char], message: &str, pos: usize) -> String {
    let before = &chars[..pos.min(chars.len())];
    let line = before.iter().filter(|c| **c == '\n').count() + 1;
    let column = match before.iter().rposition(|c| *c == '\n') {
        Some(newline) => pos - newline,
        None => pos + 1,
    };
    format!("{message}: line {line} column {column} (char {pos})")
}

/// `json.loads(text)`.
pub fn loads(text: &str) -> Result<Value, DecodeError> {
    let scanner = Scanner {
        chars: text.chars().collect(),
    };
    let chars = &scanner.chars;
    if chars.first() == Some(&'\u{feff}') {
        return Err(error_text(
            chars,
            "Unexpected UTF-8 BOM (decode using utf-8-sig)",
            0,
        ));
    }
    let start = scanner.whitespace(0);
    let (value, end) = match scanner.value(start) {
        Ok(found) => found,
        Err(Failure::Stop(at)) => return Err(error_text(chars, "Expecting value", at)),
        Err(Failure::At(message, at)) => return Err(error_text(chars, message, at)),
    };
    let end = scanner.whitespace(end);
    if end != chars.len() {
        return Err(error_text(chars, "Extra data", end));
    }
    Ok(value)
}

impl Scanner {
    fn at(&self, index: usize) -> Option<char> {
        self.chars.get(index).copied()
    }

    fn whitespace(&self, mut index: usize) -> usize {
        while matches!(self.at(index), Some(' ' | '\t' | '\n' | '\r')) {
            index += 1;
        }
        index
    }

    fn literal(&self, index: usize, word: &str) -> bool {
        (index..)
            .zip(word.chars())
            .all(|(i, expected)| self.at(i) == Some(expected))
    }

    fn value(&self, index: usize) -> Result<(Value, usize), Failure> {
        match self.at(index) {
            None => Err(Failure::Stop(index)),
            Some('"') => self
                .string(index + 1)
                .map(|(s, end)| (Value::String(s), end)),
            Some('{') => self.object(index + 1),
            Some('[') => self.array(index + 1),
            Some('n') if self.literal(index, "null") => Ok((Value::Null, index + 4)),
            Some('t') if self.literal(index, "true") => Ok((Value::Bool(true), index + 4)),
            Some('f') if self.literal(index, "false") => Ok((Value::Bool(false), index + 5)),
            Some('N') if self.literal(index, "NaN") => Ok((Value::Null, index + 3)),
            Some('I') if self.literal(index, "Infinity") => Ok((Value::Null, index + 8)),
            Some('-') if self.literal(index, "-Infinity") => Ok((Value::Null, index + 9)),
            Some(_) => self.number(index),
        }
    }

    fn number(&self, start: usize) -> Result<(Value, usize), Failure> {
        let digit = |i: usize| self.at(i).is_some_and(|c| c.is_ascii_digit());
        let mut i = start;
        if self.at(i) == Some('-') {
            i += 1;
        }
        match self.at(i) {
            Some('0') => i += 1,
            Some('1'..='9') => {
                while digit(i) {
                    i += 1;
                }
            }
            _ => return Err(Failure::Stop(start)),
        }
        let mut float = false;
        if self.at(i) == Some('.') && digit(i + 1) {
            float = true;
            i += 1;
            while digit(i) {
                i += 1;
            }
        }
        if matches!(self.at(i), Some('e' | 'E')) {
            let mut j = i + 1;
            if matches!(self.at(j), Some('+' | '-')) {
                j += 1;
            }
            if digit(j) {
                float = true;
                while digit(j) {
                    j += 1;
                }
                i = j;
            }
        }
        let text: String = self.chars[start..i].iter().collect();
        let value = if float {
            text.parse::<f64>()
                .ok()
                .and_then(Number::from_f64)
                .map_or(Value::Null, Value::Number)
        } else if let Ok(n) = text.parse::<i64>() {
            Value::from(n)
        } else if let Ok(n) = text.parse::<u64>() {
            Value::from(n)
        } else {
            text.parse::<f64>()
                .ok()
                .and_then(Number::from_f64)
                .map_or(Value::Null, Value::Number)
        };
        Ok((value, i))
    }

    fn hex4(&self, index: usize) -> Option<u32> {
        let mut code = 0;
        for i in index..index + 4 {
            code = code * 16 + self.at(i)?.to_digit(16)?;
        }
        Some(code)
    }

    /// `scanstring`: `end` is just past the opening quote.
    fn string(&self, end: usize) -> Result<(String, usize), Failure> {
        let begin = end - 1;
        let mut out = String::new();
        let mut i = end;
        loop {
            let Some(c) = self.at(i) else {
                return Err(Failure::At("Unterminated string starting at", begin));
            };
            match c {
                '"' => return Ok((out, i + 1)),
                '\\' => {
                    let Some(escape) = self.at(i + 1) else {
                        return Err(Failure::At("Unterminated string starting at", begin));
                    };
                    if escape != 'u' {
                        out.push(match escape {
                            '"' => '"',
                            '\\' => '\\',
                            '/' => '/',
                            'b' => '\u{8}',
                            'f' => '\u{c}',
                            'n' => '\n',
                            'r' => '\r',
                            't' => '\t',
                            _ => return Err(Failure::At("Invalid \\escape", i)),
                        });
                        i += 2;
                        continue;
                    }
                    let Some(mut code) = self.hex4(i + 2) else {
                        return Err(Failure::At("Invalid \\uXXXX escape", i + 1));
                    };
                    i += 6;
                    if (0xd800..0xdc00).contains(&code)
                        && self.at(i) == Some('\\')
                        && self.at(i + 1) == Some('u')
                        && let Some(low) = self.hex4(i + 2)
                        && (0xdc00..0xe000).contains(&low)
                    {
                        code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                        i += 6;
                    }
                    out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                }
                c if (c as u32) < 0x20 => {
                    return Err(Failure::At("Invalid control character at", i));
                }
                c => {
                    out.push(c);
                    i += 1;
                }
            }
        }
    }

    fn object(&self, start: usize) -> Result<(Value, usize), Failure> {
        let mut map = Map::new();
        let mut i = self.whitespace(start);
        if self.at(i) == Some('}') {
            return Ok((Value::Object(map), i + 1));
        }
        loop {
            if self.at(i) != Some('"') {
                return Err(Failure::At(
                    "Expecting property name enclosed in double quotes",
                    i,
                ));
            }
            let (key, end) = self.string(i + 1)?;
            i = self.whitespace(end);
            if self.at(i) != Some(':') {
                return Err(Failure::At("Expecting ':' delimiter", i));
            }
            i = self.whitespace(i + 1);
            let (value, end) = self.value(i)?;
            map.insert(key, value);
            i = self.whitespace(end);
            match self.at(i) {
                Some('}') => return Ok((Value::Object(map), i + 1)),
                Some(',') => {}
                _ => return Err(Failure::At("Expecting ',' delimiter", i)),
            }
            let comma = i;
            i = self.whitespace(i + 1);
            if self.at(i) == Some('}') {
                return Err(Failure::At(
                    "Illegal trailing comma before end of object",
                    comma,
                ));
            }
        }
    }

    fn array(&self, start: usize) -> Result<(Value, usize), Failure> {
        let mut items = Vec::new();
        let mut i = self.whitespace(start);
        if self.at(i) == Some(']') {
            return Ok((Value::Array(items), i + 1));
        }
        loop {
            let (value, end) = self.value(i)?;
            items.push(value);
            i = self.whitespace(end);
            match self.at(i) {
                Some(']') => return Ok((Value::Array(items), i + 1)),
                Some(',') => {}
                _ => return Err(Failure::At("Expecting ',' delimiter", i)),
            }
            let comma = i;
            i = self.whitespace(i + 1);
            if self.at(i) == Some(']') {
                return Err(Failure::At(
                    "Illegal trailing comma before end of array",
                    comma,
                ));
            }
        }
    }
}
