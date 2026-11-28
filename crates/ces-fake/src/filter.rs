//! The part of CES's filter language Monopole sends: `field = value` comparisons joined by AND
//! and OR, with parentheses; AND binds tighter. A field is `i.<name>` (the Case input, or a
//! Trajectory's root Case input) or `depth`; a value is `null`, a number, `true`/`false`, or a
//! JSON string. A missing field equals `null`.

use serde_json::Value;

#[derive(Debug, Clone)]
pub enum Filter {
    Equals(String, Value),
    And(Box<Filter>, Box<Filter>),
    Or(Box<Filter>, Box<Filter>),
}

impl Filter {
    pub fn parse(text: &str) -> Result<Filter, String> {
        let tokens = tokenize(text)?;
        let mut parser = Parser { tokens, at: 0 };
        let filter = parser.or()?;
        if parser.at != parser.tokens.len() {
            return Err(format!(
                "unexpected {:?} in filter",
                parser.tokens[parser.at]
            ));
        }
        Ok(filter)
    }

    /// Whether a target matches; `field` resolves a field name to its value (Null when absent).
    pub fn matches(&self, field: &dyn Fn(&str) -> Value) -> bool {
        match self {
            Filter::Equals(name, expected) => same(&field(name), expected),
            Filter::And(a, b) => a.matches(field) && b.matches(field),
            Filter::Or(a, b) => a.matches(field) || b.matches(field),
        }
    }
}

fn same(found: &Value, expected: &Value) -> bool {
    match (found, expected) {
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        _ => found == expected,
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Word(String),
    Literal(Value),
    Equals,
    Open,
    Close,
}

fn tokenize(text: &str) -> Result<Vec<Token>, String> {
    let chars: Vec<char> = text.chars().collect();
    let mut tokens = Vec::new();
    let mut at = 0;
    while at < chars.len() {
        let c = chars[at];
        if c.is_whitespace() {
            at += 1;
        } else if c == '=' {
            tokens.push(Token::Equals);
            at += 1;
        } else if c == '(' {
            tokens.push(Token::Open);
            at += 1;
        } else if c == ')' {
            tokens.push(Token::Close);
            at += 1;
        } else if c == '"' {
            let start = at;
            at += 1;
            while at < chars.len() && chars[at] != '"' {
                if chars[at] == '\\' {
                    at += 1;
                }
                at += 1;
            }
            at += 1;
            let literal: String = chars[start..at.min(chars.len())].iter().collect();
            let value: Value = serde_json::from_str(&literal)
                .map_err(|error| format!("bad string {literal}: {error}"))?;
            tokens.push(Token::Literal(value));
        } else {
            let start = at;
            while at < chars.len()
                && !chars[at].is_whitespace()
                && !matches!(chars[at], '=' | '(' | ')' | '"')
            {
                at += 1;
            }
            let word: String = chars[start..at].iter().collect();
            tokens.push(match word.as_str() {
                "null" => Token::Literal(Value::Null),
                "true" => Token::Literal(Value::Bool(true)),
                "false" => Token::Literal(Value::Bool(false)),
                _ => match serde_json::from_str::<serde_json::Number>(&word) {
                    Ok(number) => Token::Literal(Value::Number(number)),
                    Err(_) => Token::Word(word),
                },
            });
        }
    }
    Ok(tokens)
}

struct Parser {
    tokens: Vec<Token>,
    at: usize,
}

impl Parser {
    fn peek_word(&self, word: &str) -> bool {
        matches!(self.tokens.get(self.at), Some(Token::Word(w)) if w.eq_ignore_ascii_case(word))
    }

    fn or(&mut self) -> Result<Filter, String> {
        let mut left = self.and()?;
        while self.peek_word("OR") {
            self.at += 1;
            left = Filter::Or(Box::new(left), Box::new(self.and()?));
        }
        Ok(left)
    }

    fn and(&mut self) -> Result<Filter, String> {
        let mut left = self.factor()?;
        while self.peek_word("AND") {
            self.at += 1;
            left = Filter::And(Box::new(left), Box::new(self.factor()?));
        }
        Ok(left)
    }

    fn factor(&mut self) -> Result<Filter, String> {
        match self.tokens.get(self.at).cloned() {
            Some(Token::Open) => {
                self.at += 1;
                let inner = self.or()?;
                if self.tokens.get(self.at) != Some(&Token::Close) {
                    return Err("missing )".into());
                }
                self.at += 1;
                Ok(inner)
            }
            Some(Token::Word(field)) => {
                if self.tokens.get(self.at + 1) != Some(&Token::Equals) {
                    return Err(format!("only = is supported after {field}"));
                }
                let Some(Token::Literal(value)) = self.tokens.get(self.at + 2).cloned() else {
                    return Err(format!("{field} = needs a value"));
                };
                self.at += 3;
                Ok(Filter::Equals(field, value))
            }
            other => Err(format!("unexpected {other:?}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn and_binds_tighter_than_or_and_null_matches_missing() {
        let filter = Filter::parse(
            r#"i.step_index = 0 AND i.agent_id = null AND (i.session_trajectory_id = "a" OR i.session_trajectory_id = "b")"#,
        )
        .unwrap();
        let row = |input: Value| move |name: &str| input[name.trim_start_matches("i.")].clone();
        assert!(filter.matches(&row(json!({"step_index": 0, "session_trajectory_id": "b"}))));
        assert!(!filter.matches(&row(json!({"step_index": 1, "session_trajectory_id": "b"}))));
        assert!(!filter.matches(&row(
            json!({"step_index": 0, "agent_id": "x", "session_trajectory_id": "a"})
        )));
        assert!(Filter::parse("depth = 0").unwrap().matches(&|_| json!(0)));
    }
}
