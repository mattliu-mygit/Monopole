//! `~/.netrc` read exactly as Python's `netrc` module reads it (CPython 3.13 `netrc.py`), which
//! Monopole, wandb, and `set-key`'s safety check use: quoted and backslash-escaped tokens, `#`
//! comments, `macdef` bodies ending at a blank line, the last entry for a host winning, and the
//! same parse errors and line numbers (including the module's quirk that a skipped comment or
//! macro line doesn't advance its line count).

use std::collections::BTreeMap;

/// One host's `(login, account, password)`, empty when the entry left one out.
pub type Host = (String, String, String);

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Netrc {
    pub hosts: BTreeMap<String, Host>,
    pub macros: BTreeMap<String, Vec<String>>,
}

/// Python's `NetrcParseError`: its message and the line the lexer had reached.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub msg: String,
    pub lineno: usize,
}

struct Lexer<'a> {
    chars: Vec<char>,
    position: usize,
    lineno: usize,
    pushback: Vec<Option<String>>,
    _text: &'a str,
}

impl<'a> Lexer<'a> {
    fn read_char(&mut self) -> Option<char> {
        let found = self.chars.get(self.position).copied();
        if found.is_some() {
            self.position += 1;
        }
        if found == Some('\n') {
            self.lineno += 1;
        }
        found
    }

    /// `instream.readline()`: the rest of the line, newline included, without counting it.
    fn readline(&mut self) -> String {
        let mut line = String::new();
        while let Some(&c) = self.chars.get(self.position) {
            self.position += 1;
            line.push(c);
            if c == '\n' {
                break;
            }
        }
        line
    }

    /// `_netrclex.get_token`: None at the end of the text. Like Python's, the escaped
    /// character after a backslash is read even at the end (then nothing is added).
    fn get_token(&mut self) -> Option<String> {
        if !self.pushback.is_empty() {
            return self.pushback.remove(0);
        }
        let whitespace = |c: char| matches!(c, '\n' | '\t' | '\r' | ' ');
        while let Some(c) = self.read_char() {
            if whitespace(c) {
                continue;
            }
            let mut token = String::new();
            if c == '"' {
                while let Some(c) = self.read_char() {
                    if c == '"' {
                        return Some(token);
                    }
                    let c = if c == '\\' { self.read_char() } else { Some(c) };
                    token.extend(c);
                }
            } else {
                let c = if c == '\\' { self.read_char() } else { Some(c) };
                token.extend(c);
                while let Some(c) = self.read_char() {
                    if whitespace(c) {
                        return Some(token);
                    }
                    let c = if c == '\\' { self.read_char() } else { Some(c) };
                    token.extend(c);
                }
            }
            return Some(token);
        }
        None
    }
}

/// Parses netrc text as `netrc.netrc(path)` does for a file that isn't `~/.netrc` itself (so
/// without the ownership and permission check).
pub fn parse(text: &str) -> Result<Netrc, ParseError> {
    let mut lexer = Lexer {
        chars: text.chars().collect(),
        position: 0,
        lineno: 1,
        pushback: Vec::new(),
        _text: text,
    };
    let mut found = Netrc::default();
    let error = |msg: String, lexer: &Lexer| ParseError {
        msg,
        lineno: lexer.lineno,
    };
    loop {
        let saved_lineno = lexer.lineno;
        let Some(toplevel) = lexer.get_token() else {
            break;
        };
        let entry_name = if toplevel.starts_with('#') {
            if lexer.lineno == saved_lineno && toplevel.chars().count() == 1 {
                lexer.readline();
            }
            continue;
        } else if toplevel == "machine" {
            lexer.get_token()
        } else if toplevel == "default" {
            Some("default".to_string())
        } else if toplevel == "macdef" {
            let name = lexer.get_token();
            let key = name.clone().unwrap_or_else(|| "None".into());
            let mut lines = Vec::new();
            loop {
                let line = lexer.readline();
                if line.is_empty() {
                    found.macros.insert(key, lines);
                    return Err(error(
                        "Macro definition missing null line terminator.".into(),
                        &lexer,
                    ));
                }
                if line == "\n" {
                    break;
                }
                lines.push(line);
            }
            found.macros.insert(key, lines);
            continue;
        } else {
            return Err(error(
                format!("bad toplevel token {}", py_repr(&toplevel)),
                &lexer,
            ));
        };
        let entry_name = match entry_name {
            Some(name) if !name.is_empty() => name,
            _ => {
                return Err(error(
                    format!("missing {} name", py_repr(&toplevel)),
                    &lexer,
                ));
            }
        };
        let (mut login, mut account, mut password) = (String::new(), String::new(), String::new());
        loop {
            let previous_lineno = lexer.lineno;
            let token = lexer.get_token();
            if let Some(token) = &token
                && token.starts_with('#')
            {
                if lexer.lineno == previous_lineno {
                    lexer.readline();
                }
                continue;
            }
            match token.as_deref() {
                None | Some("machine" | "default" | "macdef") => {
                    found
                        .hosts
                        .insert(entry_name.clone(), (login, account, password));
                    lexer.pushback.push(token);
                    break;
                }
                Some("login" | "user") => login = lexer.get_token().unwrap_or_default(),
                Some("account") => account = lexer.get_token().unwrap_or_default(),
                Some("password") => password = lexer.get_token().unwrap_or_default(),
                Some(other) => {
                    return Err(error(
                        format!("bad follower token {}", py_repr(other)),
                        &lexer,
                    ));
                }
            }
        }
    }
    Ok(found)
}

/// Python's `repr` of a string, as `%r` prints it in the parse errors.
fn py_repr(text: &str) -> String {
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
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// `authenticators(host)`: the host's entry, else the `default` entry.
pub fn authenticators<'a>(netrc: &'a Netrc, host: &str) -> Option<&'a Host> {
    netrc.hosts.get(host).or_else(|| netrc.hosts.get("default"))
}

/// Python's `\s` in a `str` pattern: Unicode whitespace plus U+001C..U+001F.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Which token of an entry: the keyword's span and its value's span, if any.
type Span = (usize, usize);
type Pair = (Span, Option<Span>);

/// Each `machine` or `default` entry of netrc text as (keyword, value) token spans, starting
/// with `machine` and its host, or `default` and none (`plugin/keys.py` `_netrc_entries`).
///
/// Roughly how Python's netrc module reads the file; it also reads quoted and escaped tokens,
/// which this does not, and `checked_with_key` refuses an edit that went wrong because of that.
/// Tokens split on whitespace; `machine`, `default`, and `macdef` start an entry only in keyword
/// position, never as the value of `login` (or `user`), `account`, or `password`; a `#` in
/// keyword position comments out the rest of its line; and a macro's body runs from the line
/// after its name to the next blank line.
fn entries(text: &str) -> Vec<Vec<Pair>> {
    let next_token = |from: usize| -> Option<Span> {
        let rest = &text[from..];
        let start = from + rest.find(|c: char| !py_space(c))?;
        let end = text[start..]
            .find(py_space)
            .map_or(text.len(), |offset| start + offset);
        Some((start, end))
    };
    let mut found: Vec<Vec<Pair>> = Vec::new();
    let mut pending: Option<Span> = None;
    let mut position = 0;
    while let Some(span) = next_token(position) {
        position = span.1;
        let token = &text[span.0..span.1];
        if let Some(keyword) = pending.take() {
            if let Some(last) = found.last_mut() {
                last.push((keyword, Some(span)));
            }
        } else if token.starts_with('#') {
            position = text[span.0..].find('\n').map_or(text.len(), |o| span.0 + o);
        } else if token == "macdef" {
            let name = next_token(position);
            let name_line_end = name.and_then(|n| text[n.1..].find('\n').map(|o| n.1 + o));
            let body_end = name_line_end.and_then(|end| text[end..].find("\n\n").map(|o| end + o));
            position = body_end.map_or(text.len(), |end| end + 2);
        } else if token == "machine" || token == "default" {
            found.push(Vec::new());
            if token == "machine" {
                pending = Some(span);
            } else {
                found.last_mut().unwrap().push((span, None));
            }
        } else if matches!(token, "login" | "user" | "account" | "password") {
            pending = Some(span);
        } else if let Some(last) = found.last_mut() {
            last.push((span, None));
        }
    }
    if let (Some(keyword), Some(last)) = (pending, found.last_mut()) {
        last.push((keyword, None));
    }
    found
}

/// `text` with `machine`'s entry holding `password` (`netrc_with_key`): only the password's
/// value changes, and every other byte, including the entry's other tokens and comments, stays.
/// With several entries for `machine`, the last, which netrc readers use, changes. An entry
/// without a password gets one, and a login "user" when it has none; a file without the entry
/// gets it appended.
pub fn with_key(text: &str, machine: &str, password: &str) -> String {
    let word = |span: Span| &text[span.0..span.1];
    let found: Vec<Vec<Pair>> = entries(text)
        .into_iter()
        .filter(|entry| {
            word(entry[0].0) == "machine" && entry[0].1.is_some_and(|v| word(v) == machine)
        })
        .collect();
    let Some(entry) = found.last() else {
        let separator = if text.is_empty() || text.ends_with('\n') {
            ""
        } else {
            "\n"
        };
        return format!(
            "{text}{separator}machine {machine}\n  login user\n  password {password}\n"
        );
    };
    for (keyword, value) in entry {
        if word(*keyword) == "password" {
            return match value {
                None => format!("{} {password}{}", &text[..keyword.1], &text[keyword.1..]),
                Some(value) => format!("{}{password}{}", &text[..value.0], &text[value.1..]),
            };
        }
    }
    let has_login = entry
        .iter()
        .any(|(keyword, _)| matches!(word(*keyword), "login" | "user"));
    let login = if has_login { "" } else { " login user" };
    let end = entry
        .iter()
        .map(|(keyword, value)| value.unwrap_or(*keyword).1)
        .max()
        .unwrap();
    format!(
        "{}{login} password {password}{}",
        &text[..end],
        &text[end..]
    )
}

/// Why `checked_with_key` refused an edit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditRefused {
    /// The file as it is doesn't parse.
    Unreadable(ParseError),
    /// The edited file wouldn't parse, or would change more than the password.
    Unsafe,
}

/// `with_key(text, machine, password)`, refused unless Python's netrc module reads the old and
/// new text, and the new text gives `machine` `password`, keeps its login (or "user" where it had
/// none) and account, and keeps every other entry and macro (`_checked_netrc`).
pub fn checked_with_key(text: &str, machine: &str, password: &str) -> Result<String, EditRefused> {
    let old = parse(text).map_err(EditRefused::Unreadable)?;
    let new_text = with_key(text, machine, password);
    let new = parse(&new_text).map_err(|_| EditRefused::Unsafe)?;
    let (login, account, _) = old.hosts.get(machine).cloned().unwrap_or_default();
    let mut expected = old.hosts.clone();
    let login = if login.is_empty() {
        "user".to_string()
    } else {
        login
    };
    expected.insert(machine.to_string(), (login, account, password.to_string()));
    if new.hosts != expected || new.macros != old.macros {
        return Err(EditRefused::Unsafe);
    }
    Ok(new_text)
}
