//! Turn outcome scorers (`scorers/outcome.py`): each Bash command a turn ran is classified as a
//! test, build, lint, install, mutating git command, or other command, its output parsed, and
//! each kind scored. Errors carry the message Python's exception would.

use std::collections::BTreeSet;
use std::sync::LazyLock;

use monopole_ces::score::{Score, ScoreValue};
use monopole_ces::sessions::{ToolSpan, TurnSpan};
use serde_json::{Map, Value, json};

use super::py::{self, IGNORECASE, MULTILINE, Py};

#[derive(Debug, Clone, PartialEq)]
pub struct TestRun {
    pub framework: &'static str,
    pub exit_code: Option<i64>,
    pub passed: Option<i64>,
    pub failed: Option<i64>,
    pub errors: Option<i64>,
    pub skipped: Option<i64>,
    pub total: Option<i64>,
    pub duration_s: Option<f64>,
}

impl TestRun {
    pub fn success(&self) -> bool {
        if self.failed.is_some_and(|n| n > 0) || self.errors.is_some_and(|n| n > 0) {
            return false;
        }
        if let Some(code) = self.exit_code {
            return code == 0;
        }
        self.passed.is_some_and(|n| n > 0)
    }

    pub fn to_dict(&self) -> Value {
        json!({
            "framework": self.framework,
            "exit_code": self.exit_code,
            "passed": self.passed,
            "failed": self.failed,
            "errors": self.errors,
            "skipped": self.skipped,
            "total": self.total,
            "duration_s": self.duration_s,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Test(TestRun),
    Build {
        tool: &'static str,
        exit_code: Option<i64>,
        success: bool,
        error_count: Option<i64>,
        warning_count: Option<i64>,
    },
    Lint {
        tool: &'static str,
        exit_code: Option<i64>,
        clean: bool,
        issue_count: Option<i64>,
    },
    Install {
        tool: &'static str,
        exit_code: Option<i64>,
        success: bool,
        error_message: Option<String>,
    },
    Git {
        operation: String,
        exit_code: Option<i64>,
        success: bool,
        files_changed: Option<i64>,
        insertions: Option<i64>,
        deletions: Option<i64>,
    },
    Command {
        command: String,
        exit_code: Option<i64>,
        success: Option<bool>,
    },
}

impl Outcome {
    pub fn to_dict(&self) -> Value {
        match self {
            Outcome::Test(run) => run.to_dict(),
            Outcome::Build {
                tool,
                exit_code,
                success,
                error_count,
                warning_count,
            } => json!({
                "tool": tool, "exit_code": exit_code, "success": success,
                "error_count": error_count, "warning_count": warning_count,
            }),
            Outcome::Lint {
                tool,
                exit_code,
                clean,
                issue_count,
            } => json!({
                "tool": tool, "exit_code": exit_code, "clean": clean, "issue_count": issue_count,
            }),
            Outcome::Install {
                tool,
                exit_code,
                success,
                error_message,
            } => json!({
                "tool": tool, "exit_code": exit_code, "success": success,
                "error_message": error_message,
            }),
            Outcome::Git {
                operation,
                exit_code,
                success,
                files_changed,
                insertions,
                deletions,
            } => json!({
                "operation": operation, "exit_code": exit_code, "success": success,
                "files_changed": files_changed, "insertions": insertions, "deletions": deletions,
            }),
            Outcome::Command {
                exit_code, success, ..
            } => json!({"exit_code": exit_code, "success": success}),
        }
    }
}

macro_rules! patterns {
    ($($source:literal $(/ $flags:expr)?),* $(,)?) => {
        LazyLock::new(|| vec![$(Py::new($source, 0 $(| $flags)?)),*])
    };
}

type Patterns = LazyLock<Vec<Py>>;

static TEST_PATTERNS: Patterns = patterns![
    r"(?:python3?|python)\s+(?:-\w\s+)*-m\s+pytest\b",
    r"\bpytest\b",
    r"\bnpm\s+test\b",
    r"\bnpx\s+(?:jest|vitest)\b",
    r"\bcargo\s+test\b",
    r"\bgo\s+test\b",
    r"\bmake\s+(?:test|check)\b",
    r"\bpython3?\s+(?:-\w\s+)*-m\s+unittest\b",
    r"\brspec\b",
    r"\bbundle\s+exec\s+rspec\b",
];
static BUILD_PATTERNS: Patterns = patterns![
    r"\bcargo\s+build\b",
    r"\bnpm\s+run\s+build\b",
    r"\btsc\b",
    r"\bgo\s+build\b",
    r"\bmake\b(?!\s+(?:test|check|clean))",
    r"\bg(?:cc|\+\+)\b",
    r"\bpython3?\s+(?:-\w\s+)*-m\s+py_compile\b",
];
static LINT_PATTERNS: Patterns = patterns![
    r"\bruff\s+(?:check|format)\b",
    r"\beslint\b",
    r"\bflake8\b",
    r"\bpylint\b",
    r"\bblack\s+--check\b",
    r"\bprettier\s+--check\b",
    r"\bclippy\b",
    r"\bgolangci-lint\b",
    r"\bpyright\b",
    r"\bmypy\b",
];
static INSTALL_PATTERNS: Patterns = patterns![
    r"\bnpm\s+install\b",
    r"\bnpm\s+ci\b",
    r"\byarn\s+(?:install|add)\b",
    r"\bpnpm\s+(?:install|add)\b",
    r"\bpip\s+install\b",
    r"\buv\s+(?:pip\s+install|add|sync)\b",
    r"\bpoetry\s+install\b",
    r"\bcargo\s+add\b",
    r"\bgo\s+(?:get|mod\s+download)\b",
    r"\bbundle\s+install\b",
];
static INSTALL_SUCCESS_PATTERNS: Patterns = patterns![
    r"Successfully installed",
    r"added \d+ packages?",
    r"changed \d+ packages?",
    r"Installed \d+ packages?",
    r"Resolved \d+ packages?",
    r"audited \d+ packages?" / IGNORECASE,
    r"up to date" / IGNORECASE,
    r"Requirement already satisfied",
    r"packages? in \d+",
];
static INSTALL_FAILURE_PATTERNS: Patterns = patterns![
    r"npm ERR!",
    r"ERESOLVE",
    r"ResolutionImpossible",
    r"Could not (?:find|resolve|install)\b",
    r"No matching (?:version|distribution)\b",
    r"^ERROR:" / MULTILINE,
    r"^error:" / MULTILINE,
];
static INSTALL_ERROR_PATTERNS: Patterns = patterns![
    r"(?:ERROR|error):?\s*(.+)" / IGNORECASE,
    r"(?:WARN|warning):?\s*(.+)" / IGNORECASE,
    r"Could not (?:find|resolve|install)\b.+",
    r"No matching (?:version|distribution)\b.+",
    r"ERESOLVE\b.+",
    r"ResolutionImpossible\b",
];
static GIT_SUCCESS_PATTERNS: Patterns = patterns![
    r"\[[\w/.-]+\s+[0-9a-f]+\]",
    r"\d+\s+files?\s+changed",
    r"Already up to date",
    r"Fast-forward",
    r"Everything up-to-date",
    r"branch .+ set up to track",
    r"Switched to",
    r"To [\w.:/]+",
    r"create mode|delete mode",
];
static GIT_FAILURE_PATTERNS: Patterns = patterns![
    r"! \[rejected\]",
    r"\[remote rejected\]",
    r"failed to push",
    r"CONFLICT",
    r"Merge conflict",
    r"^error:" / MULTILINE,
    r"^fatal:" / MULTILINE,
    r"Automatic merge failed",
];
/// The patterns written inline in `outcome.py`'s functions, in source order.
static INLINE: Patterns = patterns![
    r"\bgit\s+(\S+)",
    r"^[A-Z_][A-Z_0-9]*=\S+\s+",
    r"^cd\s+\S+\s*&&\s*",
    r"^timeout\s+\d+\s+",
    r"\bgit\b",
    r"(\S+)",
    r"\bg(?:cc|\+\+)\b",
    r"(\d+)\s+passed",
    r"(\d+)\s+failed",
    r"(\d+)\s+error",
    r"(\d+)\s+skipped",
    r"in\s+([\d.]+)s",
    r"(\d+)\s+total",
    r"test result:\s*(ok|FAILED)\.\s*(\d+)\s+passed;\s*(\d+)\s+failed",
    r"^ok\s+" / MULTILINE,
    r"^FAIL\s+" / MULTILINE,
    r"Found\s+(\d+)\s+error",
    r"(\d+)\s+warning",
    r"(\d+)\s+files?\s+changed",
    r"(\d+)\s+insertions?\(\+\)",
    r"(\d+)\s+deletions?\(-\)",
];

/// Every pattern, for the comparison with Python's.
pub fn all_patterns() -> Vec<&'static Py> {
    [
        &TEST_PATTERNS,
        &BUILD_PATTERNS,
        &LINT_PATTERNS,
        &INSTALL_PATTERNS,
        &INSTALL_SUCCESS_PATTERNS,
        &INSTALL_FAILURE_PATTERNS,
        &INSTALL_ERROR_PATTERNS,
        &GIT_SUCCESS_PATTERNS,
        &GIT_FAILURE_PATTERNS,
        &INLINE,
    ]
    .into_iter()
    .flat_map(|list| list.iter())
    .collect()
}

fn inline(source: &str) -> &'static Py {
    INLINE
        .iter()
        .find(|p| p.source == source)
        .expect("a listed inline pattern")
}

const GIT_MUTATING_OPS: [&str; 8] = [
    "commit",
    "push",
    "merge",
    "rebase",
    "cherry-pick",
    "revert",
    "reset",
    "stash",
];

const EXPLORATION_COMMANDS: &[&str] = &[
    "ls",
    "ll",
    "cat",
    "head",
    "tail",
    "less",
    "more",
    "wc",
    "file",
    "find",
    "grep",
    "rg",
    "ag",
    "ack",
    "sed",
    "awk",
    "echo",
    "printf",
    "true",
    "false",
    "pwd",
    "cd",
    "pushd",
    "popd",
    "which",
    "where",
    "whereis",
    "type",
    "command",
    "env",
    "printenv",
    "set",
    "export",
    "unset",
    "date",
    "whoami",
    "hostname",
    "uname",
    "ps",
    "top",
    "htop",
    "df",
    "du",
    "free",
    "tree",
    "stat",
    "readlink",
    "realpath",
    "basename",
    "dirname",
    "diff",
    "cmp",
    "md5sum",
    "sha256sum",
    "shasum",
    "sort",
    "uniq",
    "cut",
    "tr",
    "tee",
    "xargs",
    "touch",
    "mkdir",
    "cp",
    "mv",
    "ln",
    "sleep",
    "wait",
    "man",
    "help",
    "info",
];

/// The first mutating git verb in a command that may chain several.
fn mutating_git_op(cmd: &str) -> Option<String> {
    inline(r"\bgit\s+(\S+)")
        .finditer(cmd)
        .into_iter()
        .filter_map(|m| m.groups[0])
        .find(|op| GIT_MUTATING_OPS.contains(op))
        .map(str::to_string)
}

fn strip_prefixes(cmd: &str) -> String {
    let mut cmd = py::strip(cmd).to_string();
    let env = inline(r"^[A-Z_][A-Z_0-9]*=\S+\s+");
    while let Some(found) = env.match_start(&cmd) {
        cmd = cmd[found.text.len()..].to_string();
    }
    for source in [r"^cd\s+\S+\s*&&\s*", r"^timeout\s+\d+\s+"] {
        if let Some(found) = inline(source).match_start(&cmd) {
            cmd = cmd[found.text.len()..].to_string();
        }
    }
    py::strip(&cmd).to_string()
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    Test,
    Build,
    Lint,
    Install,
    Git,
    Command,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Test => "test",
            Kind::Build => "build",
            Kind::Lint => "lint",
            Kind::Install => "install",
            Kind::Git => "git",
            Kind::Command => "command",
        }
    }
}

/// What a Bash command is, by its first command before any pipe; None for exploration and
/// read-only git.
pub fn classify_command(raw: &str) -> Option<Kind> {
    let first = raw.split('|').next().unwrap_or_default();
    let cmd = strip_prefixes(py::strip(first));
    for (patterns, kind) in [
        (&TEST_PATTERNS, Kind::Test),
        (&LINT_PATTERNS, Kind::Lint),
        (&BUILD_PATTERNS, Kind::Build),
        (&INSTALL_PATTERNS, Kind::Install),
    ] {
        if patterns.iter().any(|p| p.is_match(&cmd)) {
            return Some(kind);
        }
    }
    if mutating_git_op(&cmd).is_some() {
        return Some(Kind::Git);
    }
    if inline(r"\bgit\b").match_start(&cmd).is_some() || cmd.is_empty() {
        return None;
    }
    let leading = inline(r"(\S+)").match_start(&cmd)?;
    if EXPLORATION_COMMANDS.contains(&leading.text) {
        return None;
    }
    Some(Kind::Command)
}

enum Matcher {
    Text(&'static str),
    Gcc,
}

fn first_match(command: &str, matchers: &[(Matcher, &'static str)]) -> &'static str {
    let lower = command.to_lowercase();
    for (matcher, label) in matchers {
        let hit = match matcher {
            Matcher::Text(text) => lower.contains(text),
            Matcher::Gcc => inline(r"\bg(?:cc|\+\+)\b").is_match(command),
        };
        if hit {
            return label;
        }
    }
    "unknown"
}

use Matcher::{Gcc, Text};

fn test_framework(cmd: &str) -> &'static str {
    first_match(
        cmd,
        &[
            (Text("pytest"), "pytest"),
            (Text("jest"), "jest"),
            (Text("vitest"), "jest"),
            (Text("cargo test"), "cargo"),
            (Text("go test"), "go"),
            (Text("rspec"), "rspec"),
            (Text("unittest"), "unittest"),
            (Text("npm test"), "jest"),
        ],
    )
}

fn build_tool(cmd: &str) -> &'static str {
    first_match(
        cmd,
        &[
            (Text("tsc"), "tsc"),
            (Text("cargo build"), "cargo"),
            (Text("go build"), "go"),
            (Text("npm run build"), "npm"),
            (Gcc, "gcc"),
            (Text("make"), "make"),
        ],
    )
}

fn install_tool(cmd: &str) -> &'static str {
    first_match(
        cmd,
        &[
            (Text("uv "), "uv"),
            (Text("pip install"), "pip"),
            (Text("poetry"), "poetry"),
            (Text("pnpm"), "pnpm"),
            (Text("npm"), "npm"),
            (Text("yarn"), "yarn"),
            (Text("cargo add"), "cargo"),
            (Text("go get"), "go"),
            (Text("go mod"), "go"),
            (Text("bundle"), "bundler"),
        ],
    )
}

fn lint_tool(cmd: &str) -> &'static str {
    first_match(
        cmd,
        &[
            (Text("ruff"), "ruff"),
            (Text("eslint"), "eslint"),
            (Text("black"), "black"),
            (Text("prettier"), "prettier"),
            (Text("flake8"), "flake8"),
            (Text("pylint"), "pylint"),
            (Text("clippy"), "clippy"),
            (Text("golangci-lint"), "golangci-lint"),
            (Text("pyright"), "pyright"),
            (Text("mypy"), "mypy"),
        ],
    )
}

/// The first group of a pattern's first match, as an int.
fn count(source: &str, output: &str, group: usize) -> Result<Option<i64>, String> {
    match inline(source).search(output) {
        Some(found) => Ok(Some(py::int(found.groups[group].unwrap_or_default())?)),
        None => Ok(None),
    }
}

pub fn parse_test_output(output: &str, framework: &'static str) -> Result<TestRun, String> {
    let mut r = TestRun {
        framework,
        exit_code: None,
        passed: None,
        failed: None,
        errors: None,
        skipped: None,
        total: None,
        duration_s: None,
    };
    match framework {
        "pytest" => {
            let passed = count(r"(\d+)\s+passed", output, 0)?;
            let failed = count(r"(\d+)\s+failed", output, 0)?;
            let errors = count(r"(\d+)\s+error", output, 0)?;
            let skipped = count(r"(\d+)\s+skipped", output, 0)?;
            if passed.is_none() && failed.is_none() && errors.is_none() && skipped.is_none() {
                return Ok(r);
            }
            r.passed = Some(passed.unwrap_or(0));
            r.failed = Some(failed.unwrap_or(0));
            r.errors = Some(errors.unwrap_or(0));
            r.skipped = Some(skipped.unwrap_or(0));
            r.duration_s = match inline(r"in\s+([\d.]+)s").search(output) {
                Some(found) => Some(py::float(found.groups[0].unwrap_or_default())?),
                None => None,
            };
            r.total = Some(
                r.passed.unwrap() + r.failed.unwrap() + r.errors.unwrap() + r.skipped.unwrap(),
            );
        }
        "jest" | "vitest" => {
            r.passed = Some(count(r"(\d+)\s+passed", output, 0)?.unwrap_or(0));
            r.failed = Some(count(r"(\d+)\s+failed", output, 0)?.unwrap_or(0));
            r.total = count(r"(\d+)\s+total", output, 0)?;
        }
        "cargo" => {
            let pattern =
                inline(r"test result:\s*(ok|FAILED)\.\s*(\d+)\s+passed;\s*(\d+)\s+failed");
            if let Some(found) = pattern.search(output) {
                let passed = py::int(found.groups[1].unwrap())?;
                let failed = py::int(found.groups[2].unwrap())?;
                (r.passed, r.failed, r.total) = (Some(passed), Some(failed), Some(passed + failed));
            }
        }
        "go" => {
            let ok = inline(r"^ok\s+").finditer(output).len() as i64;
            let fail = inline(r"^FAIL\s+").finditer(output).len() as i64;
            (r.passed, r.failed, r.total) = (Some(ok), Some(fail), Some(ok + fail));
        }
        _ => {}
    }
    Ok(r)
}

pub fn parse_build_output(
    output: &str,
    tool: &'static str,
    exit_code: Option<i64>,
) -> Result<Outcome, String> {
    let error_count = count(r"Found\s+(\d+)\s+error", output, 0)?;
    let warning_count = count(r"(\d+)\s+warning", output, 0)?;
    let success = match exit_code {
        Some(code) => code == 0,
        None => error_count.is_none_or(|n| n == 0),
    };
    Ok(Outcome::Build {
        tool,
        exit_code,
        success,
        error_count,
        warning_count,
    })
}

pub fn parse_lint_output(
    output: &str,
    tool: &'static str,
    exit_code: Option<i64>,
) -> Result<Outcome, String> {
    let issue_count = count(r"Found\s+(\d+)\s+error", output, 0)?;
    let clean = match exit_code {
        Some(code) => code == 0,
        None => issue_count.is_none_or(|n| n == 0),
    };
    Ok(Outcome::Lint {
        tool,
        exit_code,
        clean,
        issue_count,
    })
}

pub fn parse_install_output(output: &str, tool: &'static str, exit_code: Option<i64>) -> Outcome {
    let success = match exit_code {
        Some(code) => code == 0,
        None if INSTALL_FAILURE_PATTERNS.iter().any(|p| p.is_match(output)) => false,
        None => INSTALL_SUCCESS_PATTERNS.iter().any(|p| p.is_match(output)),
    };
    let error_message = INSTALL_ERROR_PATTERNS
        .iter()
        .find_map(|p| p.search(output))
        .map(|found| found.text.chars().take(200).collect());
    Outcome::Install {
        tool,
        exit_code,
        success,
        error_message,
    }
}

pub fn parse_git_output(
    output: &str,
    operation: String,
    exit_code: Option<i64>,
) -> Result<Outcome, String> {
    let success = match exit_code {
        Some(code) => code == 0,
        None if GIT_FAILURE_PATTERNS.iter().any(|p| p.is_match(output)) => false,
        None => GIT_SUCCESS_PATTERNS.iter().any(|p| p.is_match(output)),
    };
    Ok(Outcome::Git {
        operation,
        exit_code,
        success,
        files_changed: count(r"(\d+)\s+files?\s+changed", output, 0)?,
        insertions: count(r"(\d+)\s+insertions?\(\+\)", output, 0)?,
        deletions: count(r"(\d+)\s+deletions?\(-\)", output, 0)?,
    })
}

/// A Bash call's `command` argument: Python's `json.loads(arguments).get("command")` when the
/// arguments are a JSON object, else None.
pub fn command_argument(span: &ToolSpan) -> Option<Value> {
    match py::loads(&span.arguments)? {
        Value::Object(args) => args.get("command").cloned(),
        _ => None,
    }
}

/// `classify_command` on a decoded `command` value: Python calls `.split` on it, which fails
/// on anything but a string.
pub fn classify_value(command: &Value) -> Result<Option<Kind>, String> {
    match command {
        Value::String(text) => Ok(classify_command(text)),
        other => Err(format!(
            "'{}' object has no attribute 'split'",
            py::type_name(other)
        )),
    }
}

/// Python's `int(value)` on a decoded `exit_code` field: Ok(None) where Python's `int` raises
/// TypeError or ValueError, Err where it raises anything else.
fn int_of(value: &Value) -> Result<Option<i64>, String> {
    Ok(match value {
        Value::Bool(b) => Some(i64::from(*b)),
        Value::Number(n) => match n.as_i64() {
            Some(i) => Some(i),
            None => {
                let f = n.as_f64().unwrap_or(f64::NAN);
                if f.is_infinite() {
                    return Err("cannot convert float infinity to integer".into());
                }
                if f.abs() >= 9.2e18 {
                    return Err("integer past the 64-bit range".into());
                }
                Some(f.trunc() as i64)
            }
        },
        Value::String(text) => py::int(text).ok(),
        _ => None,
    })
}

fn exit_code(span: &ToolSpan) -> Result<Option<i64>, String> {
    if span.exit_code.is_some() {
        return Ok(span.exit_code);
    }
    // An explicit exit_code field is authoritative, an explicit null meaning unknown; only a
    // missing field falls back to the span's status.
    if let Some(Value::Object(result)) = py::loads(&span.result)
        && let Some(code) = result.get("exit_code")
    {
        return match code {
            Value::Null => Ok(None),
            other => int_of(other),
        };
    }
    Ok(match span.status_code.as_str() {
        "OK" => Some(0),
        "ERROR" => Some(1),
        _ => None,
    })
}

/// The readable output of a tool result: plain text, or a JSON result's stdout and stderr, or
/// its `output`.
fn output_text(span: &ToolSpan) -> String {
    let raw = &span.result;
    let Some(Value::Object(parsed)) = py::loads(raw) else {
        return raw.clone();
    };
    if parsed.contains_key("stdout") || parsed.contains_key("stderr") {
        return ["stdout", "stderr"]
            .iter()
            .map(|k| match parsed.get(*k) {
                Some(v) if py::truthy(v) => py::str_of(v),
                _ => String::new(),
            })
            .filter(|p| !p.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
    }
    if let Some(output) = parsed.get("output") {
        return if py::truthy(output) {
            py::str_of(output)
        } else {
            String::new()
        };
    }
    raw.clone()
}

pub fn extract_outcomes<'a>(
    calls: impl IntoIterator<Item = &'a ToolSpan>,
) -> Result<Vec<Outcome>, String> {
    let mut outcomes = Vec::new();
    for call in calls {
        if call.tool_name != "Bash" {
            continue;
        }
        let Some(command) = command_argument(call).filter(py::truthy) else {
            continue;
        };
        let Some(kind) = classify_value(&command)? else {
            continue;
        };
        let cmd = command.as_str().unwrap();
        let code = exit_code(call)?;
        let output = output_text(call);
        outcomes.push(match kind {
            Kind::Test => {
                let mut run = parse_test_output(&output, test_framework(cmd))?;
                run.exit_code = code;
                Outcome::Test(run)
            }
            Kind::Build => parse_build_output(&output, build_tool(cmd), code)?,
            Kind::Lint => parse_lint_output(&output, lint_tool(cmd), code)?,
            Kind::Install => parse_install_output(&output, install_tool(cmd), code),
            Kind::Git => parse_git_output(
                &output,
                mutating_git_op(cmd).unwrap_or_else(|| "unknown".into()),
                code,
            )?,
            Kind::Command => Outcome::Command {
                command: cmd.to_string(),
                exit_code: code,
                success: code.map(|c| c == 0),
            },
        });
    }
    Ok(outcomes)
}

pub const OUTCOME_SCORER_VERSION: &str = "v2";
pub const MAX_STORED_OUTCOMES: usize = 20;

/// At most MAX_STORED_OUTCOMES of the outcomes, in run order, keeping failed ones first.
pub fn stored_outcomes(outcomes: &[&Outcome], failed: impl Fn(&Outcome) -> bool) -> Vec<Value> {
    let mut kept: Vec<usize> = (0..outcomes.len()).collect();
    kept.sort_by_key(|i| !failed(outcomes[*i]));
    let mut chosen: Vec<usize> = kept.into_iter().take(MAX_STORED_OUTCOMES).collect();
    chosen.sort();
    chosen.into_iter().map(|i| outcomes[i].to_dict()).collect()
}

fn details(outcomes: &[&Outcome], failed: impl Fn(&Outcome) -> bool) -> Map<String, Value> {
    let mut map = Map::new();
    map.insert("outcomes".into(), json!(stored_outcomes(outcomes, failed)));
    map.insert("outcome_count".into(), json!(outcomes.len()));
    map
}

fn turn_score(
    scorer: &str,
    passed: bool,
    tags: (&str, Option<&str>),
    metadata: Map<String, Value>,
    reason: String,
    confidence: f64,
) -> Score {
    let tag = if passed { tags.1.unwrap() } else { tags.0 };
    Score {
        scorer: scorer.into(),
        value: ScoreValue::Number(if passed { 1.0 } else { 0.0 }),
        tags: vec![tag.into()],
        metadata,
        granularity: "turn",
        confidence: Some(confidence),
        reason,
        version: OUTCOME_SCORER_VERSION,
    }
}

fn labels(items: impl IntoIterator<Item = String>) -> String {
    items
        .into_iter()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>()
        .join(", ")
}

/// The calls a turn ran itself and through its subagents.
pub fn turn_calls(turn: &TurnSpan) -> Vec<&ToolSpan> {
    turn.tool_calls
        .iter()
        .chain(
            turn.subagents
                .iter()
                .flat_map(|s| s.tool_calls.iter().flatten()),
        )
        .collect()
}

pub fn score_turn_outcomes(turn: &TurnSpan) -> Result<Vec<Score>, String> {
    use monopole_ces::catalog::outcome_tags;
    let outcomes = extract_outcomes(turn_calls(turn))?;
    let mut scores = Vec::new();
    if outcomes.is_empty() {
        return Ok(scores);
    }
    let tests: Vec<&Outcome> = outcomes
        .iter()
        .filter(|o| matches!(o, Outcome::Test(_)))
        .collect();
    let run = |o: &Outcome| match o {
        Outcome::Test(run) => run.clone(),
        _ => unreachable!(),
    };
    if !tests.is_empty() {
        let runs: Vec<TestRun> = tests.iter().map(|o| run(o)).collect();
        let all_passed = runs.iter().all(TestRun::success);
        let passed: i64 = runs.iter().map(|t| t.passed.unwrap_or(0)).sum();
        let failed: i64 = runs.iter().map(|t| t.failed.unwrap_or(0)).sum();
        let frameworks = labels(runs.iter().map(|t| t.framework.to_string()));
        let reason = if all_passed {
            format!("{frameworks}: {passed} passed, {failed} failed")
        } else {
            format!("{frameworks}: {failed} failed out of {}", passed + failed)
        };
        let mut meta = details(&tests, |o| !run(o).success());
        meta.insert("test_count".into(), json!(passed + failed));
        meta.insert("fail_count".into(), json!(failed));
        scores.push(turn_score(
            "outcome.test",
            all_passed,
            outcome_tags("outcome.test").unwrap(),
            meta,
            reason,
            1.0,
        ));
    }
    let builds: Vec<&Outcome> = outcomes
        .iter()
        .filter(|o| matches!(o, Outcome::Build { .. }))
        .collect();
    let build_ok = |o: &Outcome| matches!(o, Outcome::Build { success: true, .. });
    if !builds.is_empty() {
        let all_ok = builds.iter().all(|o| build_ok(o));
        let tools = labels(builds.iter().map(|o| match o {
            Outcome::Build { tool, .. } => tool.to_string(),
            _ => unreachable!(),
        }));
        let state = if all_ok {
            "all passed"
        } else {
            "build failure"
        };
        scores.push(turn_score(
            "outcome.build",
            all_ok,
            outcome_tags("outcome.build").unwrap(),
            details(&builds, |o| !build_ok(o)),
            format!("{tools}: {state}"),
            1.0,
        ));
    }
    let lints: Vec<&Outcome> = outcomes
        .iter()
        .filter(|o| matches!(o, Outcome::Lint { .. }))
        .collect();
    let lint_clean = |o: &Outcome| matches!(o, Outcome::Lint { clean: true, .. });
    if !lints.is_empty() {
        let all_clean = lints.iter().all(|o| lint_clean(o));
        let mut issues = 0;
        let tools = labels(lints.iter().map(|o| match o {
            Outcome::Lint {
                tool, issue_count, ..
            } => {
                issues += issue_count.unwrap_or(0);
                tool.to_string()
            }
            _ => unreachable!(),
        }));
        let state = if all_clean {
            "clean".to_string()
        } else {
            format!("{issues} issues")
        };
        scores.push(turn_score(
            "outcome.lint",
            all_clean,
            outcome_tags("outcome.lint").unwrap(),
            details(&lints, |o| !lint_clean(o)),
            format!("{tools}: {state}"),
            1.0,
        ));
    }
    let installs: Vec<&Outcome> = outcomes
        .iter()
        .filter(|o| matches!(o, Outcome::Install { .. }))
        .collect();
    let install_ok = |o: &Outcome| matches!(o, Outcome::Install { success: true, .. });
    if !installs.is_empty() {
        let all_ok = installs.iter().all(|o| install_ok(o));
        let tools = labels(installs.iter().map(|o| match o {
            Outcome::Install { tool, .. } => tool.to_string(),
            _ => unreachable!(),
        }));
        let state = if all_ok {
            "all succeeded"
        } else {
            "install failure"
        };
        scores.push(turn_score(
            "outcome.install",
            all_ok,
            outcome_tags("outcome.install").unwrap(),
            details(&installs, |o| !install_ok(o)),
            format!("{tools}: {state}"),
            1.0,
        ));
    }
    let gits: Vec<&Outcome> = outcomes
        .iter()
        .filter(|o| matches!(o, Outcome::Git { .. }))
        .collect();
    let git_ok = |o: &Outcome| matches!(o, Outcome::Git { success: true, .. });
    if !gits.is_empty() {
        let all_ok = gits.iter().all(|o| git_ok(o));
        let ops = labels(gits.iter().map(|o| match o {
            Outcome::Git { operation, .. } => operation.clone(),
            _ => unreachable!(),
        }));
        let state = if all_ok { "all succeeded" } else { "failure" };
        scores.push(turn_score(
            "outcome.git",
            all_ok,
            outcome_tags("outcome.git").unwrap(),
            details(&gits, |o| !git_ok(o)),
            format!("git {ops}: {state}"),
            1.0,
        ));
    }
    let commands: Vec<&Outcome> = outcomes
        .iter()
        .filter(|o| matches!(o, Outcome::Command { .. }))
        .collect();
    let failed: Vec<&Outcome> = commands
        .iter()
        .copied()
        .filter(|o| {
            matches!(
                o,
                Outcome::Command {
                    success: Some(false),
                    ..
                }
            )
        })
        .collect();
    if !failed.is_empty() {
        let names: Vec<String> = failed
            .iter()
            .map(|o| match o {
                Outcome::Command { command, .. } => {
                    py::split(command).first().map_or("?", |w| w).to_string()
                }
                _ => unreachable!(),
            })
            .collect();
        let shown = names.iter().take(5).cloned().collect::<Vec<_>>().join(", ");
        let mut meta = details(&failed, |_| true);
        meta.insert("total_commands".into(), json!(commands.len()));
        meta.insert("failed_commands".into(), json!(failed.len()));
        scores.push(turn_score(
            "outcome.command",
            false,
            outcome_tags("outcome.command").unwrap(),
            meta,
            format!("{} command failure(s): {shown}", failed.len()),
            0.5,
        ));
    }
    Ok(scores)
}
