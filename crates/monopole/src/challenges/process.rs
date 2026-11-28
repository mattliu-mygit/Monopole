//! Host commands the challenge runs (`subprocess.run(..., capture_output=True, timeout=...)`):
//! output captured, a deadline after which the command is killed.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// A finished command: its exit code (None when a signal ended it) and output.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    pub code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

/// Runs `argv` in `cwd`, with exactly `env` when given (else the parent's environment), and
/// waits up to `timeout`; a command still running then is killed and reported as timed out.
pub fn run(
    argv: &[&str],
    cwd: Option<&Path>,
    env: Option<&[(&str, String)]>,
    timeout: Duration,
) -> Result<Output, String> {
    let mut command = Command::new(argv[0]);
    command
        .args(&argv[1..])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(cwd) = cwd {
        command.current_dir(cwd);
    }
    if let Some(env) = env {
        command.env_clear();
        for (name, value) in env {
            command.env(name, value);
        }
    }
    let mut child = command.spawn().map_err(|e| e.to_string())?;
    let pipe = |stream: Option<Box<dyn Read + Send>>| {
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            if let Some(mut stream) = stream {
                let _ = stream.read_to_end(&mut bytes);
            }
            String::from_utf8_lossy(&bytes).into_owned()
        })
    };
    let stdout = pipe(
        child
            .stdout
            .take()
            .map(|s| Box::new(s) as Box<dyn Read + Send>),
    );
    let stderr = pipe(
        child
            .stderr
            .take()
            .map(|s| Box::new(s) as Box<dyn Read + Send>),
    );
    let deadline = Instant::now() + timeout;
    let status = loop {
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "Command '{}' timed out after {} seconds",
                argv[0],
                timeout.as_secs()
            ));
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    Ok(Output {
        code: status.code(),
        stdout: stdout.join().unwrap_or_default(),
        stderr: stderr.join().unwrap_or_default(),
    })
}

/// `" ".join(text.split())[:500]`: a one-line excerpt of a command's error output.
pub fn excerpt(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(500)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn captures_output_and_kills_at_the_deadline() {
        let done = run(
            &["sh", "-c", "echo out; echo err >&2; exit 3"],
            None,
            None,
            Duration::from_secs(5),
        )
        .unwrap();
        assert_eq!(
            (done.code, done.stdout.as_str(), done.stderr.as_str()),
            (Some(3), "out\n", "err\n")
        );
        let env = [("ONLY", "1".to_string())];
        let done = run(&["/usr/bin/env"], None, Some(&env), Duration::from_secs(5)).unwrap();
        assert_eq!(done.stdout, "ONLY=1\n");
        let started = Instant::now();
        assert!(
            run(&["sleep", "5"], None, None, Duration::from_millis(200))
                .unwrap_err()
                .contains("timed out")
        );
        assert!(started.elapsed() < Duration::from_secs(2));
    }
}
