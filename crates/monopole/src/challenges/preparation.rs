//! Deterministic preparation of public task materials before paired execution
//! (`runs/challenges/preparation.py`): resolving a public repository's HEAD to a commit,
//! fetching that commit anonymously without Git metadata, and overlaying it on the workspace.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::LazyLock;
use std::time::Duration;

use regex::Regex;

use super::contracts::{AuthoredTask, SetupMode, TaskMaterial, validate_public_git_url};
use super::process::{excerpt, run};
use super::workspace::{WorkspaceFile, WorkspaceSnapshot, capture_workspace};

pub type Result<T> = std::result::Result<T, String>;

/// Fetches one pinned public repository as a workspace snapshot.
pub type Fetcher<'a> = &'a (dyn Fn(&TaskMaterial) -> Result<WorkspaceSnapshot> + Sync);

static SHA: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[0-9a-fA-F]{40}$").unwrap());

/// Git with no user or system config, no credential prompts, and only the default `PATH`.
fn git_env() -> Vec<(&'static str, String)> {
    vec![
        ("PATH", "/bin:/usr/bin".into()),
        ("GIT_CONFIG_GLOBAL", "/dev/null".into()),
        ("GIT_CONFIG_NOSYSTEM", "1".into()),
        ("GIT_TERMINAL_PROMPT", "0".into()),
    ]
}

/// `resolve_repository_head`: the commit a public repository advertises as HEAD.
pub fn resolve_repository_head(url: &str) -> Result<String> {
    validate_public_git_url(url)?;
    let argv = [
        "git",
        "-c",
        "credential.helper=",
        "-c",
        "core.askPass=",
        "ls-remote",
        "--exit-code",
        url,
        "HEAD",
    ];
    let output = run(&argv, None, Some(&git_env()), Duration::from_secs(60))?;
    if output.code != Some(0) {
        return Err(format!(
            "public Git HEAD resolution failed: {}",
            excerpt(&output.stderr)
        ));
    }
    let fields: Vec<&str> = output.stdout.split_whitespace().collect();
    if fields.len() != 2 || fields[1] != "HEAD" || !SHA.is_match(fields[0]) {
        return Err("public Git HEAD resolution returned an invalid revision".into());
    }
    Ok(fields[0].to_lowercase())
}

/// The material's pinned commit, fetched at depth 1 into a temporary folder and captured;
/// symlinks arrive as text files holding their targets, since workspaces refuse symlinks.
pub fn fetch_repository(material: &TaskMaterial) -> Result<WorkspaceSnapshot> {
    let folder = tempfile::tempdir().map_err(|e| e.to_string())?;
    let steps: [(&str, Vec<&str>); 4] = [
        ("init", vec!["git", "init", "--quiet"]),
        (
            "remote",
            vec!["git", "remote", "add", "origin", &material.url],
        ),
        (
            "fetch",
            vec![
                "git",
                "-c",
                "credential.helper=",
                "-c",
                "core.askPass=",
                "fetch",
                "--quiet",
                "--depth",
                "1",
                "origin",
                &material.revision,
            ],
        ),
        (
            "checkout",
            vec![
                "git",
                "-c",
                "core.symlinks=false",
                "checkout",
                "--quiet",
                "--detach",
                "FETCH_HEAD",
            ],
        ),
    ];
    for (stage, argv) in steps {
        let output = run(
            &argv,
            Some(folder.path()),
            Some(&git_env()),
            Duration::from_secs(300),
        )?;
        if output.code != Some(0) {
            return Err(format!(
                "public Git material preparation failed at {stage}: {}",
                excerpt(&output.stderr)
            ));
        }
    }
    capture_workspace(folder.path())
}

/// `prepare_task_context`: the seed with each material's files under its destination.
pub fn prepare_task_context(
    seed: &WorkspaceSnapshot,
    materials: &[TaskMaterial],
    fetch: Fetcher,
) -> Result<WorkspaceSnapshot> {
    let mut files: BTreeMap<String, WorkspaceFile> = seed
        .files
        .iter()
        .map(|f| (f.path.clone(), f.clone()))
        .collect();
    for material in materials {
        for item in fetch(material)?.files {
            let path = Path::new(&material.destination)
                .join(&item.path)
                .to_string_lossy()
                .into_owned();
            if files.contains_key(&path) {
                return Err(format!("prepared workspace material collision at {path}"));
            }
            files.insert(
                path.clone(),
                WorkspaceFile::new(&path, item.content, item.mode)?,
            );
        }
    }
    WorkspaceSnapshot::new(files.into_values().collect())
}

/// `prepare_task_workspace`: the one workspace both arms fork from: the seed when agents
/// bootstrap the material themselves, else the seed with the materials.
pub fn prepare_task_workspace(
    seed: &WorkspaceSnapshot,
    setup_mode: SetupMode,
    materials: &[TaskMaterial],
    fetch: Fetcher,
) -> Result<WorkspaceSnapshot> {
    match setup_mode {
        SetupMode::AgentBootstrap => Ok(seed.clone()),
        SetupMode::PreparedWorkspace => prepare_task_context(seed, materials, fetch),
    }
}

/// `validate_task_workspace`: the files the task requires exist in the workspace, and, when
/// the sandbox image declares its executables, the task requires only those. The error is a
/// preflight failure (`TaskPreflightError`).
pub fn validate_task_workspace(
    workspace: &WorkspaceSnapshot,
    task: &AuthoredTask,
    executables: &[String],
) -> Result<()> {
    let available = workspace.paths();
    let missing: Vec<&str> = task
        .required_files
        .iter()
        .map(String::as_str)
        .filter(|path| !available.contains(path))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "prepared workspace is missing required files: {}",
            missing.join(", ")
        ));
    }
    let undeclared: Vec<&str> = task
        .required_executables
        .iter()
        .filter(|name| !executables.contains(name))
        .map(String::as_str)
        .collect();
    if !executables.is_empty() && !undeclared.is_empty() {
        return Err(format!(
            "sandbox image does not provide required executables: {}",
            undeclared.join(", ")
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::challenges::contracts::tests::task;
    use std::sync::Mutex;

    fn file(path: &str, text: &str) -> WorkspaceFile {
        WorkspaceFile::new(path, text.as_bytes().to_vec(), 0o644).unwrap()
    }

    fn seed() -> WorkspaceSnapshot {
        WorkspaceSnapshot::new(vec![file("README.md", "seed\n")]).unwrap()
    }

    fn material(destination: &str) -> TaskMaterial {
        TaskMaterial::new(
            "https://github.com/example/parser.git",
            &"a".repeat(40),
            destination,
        )
        .unwrap()
    }

    #[test]
    fn agent_bootstrap_keeps_the_seed_and_does_not_fetch() {
        let fetch = |_: &TaskMaterial| -> Result<WorkspaceSnapshot> { panic!("fetched") };
        let found = prepare_task_workspace(
            &seed(),
            SetupMode::AgentBootstrap,
            &[material("task")],
            &fetch,
        )
        .unwrap();
        assert_eq!(found, seed());
    }

    #[test]
    fn prepared_workspace_fetches_each_repo_once_and_overlays_its_destination() {
        let calls = Mutex::new(Vec::new());
        let fetch = |m: &TaskMaterial| {
            calls.lock().unwrap().push(m.destination.clone());
            WorkspaceSnapshot::new(vec![file("src/parser.py", "code\n")])
        };
        let found = prepare_task_workspace(
            &seed(),
            SetupMode::PreparedWorkspace,
            &[material("task"), material("other/lib")],
            &fetch,
        )
        .unwrap();
        assert_eq!(
            found.paths(),
            ["README.md", "other/lib/src/parser.py", "task/src/parser.py"]
        );
        assert_eq!(*calls.lock().unwrap(), ["task", "other/lib"]);
    }

    #[test]
    fn prepared_workspace_rejects_an_overlay_collision() {
        let seed = WorkspaceSnapshot::new(vec![file("task/README.md", "seed\n")]).unwrap();
        let fetch = |_: &TaskMaterial| WorkspaceSnapshot::new(vec![file("README.md", "x")]);
        let error = prepare_task_context(&seed, &[material("task")], &fetch).unwrap_err();
        assert_eq!(
            error,
            "prepared workspace material collision at task/README.md"
        );
    }

    #[test]
    fn task_workspace_preflight_checks_files_and_declared_executables() {
        let task = task();
        let workspace = WorkspaceSnapshot::new(vec![file("task/src/parser.py", "")]).unwrap();
        assert!(validate_task_workspace(&workspace, &task, &[]).is_ok());
        assert!(validate_task_workspace(&workspace, &task, &["python".into()]).is_ok());
        assert_eq!(
            validate_task_workspace(&workspace, &task, &["node".into()]).unwrap_err(),
            "sandbox image does not provide required executables: python"
        );
        assert_eq!(
            validate_task_workspace(&seed(), &task, &[]).unwrap_err(),
            "prepared workspace is missing required files: task/src/parser.py"
        );
    }

    fn git(dir: &Path, args: &[&str]) {
        let status = std::process::Command::new("git")
            .args(args)
            .current_dir(dir)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_AUTHOR_NAME", "t")
            .env("GIT_AUTHOR_EMAIL", "t@t")
            .env("GIT_COMMITTER_NAME", "t")
            .env("GIT_COMMITTER_EMAIL", "t@t")
            .status()
            .unwrap();
        assert!(status.success());
    }

    /// The default fetcher's own steps against a local repository: the pinned commit, no Git
    /// metadata, and a symlink as a plain file. (The real fetcher only takes public URLs.)
    #[test]
    fn git_checkout_steps_pin_the_revision_without_metadata_or_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let origin = dir.path().join("origin");
        std::fs::create_dir(&origin).unwrap();
        git(&origin, &["init", "--quiet"]);
        std::fs::write(origin.join("a.txt"), "pinned\n").unwrap();
        std::os::unix::fs::symlink("a.txt", origin.join("link")).unwrap();
        git(&origin, &["add", "."]);
        git(&origin, &["commit", "--quiet", "-m", "one"]);
        let head = std::process::Command::new("git")
            .args(["rev-parse", "HEAD"])
            .current_dir(&origin)
            .output()
            .unwrap();
        let head = String::from_utf8(head.stdout).unwrap().trim().to_string();
        std::fs::write(origin.join("a.txt"), "later\n").unwrap();
        git(&origin, &["commit", "--quiet", "-am", "two"]);

        let work = dir.path().join("work");
        std::fs::create_dir(&work).unwrap();
        git(&work, &["init", "--quiet"]);
        git(
            &work,
            &["remote", "add", "origin", origin.to_str().unwrap()],
        );
        git(
            &work,
            &[
                "-c",
                "protocol.file.allow=always",
                "fetch",
                "--quiet",
                "origin",
                &head,
            ],
        );
        git(
            &work,
            &[
                "-c",
                "core.symlinks=false",
                "checkout",
                "--quiet",
                "--detach",
                "FETCH_HEAD",
            ],
        );
        let snapshot = capture_workspace(&work).unwrap();
        assert_eq!(snapshot.paths(), ["a.txt", "link"]);
        assert_eq!(snapshot.read_text("a.txt").unwrap(), "pinned\n");
        assert_eq!(snapshot.read_text("link").unwrap(), "a.txt");
    }

    #[test]
    fn head_resolution_refuses_private_urls_before_running_git() {
        let error = resolve_repository_head("https://example.com/x.git").unwrap_err();
        assert!(error.contains("supported public Git host"));
    }
}
