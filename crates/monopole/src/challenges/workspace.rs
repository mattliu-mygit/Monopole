//! Deterministic, mount-free workspace capture and A/B arm materialization
//! (`runs/challenges/workspace.py`).
//!
//! A workspace is captured as files (path, bytes, mode) without following symlinks or keeping
//! host paths; its digest is over each file's path, content digest, and mode. The arms are the
//! captured workspace with baseline A's and candidate B's managed files written in, and the
//! only differences between them must be exactly B's declared actions. Managed files under the
//! host home go to the guest home as runtime files instead.

use std::collections::{BTreeMap, BTreeSet};
use std::os::unix::fs::PermissionsExt;
use std::path::{Component, Path, PathBuf};

use serde_json::{Value, json};

use super::contracts::{ArtifactChange, ChangeAction, canonical_digest, content_digest};
use super::environment::{RuntimeFile, sorted_unique};
use super::tar;
use crate::targets::EXCLUDED_MARKDOWN_DIRECTORIES;

pub type Result<T> = std::result::Result<T, String>;

pub const MAX_WORKSPACE_FILES: usize = 10_000;
pub const MAX_WORKSPACE_FILE_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_WORKSPACE_TOTAL_BYTES: usize = 256 * 1024 * 1024;
const MAX_ARTIFACT_DIFF_CHARACTERS: usize = 200_000;
const MAX_ARTIFACT_FILE_DIFF_CHARACTERS: usize = 20_000;

/// Names a workspace capture skips anywhere: generated and cached bulk, and Git metadata.
pub fn excluded(name: &str) -> bool {
    EXCLUDED_MARKDOWN_DIRECTORIES.contains(&name)
}

/// The sorted names the capture skips.
pub fn exclusions() -> Vec<&'static str> {
    let mut names = EXCLUDED_MARKDOWN_DIRECTORIES.to_vec();
    names.sort();
    names
}

fn relative_path(value: &str) -> Result<String> {
    super::contracts::safe_relative_path(value)
        .ok_or_else(|| "workspace file path must be a safe relative path".to_string())
}

/// The first `limit` characters of `text`.
fn prefix(text: &str, limit: usize) -> &str {
    match text.char_indices().nth(limit) {
        Some((at, _)) => &text[..at],
        None => text,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceFile {
    pub path: String,
    pub content: Vec<u8>,
    pub mode: u32,
    pub digest: String,
}

impl WorkspaceFile {
    pub fn new(path: &str, content: Vec<u8>, mode: u32) -> Result<WorkspaceFile> {
        let path = relative_path(path)?;
        if content.len() > MAX_WORKSPACE_FILE_BYTES {
            return Err("workspace file exceeds the maximum captured size".into());
        }
        if mode > 0o777 {
            return Err("workspace file mode must be a Unix permission mode".into());
        }
        let digest = content_digest(&content);
        Ok(WorkspaceFile {
            path,
            content,
            mode,
            digest,
        })
    }

    fn manifest_entry(&self) -> Value {
        json!({"path": self.path, "digest": self.digest, "mode": self.mode})
    }
}

/// One captured workspace: files sorted by path, and their digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceSnapshot {
    pub files: Vec<WorkspaceFile>,
    pub digest: String,
}

impl WorkspaceSnapshot {
    pub fn new(mut files: Vec<WorkspaceFile>) -> Result<WorkspaceSnapshot> {
        files.sort_by(|a, b| a.path.cmp(&b.path));
        if files.windows(2).any(|pair| pair[0].path == pair[1].path) {
            return Err("workspace snapshot contains duplicate paths".into());
        }
        if files.len() > MAX_WORKSPACE_FILES {
            return Err("workspace snapshot exceeds the maximum file count".into());
        }
        if files.iter().map(|f| f.content.len()).sum::<usize>() > MAX_WORKSPACE_TOTAL_BYTES {
            return Err("workspace snapshot exceeds the maximum total size".into());
        }
        let manifest: Vec<Value> = files.iter().map(WorkspaceFile::manifest_entry).collect();
        let digest = canonical_digest(&Value::Array(manifest));
        Ok(WorkspaceSnapshot { files, digest })
    }

    pub fn paths(&self) -> Vec<&str> {
        self.files.iter().map(|f| f.path.as_str()).collect()
    }

    #[cfg(test)]
    pub fn file(&self, path: &str) -> Option<&WorkspaceFile> {
        let path = relative_path(path).ok()?;
        self.files.iter().find(|f| f.path == path)
    }

    #[cfg(test)]
    pub fn read_text(&self, path: &str) -> Option<String> {
        String::from_utf8(self.file(path)?.content.clone()).ok()
    }

    /// The tar archive a sandbox unpacks into `/workspace`, with no host paths, owners, or
    /// times.
    pub fn archive(&self) -> Vec<u8> {
        let entries: Vec<tar::Entry> = self
            .files
            .iter()
            .map(|f| tar::Entry {
                path: &f.path,
                content: &f.content,
                mode: f.mode,
            })
            .collect();
        tar::write(&entries)
    }

    fn by_path(&self) -> BTreeMap<String, WorkspaceFile> {
        self.files
            .iter()
            .map(|f| (f.path.clone(), f.clone()))
            .collect()
    }

    /// A workspace from an archive a sandbox wrote (`_snapshot_from_archive`).
    pub fn from_archive(archive: &[u8]) -> Result<WorkspaceSnapshot> {
        if archive.len() > MAX_WORKSPACE_ARCHIVE_BYTES {
            return Err("final workspace archive exceeds the maximum captured size".into());
        }
        let limits = tar::Limits {
            files: MAX_WORKSPACE_FILES,
            file_bytes: MAX_WORKSPACE_FILE_BYTES as u64,
            total_bytes: MAX_WORKSPACE_TOTAL_BYTES as u64,
        };
        let mut files = Vec::new();
        for file in tar::read(archive, &limits)? {
            let name = file.path.strip_prefix("./").unwrap_or(&file.path);
            if name.is_empty() || name.starts_with('/') {
                return Err("final workspace archive contains an unsafe path".into());
            }
            files.push(WorkspaceFile::new(name, file.content, file.mode)?);
        }
        WorkspaceSnapshot::new(files)
    }
}

pub const MAX_WORKSPACE_ARCHIVE_BYTES: usize = 320 * 1024 * 1024;

/// `capture_workspace`: every regular file under `root`, skipping `exclusions`' names,
/// refusing symlinks and other entries.
pub fn capture_workspace(root: &Path) -> Result<WorkspaceSnapshot> {
    let meta = std::fs::symlink_metadata(root).map_err(|e| format!("{}: {e}", root.display()))?;
    if meta.file_type().is_symlink() {
        return Err("sandbox workspace root cannot be a symlink".into());
    }
    let source = root.canonicalize().map_err(|e| e.to_string())?;
    if !source.is_dir() {
        return Err("sandbox workspace root must be a directory".into());
    }
    let mut captured = Vec::new();
    walk(&source, &source, &mut captured)?;
    WorkspaceSnapshot::new(captured)
}

fn walk(root: &Path, directory: &Path, captured: &mut Vec<WorkspaceFile>) -> Result<()> {
    let mut entries: Vec<(String, PathBuf)> = std::fs::read_dir(directory)
        .map_err(|e| e.to_string())?
        .map(|entry| {
            let entry = entry.map_err(|e| e.to_string())?;
            Ok((
                entry.file_name().to_string_lossy().into_owned(),
                entry.path(),
            ))
        })
        .collect::<Result<_>>()?;
    entries.sort();
    let mut directories = Vec::new();
    for (name, path) in entries {
        if excluded(&name) {
            continue;
        }
        let meta = std::fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
        if meta.file_type().is_symlink() {
            return Err(format!(
                "sandbox workspace contains a symlink: {}",
                path.display()
            ));
        }
        if meta.is_dir() {
            directories.push(path);
            continue;
        }
        if !meta.is_file() {
            return Err(format!(
                "sandbox workspace contains a non-file entry: {}",
                path.display()
            ));
        }
        if meta.len() > MAX_WORKSPACE_FILE_BYTES as u64 {
            return Err(format!(
                "sandbox workspace file exceeds the maximum size: {}",
                path.display()
            ));
        }
        let relative = path
            .strip_prefix(root)
            .map_err(|e| e.to_string())?
            .to_string_lossy()
            .into_owned();
        let content = std::fs::read(&path).map_err(|e| e.to_string())?;
        captured.push(WorkspaceFile::new(
            &relative,
            content,
            meta.permissions().mode() & 0o7777,
        )?);
    }
    for path in directories {
        walk(root, &path, captured)?;
    }
    Ok(())
}

fn artifact_diff(
    path: &str,
    before: Option<&WorkspaceFile>,
    after: Option<&WorkspaceFile>,
) -> String {
    let text = |file: Option<&WorkspaceFile>| match file {
        None => Some(String::new()),
        Some(file) => String::from_utf8(file.content.clone()).ok(),
    };
    let (Some(before), Some(after)) = (text(before), text(after)) else {
        return "Binary artifact changed; semantic text diff is unavailable.".into();
    };
    let value = monopole_eval::difflib::unified_text_diff(
        &before,
        &after,
        &format!("a/{path}"),
        &format!("b/{path}"),
    );
    if value.is_empty() {
        return "Artifact metadata changed without a textual content change.".into();
    }
    if value.chars().count() <= MAX_ARTIFACT_FILE_DIFF_CHARACTERS {
        return value;
    }
    format!(
        "{}\n[diff truncated]\n",
        prefix(&value, MAX_ARTIFACT_FILE_DIFF_CHARACTERS)
    )
}

/// `describe_workspace_changes`: bounded diffs of every file that changed between two
/// workspaces, by path.
pub fn describe_workspace_changes(
    before: &WorkspaceSnapshot,
    after: &WorkspaceSnapshot,
) -> Result<Vec<ArtifactChange>> {
    let (old, new) = (before.by_path(), after.by_path());
    let paths: BTreeSet<&String> = old.keys().chain(new.keys()).collect();
    let mut remaining = MAX_ARTIFACT_DIFF_CHARACTERS;
    let mut changes = Vec::new();
    for path in paths {
        let (previous, current) = (old.get(path), new.get(path));
        if previous == current {
            continue;
        }
        let action = match (previous, current) {
            (None, _) => ChangeAction::Added,
            (_, None) => ChangeAction::Deleted,
            _ => ChangeAction::Modified,
        };
        let mut diff = artifact_diff(path, previous, current);
        let length = diff.chars().count();
        if remaining == 0 {
            diff = "Artifact changed; aggregate diff budget exhausted.".into();
        } else if length > remaining {
            diff = format!("{}\n[aggregate diff truncated]\n", prefix(&diff, remaining));
        }
        remaining -= diff.chars().count().min(remaining);
        changes.push(super::contracts::Contract::seal(ArtifactChange {
            path: path.clone(),
            action,
            before_digest: previous.map(|f| f.digest.clone()),
            after_digest: current.map(|f| f.digest.clone()),
            diff,
        })?);
    }
    Ok(changes)
}

/// The arms' workspaces, the authoring workspace (without managed files), and each arm's
/// managed files under the guest home.
#[derive(Debug, Clone, PartialEq)]
pub struct ArmSnapshots {
    pub baseline: WorkspaceSnapshot,
    pub candidate: WorkspaceSnapshot,
    pub authoring: WorkspaceSnapshot,
    pub baseline_runtime_files: Vec<RuntimeFile>,
    pub candidate_runtime_files: Vec<RuntimeFile>,
}

/// Resolves a managed target's locator to its host file (the registry's `resolve_locator`).
pub type Resolve<'a> = &'a (dyn Fn(&str) -> Result<PathBuf> + Sync);

/// Where a managed file goes: under `/workspace` (a relative path) or the guest home (an
/// absolute guest path), with its host file.
#[derive(Debug, Clone, PartialEq)]
enum Location {
    Workspace(String, PathBuf),
    Runtime(String, PathBuf),
}

impl Location {
    fn path(&self) -> &str {
        match self {
            Location::Workspace(path, _) | Location::Runtime(path, _) => path,
        }
    }
}

/// `Path.resolve(strict=False)`: symlinks resolved as far as the path exists, the rest
/// appended lexically.
fn resolve_lenient(path: &Path) -> PathBuf {
    let mut existing = path.to_path_buf();
    let mut rest = Vec::new();
    while !existing.exists() {
        match (existing.file_name(), existing.parent()) {
            (Some(name), Some(parent)) => {
                rest.push(name.to_os_string());
                existing = parent.to_path_buf();
            }
            _ => break,
        }
    }
    let mut resolved = existing.canonicalize().unwrap_or(existing);
    for name in rest.into_iter().rev() {
        resolved.push(name);
    }
    let mut normal = PathBuf::new();
    for component in resolved.components() {
        match component {
            Component::ParentDir => {
                normal.pop();
            }
            Component::CurDir => {}
            other => normal.push(other),
        }
    }
    normal
}

/// What arms are built from.
pub struct Materialize<'a> {
    pub baseline: &'a Value,
    pub candidate: &'a Value,
    pub workspace_root: &'a Path,
    pub resolve: Resolve<'a>,
    pub host_home: &'a Path,
    pub guest_home: &'a str,
    pub verify_baseline: bool,
}

impl Materialize<'_> {
    fn locate(&self, locator: &str, root: &Path, home: &Path) -> Result<Location> {
        let source = crate::state::expand_user(&(self.resolve)(locator)?.to_string_lossy());
        if source.is_symlink() {
            return Err(format!("managed target cannot be a symlink: {locator}"));
        }
        let resolved = resolve_lenient(&source);
        if let Ok(relative) = resolved.strip_prefix(root) {
            return Ok(Location::Workspace(
                relative_path(&relative.to_string_lossy())?,
                resolved,
            ));
        }
        let relative = resolved.strip_prefix(home).map_err(|_| {
            format!("managed target is outside the sandbox workspace and host home: {locator}")
        })?;
        let guest = Path::new(self.guest_home)
            .join(relative)
            .to_string_lossy()
            .into_owned();
        RuntimeFile::new(&guest, Vec::new(), 0o600)?;
        Ok(Location::Runtime(guest, resolved))
    }
}

fn targets(bundle: &Value) -> &[Value] {
    bundle["targets"].as_array().map_or(&[], Vec::as_slice)
}

fn exists(target: &Value) -> bool {
    target["exists"] == true
}

fn content(target: &Value) -> Vec<u8> {
    target["content"].as_str().unwrap_or("").as_bytes().to_vec()
}

fn locator(target: &Value) -> &str {
    target["locator"].as_str().unwrap_or("")
}

fn runtime_files(
    bundle: &Value,
    locations: &BTreeMap<String, Location>,
) -> Result<Vec<RuntimeFile>> {
    let mut files = Vec::new();
    for target in targets(bundle).iter().filter(|t| exists(t)) {
        if let Some(Location::Runtime(path, source)) = locations.get(locator(target)) {
            let mode = std::fs::metadata(source)
                .ok()
                .filter(|m| m.is_file())
                .map_or(0o644, |m| m.permissions().mode() & 0o7777);
            files.push(RuntimeFile::new(path, content(target), mode)?);
        }
    }
    sorted_unique(files, "arm runtime instruction paths")
}

fn changed<T: PartialEq>(a: &BTreeMap<String, T>, b: &BTreeMap<String, T>) -> Vec<String> {
    let keys: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
    keys.into_iter()
        .filter(|key| a.get(*key) != b.get(*key))
        .cloned()
        .collect()
}

/// `materialize_arms`: private A/B workspaces whose only differences are B's declared
/// actions. With `verify_baseline`, the captured workspace must hold A's managed files as A
/// recorded them; without (a prepared workspace), A's files are written in.
pub fn materialize_arms(
    snapshot: &WorkspaceSnapshot,
    inputs: &Materialize,
) -> Result<ArmSnapshots> {
    let root = inputs
        .workspace_root
        .canonicalize()
        .map_err(|e| format!("{}: {e}", inputs.workspace_root.display()))?;
    let home = inputs
        .host_home
        .canonicalize()
        .map_err(|e| format!("{}: {e}", inputs.host_home.display()))?;
    if !inputs.guest_home.starts_with('/')
        || inputs.guest_home.trim_end_matches('/') == "/workspace"
    {
        return Err("guest home must be an absolute path outside /workspace".into());
    }
    let files = snapshot.by_path();
    let mut locations: BTreeMap<String, Location> = BTreeMap::new();
    let mut guest_paths = BTreeSet::new();
    for target in targets(inputs.baseline) {
        let location = inputs.locate(locator(target), &root, &home)?;
        let guest = match &location {
            Location::Workspace(path, _) => format!("/workspace/{path}"),
            Location::Runtime(path, _) => path.clone(),
        };
        if !guest_paths.insert(guest) {
            return Err("managed target locators resolve to the same workspace path".into());
        }
        if inputs.verify_baseline {
            let matches = match &location {
                Location::Workspace(path, _) => match files.get(path) {
                    Some(captured) => exists(target) && captured.content == content(target),
                    None => !exists(target),
                },
                Location::Runtime(_, source) => {
                    let meta = std::fs::symlink_metadata(source);
                    if let Ok(meta) = &meta
                        && !meta.is_file()
                    {
                        return Err(format!(
                            "managed target is not a regular file: {}",
                            locator(target)
                        ));
                    }
                    match meta {
                        Ok(_) => {
                            exists(target) && std::fs::read(source).ok() == Some(content(target))
                        }
                        Err(_) => !exists(target),
                    }
                }
            };
            if !matches {
                return Err(format!(
                    "workspace does not match baseline A at {}",
                    locator(target)
                ));
            }
        }
        locations.insert(locator(target).into(), location);
    }
    let mut baseline_files = files.clone();
    if !inputs.verify_baseline {
        for target in targets(inputs.baseline) {
            let Some(Location::Workspace(path, _)) = locations.get(locator(target)) else {
                continue;
            };
            if exists(target) {
                let mode = baseline_files.get(path).map_or(0o644, |f| f.mode);
                baseline_files.insert(
                    path.clone(),
                    WorkspaceFile::new(path, content(target), mode)?,
                );
            } else {
                baseline_files.remove(path);
            }
        }
    }
    let baseline_snapshot = WorkspaceSnapshot::new(baseline_files.values().cloned().collect())?;
    let actions = crate::review::compare(inputs.baseline, inputs.candidate)?;
    let mut candidate_files = baseline_files.clone();
    let mut expected = Vec::new();
    for action in &actions {
        if !locations.contains_key(&action.locator) {
            let location = inputs.locate(&action.locator, &root, &home)?;
            locations.insert(action.locator.clone(), location);
        }
        let location = &locations[&action.locator];
        expected.push(location.path().to_string());
        if let Location::Workspace(path, _) = location {
            if exists(&action.after) {
                let mode = candidate_files.get(path).map_or(0o644, |f| f.mode);
                candidate_files.insert(
                    path.clone(),
                    WorkspaceFile::new(path, content(&action.after), mode)?,
                );
            } else {
                candidate_files.remove(path);
            }
        }
    }
    for target in targets(inputs.candidate) {
        if !locations.contains_key(locator(target)) {
            let location = inputs.locate(locator(target), &root, &home)?;
            locations.insert(locator(target).into(), location);
        }
    }
    let candidate_snapshot = WorkspaceSnapshot::new(candidate_files.values().cloned().collect())?;
    let baseline_runtime = runtime_files(inputs.baseline, &locations)?;
    let candidate_runtime = runtime_files(inputs.candidate, &locations)?;
    let by_path = |files: &[RuntimeFile]| -> BTreeMap<String, RuntimeFile> {
        files.iter().map(|f| (f.path.clone(), f.clone())).collect()
    };
    let mut actual = changed(&baseline_files, &candidate_files);
    actual.extend(changed(
        &by_path(&baseline_runtime),
        &by_path(&candidate_runtime),
    ));
    actual.sort();
    expected.sort();
    if actual != expected {
        return Err("A/B workspace delta does not match declared candidate actions".into());
    }
    let managed: BTreeSet<&str> = locations
        .values()
        .filter_map(|l| match l {
            Location::Workspace(path, _) => Some(path.as_str()),
            Location::Runtime(..) => None,
        })
        .collect();
    let authoring = WorkspaceSnapshot::new(
        snapshot
            .files
            .iter()
            .filter(|f| !managed.contains(f.path.as_str()))
            .cloned()
            .collect(),
    )?;
    Ok(ArmSnapshots {
        baseline: baseline_snapshot,
        candidate: candidate_snapshot,
        authoring,
        baseline_runtime_files: baseline_runtime,
        candidate_runtime_files: candidate_runtime,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::targets::{bundle_snapshot, target_snapshot};

    fn scope() -> Value {
        json!({"kind": "registry", "target_id": "targets-v1"})
    }

    pub fn bundles() -> (Value, Value) {
        let baseline = bundle_snapshot(
            vec![
                target_snapshot("markdown:repo/AGENTS.md", Some("baseline agents\n".into())),
                target_snapshot(
                    "markdown:repo/docs/GUIDE.md",
                    Some("unchanged guide\n".into()),
                ),
                target_snapshot("markdown:repo/new/POLICY.md", None),
            ],
            scope(),
        );
        let candidate = bundle_snapshot(
            vec![
                target_snapshot("markdown:repo/AGENTS.md", Some("candidate agents\n".into())),
                target_snapshot(
                    "markdown:repo/docs/GUIDE.md",
                    Some("unchanged guide\n".into()),
                ),
                target_snapshot("markdown:repo/new/POLICY.md", Some("new policy\n".into())),
            ],
            scope(),
        );
        (baseline, candidate)
    }

    pub fn workspace(dir: &Path) -> PathBuf {
        let root = dir.join("repo");
        for sub in ["docs", "src", ".git", "node_modules/pkg"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        for (path, text) in [
            ("AGENTS.md", "baseline agents\n"),
            ("docs/GUIDE.md", "unchanged guide\n"),
            ("src/app.py", "print('same')\n"),
            (".git/config", "secret-ish metadata"),
            ("node_modules/pkg/index.js", "ignored"),
        ] {
            std::fs::write(root.join(path), text).unwrap();
        }
        root
    }

    pub fn resolver(root: &Path) -> impl Fn(&str) -> Result<PathBuf> + Sync + use<> {
        let root = root.to_path_buf();
        move |locator: &str| {
            let relative = locator
                .strip_prefix("markdown:repo/")
                .ok_or_else(|| locator.to_string())?;
            Ok(root.join(relative))
        }
    }

    fn materialize(
        snapshot: &WorkspaceSnapshot,
        root: &Path,
        home: &Path,
        verify: bool,
        bundles: &(Value, Value),
        resolve: Resolve,
    ) -> Result<ArmSnapshots> {
        materialize_arms(
            snapshot,
            &Materialize {
                baseline: &bundles.0,
                candidate: &bundles.1,
                workspace_root: root,
                resolve,
                host_home: home,
                guest_home: "/root",
                verify_baseline: verify,
            },
        )
    }

    fn file(path: &str, text: &str) -> WorkspaceFile {
        WorkspaceFile::new(path, text.as_bytes().to_vec(), 0o644).unwrap()
    }

    #[test]
    fn capture_is_deterministic_and_excludes_runtime_bulk() {
        let dir = tempfile::tempdir().unwrap();
        let root = workspace(dir.path());
        let (first, second) = (
            capture_workspace(&root).unwrap(),
            capture_workspace(&root).unwrap(),
        );
        assert_eq!(first, second);
        assert_eq!(first.paths(), ["AGENTS.md", "docs/GUIDE.md", "src/app.py"]);
        assert!(first.digest.starts_with("sha256:"));
        assert_eq!(first.archive(), second.archive());
    }

    #[test]
    fn capture_rejects_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let root = workspace(dir.path());
        std::os::unix::fs::symlink(root.join("AGENTS.md"), root.join("linked.md")).unwrap();
        assert!(capture_workspace(&root).unwrap_err().contains("symlink"));
    }

    #[test]
    fn materialized_arms_differ_only_by_declared_candidate_actions() {
        let dir = tempfile::tempdir().unwrap();
        let root = workspace(dir.path());
        let resolve = resolver(&root);
        let arms = materialize(
            &capture_workspace(&root).unwrap(),
            &root,
            dir.path(),
            true,
            &bundles(),
            &resolve,
        )
        .unwrap();
        assert_eq!(arms.authoring.paths(), ["src/app.py"]);
        let text = |snapshot: &WorkspaceSnapshot, path| snapshot.read_text(path).unwrap();
        assert_eq!(text(&arms.baseline, "AGENTS.md"), "baseline agents\n");
        assert_eq!(text(&arms.candidate, "AGENTS.md"), "candidate agents\n");
        assert_eq!(text(&arms.candidate, "new/POLICY.md"), "new policy\n");
        assert!(arms.baseline.file("new/POLICY.md").is_none());
        assert_eq!(text(&arms.baseline, "docs/GUIDE.md"), "unchanged guide\n");
        assert_eq!(text(&arms.candidate, "docs/GUIDE.md"), "unchanged guide\n");
        assert_eq!(
            text(&arms.baseline, "src/app.py"),
            text(&arms.candidate, "src/app.py")
        );
    }

    #[test]
    fn workspace_changes_include_bounded_semantic_diffs() {
        let before = WorkspaceSnapshot::new(vec![
            file("modified.txt", "before\n"),
            file("deleted.txt", "gone\n"),
        ])
        .unwrap();
        let after = WorkspaceSnapshot::new(vec![
            file("modified.txt", "after\n"),
            file("added.txt", "new\n"),
        ])
        .unwrap();
        let changes = describe_workspace_changes(&before, &after).unwrap();
        let paths: Vec<&str> = changes.iter().map(|c| c.path.as_str()).collect();
        assert_eq!(paths, ["added.txt", "deleted.txt", "modified.txt"]);
        let actions: Vec<ChangeAction> = changes.iter().map(|c| c.action).collect();
        assert_eq!(
            actions,
            [
                ChangeAction::Added,
                ChangeAction::Deleted,
                ChangeAction::Modified
            ]
        );
        assert_eq!(
            changes[0].diff,
            "--- a/added.txt\n+++ b/added.txt\n@@ -0,0 +1 @@\n+new\n"
        );
        assert!(changes[1].diff.contains("-gone"));
        assert!(changes[2].diff.contains("-before") && changes[2].diff.contains("+after"));
    }

    #[test]
    fn workspace_changes_describe_binary_and_mode_changes_and_truncate() {
        let before = WorkspaceSnapshot::new(vec![
            WorkspaceFile::new("bin", vec![0xff, 0xfe], 0o644).unwrap(),
            WorkspaceFile::new("mode.sh", b"x\n".to_vec(), 0o644).unwrap(),
            file("big.txt", ""),
        ])
        .unwrap();
        let after = WorkspaceSnapshot::new(vec![
            WorkspaceFile::new("bin", vec![0xff], 0o644).unwrap(),
            WorkspaceFile::new("mode.sh", b"x\n".to_vec(), 0o755).unwrap(),
            file("big.txt", &"line\n".repeat(10_000)),
        ])
        .unwrap();
        let changes = describe_workspace_changes(&before, &after).unwrap();
        assert!(changes[0].diff.ends_with("\n[diff truncated]\n"));
        assert_eq!(changes[0].diff.chars().count(), 20_000 + 18);
        assert!(changes[1].diff.starts_with("Binary artifact changed"));
        assert!(changes[2].diff.starts_with("Artifact metadata changed"));
    }

    #[test]
    fn materialization_rejects_workspace_that_no_longer_matches_a() {
        let dir = tempfile::tempdir().unwrap();
        let root = workspace(dir.path());
        std::fs::write(root.join("AGENTS.md"), "drifted\n").unwrap();
        let resolve = resolver(&root);
        let error = materialize(
            &capture_workspace(&root).unwrap(),
            &root,
            dir.path(),
            true,
            &bundles(),
            &resolve,
        )
        .unwrap_err();
        assert!(error.contains("does not match baseline A"), "{error}");
    }

    #[test]
    fn materialization_injects_a_and_b_after_common_preparation() {
        let dir = tempfile::tempdir().unwrap();
        let root = workspace(dir.path());
        let prepared = WorkspaceSnapshot::new(vec![
            file("src/app.py", "print('prepared')\n"),
            file("task/README.md", "public fixture\n"),
        ])
        .unwrap();
        let resolve = resolver(&root);
        let arms = materialize(&prepared, &root, dir.path(), false, &bundles(), &resolve).unwrap();
        assert_eq!(arms.authoring.paths(), ["src/app.py", "task/README.md"]);
        let text = |snapshot: &WorkspaceSnapshot, path| snapshot.read_text(path).unwrap();
        assert_eq!(text(&arms.baseline, "AGENTS.md"), "baseline agents\n");
        assert_eq!(text(&arms.baseline, "docs/GUIDE.md"), "unchanged guide\n");
        assert_eq!(text(&arms.candidate, "AGENTS.md"), "candidate agents\n");
        assert_eq!(text(&arms.candidate, "new/POLICY.md"), "new policy\n");
        assert_eq!(
            text(&arms.baseline, "task/README.md"),
            text(&arms.candidate, "task/README.md")
        );
    }

    #[test]
    fn materialization_mirrors_home_instruction_targets_into_guest_home() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        let root = home.join("repo");
        let agents = home.join(".codex/AGENTS.md");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(agents.parent().unwrap()).unwrap();
        std::fs::write(root.join("README.md"), "workspace\n").unwrap();
        std::fs::write(&agents, "baseline global\n").unwrap();
        let bundle = |text: &str| {
            bundle_snapshot(
                vec![target_snapshot(
                    "markdown:global-codex/AGENTS.md",
                    Some(text.into()),
                )],
                Value::Null,
            )
        };
        let bundles = (bundle("baseline global\n"), bundle("candidate global\n"));
        let resolve = move |_: &str| Ok(agents.clone());
        let arms = materialize(
            &capture_workspace(&root).unwrap(),
            &root,
            &home,
            true,
            &bundles,
            &resolve,
        )
        .unwrap();
        assert_eq!(arms.baseline.paths(), ["README.md"]);
        assert_eq!(arms.candidate.paths(), ["README.md"]);
        let runtime = |files: &[RuntimeFile]| -> Vec<(String, Vec<u8>)> {
            files
                .iter()
                .map(|f| (f.path.clone(), f.content.clone()))
                .collect()
        };
        assert_eq!(
            runtime(&arms.baseline_runtime_files),
            [(
                "/root/.codex/AGENTS.md".to_string(),
                b"baseline global\n".to_vec()
            )]
        );
        assert_eq!(
            runtime(&arms.candidate_runtime_files),
            [(
                "/root/.codex/AGENTS.md".to_string(),
                b"candidate global\n".to_vec()
            )]
        );
    }

    #[test]
    fn materialization_rejects_managed_target_outside_workspace_and_home() {
        let dir = tempfile::tempdir().unwrap();
        let root = workspace(dir.path());
        let resolve = |_: &str| Ok(PathBuf::from("/opt/outside.md"));
        let error = materialize(
            &capture_workspace(&root).unwrap(),
            &root,
            dir.path(),
            true,
            &bundles(),
            &resolve,
        )
        .unwrap_err();
        assert!(
            error.contains("outside the sandbox workspace and host home"),
            "{error}"
        );
    }

    #[test]
    fn snapshots_round_trip_through_their_archive() {
        let snapshot = WorkspaceSnapshot::new(vec![
            file("a.txt", "one\n"),
            WorkspaceFile::new("bin/run.sh", b"#!/bin/sh\n".to_vec(), 0o755).unwrap(),
        ])
        .unwrap();
        assert_eq!(
            WorkspaceSnapshot::from_archive(&snapshot.archive()).unwrap(),
            snapshot
        );
    }
}
