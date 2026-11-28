//! The managed instruction files a reflection's proposals change (`runs/targets.py`,
//! `runs/bundles.py`): the target registry, a capture of every file it admits as a bundle with
//! content-derived revisions, and the drift check a pending review's run view carries.
//!
//! Revisions are Python's `revision_hash` (canonical JSON, `ensure_ascii`), so a bundle captured
//! here has the revision the Python services give it, and a baseline stored by Python compares
//! equal to an unchanged capture.

use std::collections::{BTreeSet, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::LazyLock;

use monopole_ces::canonical_json;
use regex::Regex;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::state::expand_user;

/// Directories a Markdown root's files may not sit under.
pub const EXCLUDED_MARKDOWN_DIRECTORIES: [&str; 16] = [
    ".cache",
    ".flox",
    ".git",
    ".mypy_cache",
    ".nox",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "cache",
    "coverage",
    "dist",
    "node_modules",
    "vendor",
];

/// A failure the drift check reports (Python's `PromotionError`), with the locators it names.
#[derive(Debug)]
pub struct PromotionError {
    pub message: String,
    pub changed: Vec<String>,
}

fn promotion_error(message: String, changed: &[String]) -> PromotionError {
    let changed: BTreeSet<String> = changed.iter().cloned().collect();
    PromotionError {
        message,
        changed: changed.into_iter().collect(),
    }
}

/// `sha256:` and the hex SHA-256 of `value`'s canonical JSON.
pub fn revision_hash(value: &Value) -> String {
    let digest = Sha256::digest(canonical_json::to_string(value).as_bytes());
    format!("sha256:{}", hex::encode(digest))
}

/// One file's snapshot as `TargetSnapshot.to_dict` writes it.
pub fn target_snapshot(locator: &str, content: Option<String>) -> Value {
    let display_name = locator.rsplit('/').next().unwrap_or(locator).to_string();
    let revision = revision_hash(&json!({
        "kind": "file", "locator": locator, "exists": content.is_some(), "content": content,
    }));
    json!({
        "kind": "file",
        "locator": locator,
        "display_name": display_name,
        "path": null,
        "exists": content.is_some(),
        "content": content,
        "revision": revision,
    })
}

/// A bundle as `BundleSnapshot.to_dict` writes it: targets sorted by locator, and a revision
/// over their kinds, locators, and revisions.
pub fn bundle_snapshot(mut targets: Vec<Value>, scope: Value) -> Value {
    targets.sort_by(|a, b| a["locator"].as_str().cmp(&b["locator"].as_str()));
    let identity: Vec<Value> = targets
        .iter()
        .map(|target| json!([target["kind"], target["locator"], target["revision"]]))
        .collect();
    let revision = revision_hash(&Value::Array(identity));
    json!({"scope": scope, "targets": targets, "revision": revision})
}

fn locators(bundle: &Value) -> Vec<String> {
    bundle["targets"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|target| target["locator"].as_str().map(str::to_string))
        .collect()
}

fn by_locator<'a>(bundle: &'a Value, locator: &str) -> Option<&'a Value> {
    bundle["targets"]
        .as_array()?
        .iter()
        .find(|target| target["locator"] == locator)
}

/// Locators whose existence or content differ, an absent target counting as a missing one.
pub fn changed_locators(expected: &Value, current: &Value) -> Vec<String> {
    let all: BTreeSet<String> = locators(expected)
        .into_iter()
        .chain(locators(current))
        .collect();
    let state = |target: Option<&Value>| match target {
        Some(target) => (target["exists"].clone(), target["content"].clone()),
        None => (Value::Bool(false), Value::Null),
    };
    all.into_iter()
        .filter(|locator| {
            state(by_locator(expected, locator)) != state(by_locator(current, locator))
        })
        .collect()
}

#[derive(Debug, Clone)]
enum Entry {
    File {
        id: String,
        path: String,
    },
    Skills {
        id: String,
        root: String,
    },
    Markdown {
        id: String,
        root: String,
        files: Vec<String>,
        allow_create: bool,
    },
}

impl Entry {
    fn id(&self) -> &str {
        match self {
            Entry::File { id, .. } | Entry::Skills { id, .. } | Entry::Markdown { id, .. } => id,
        }
    }
}

/// A loaded target registry.
pub struct Registry {
    path: PathBuf,
    source_text: String,
    base: PathBuf,
    entries: Vec<Entry>,
    /// Each entry as `model_dump(exclude_none=True)` gives it.
    public: Vec<Value>,
    digest: String,
}

/// Why `resolve_locator` refused a locator: Python raises `KeyError(locator)` for one no entry
/// admits and `ValueError` for a malformed or already existing one.
#[derive(Debug, Clone, PartialEq)]
pub enum LocatorError {
    Key(String),
    Value(String),
}

fn stable_id(value: &str) -> bool {
    static ID: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^[A-Za-z0-9][A-Za-z0-9._-]*$").expect("a valid pattern"));
    ID.is_match(value)
}

fn suffix(path: &str) -> &str {
    let name = path.rsplit('/').next().unwrap_or(path);
    match name.rfind('.') {
        Some(index) if index > 0 && index < name.len() - 1 => &name[index..],
        _ => "",
    }
}

fn configured_path(value: &str, markdown: bool) -> Result<(), String> {
    if value.is_empty() || value.contains('\0') {
        return Err("target path must be nonblank".into());
    }
    if !expand_user(value).is_absolute() && value.split('/').any(|part| part == "..") {
        return Err("relative target paths cannot escape the registry directory".into());
    }
    if markdown && suffix(value) != ".md" {
        return Err("file targets must use the .md suffix".into());
    }
    Ok(())
}

fn markdown_relative(value: &str) -> Result<String, String> {
    let parts: Vec<&str> = value.split('/').collect();
    let unsafe_part = parts.iter().any(|part| ["", ".", ".."].contains(part));
    let excluded = parts[..parts.len() - 1]
        .iter()
        .any(|part| EXCLUDED_MARKDOWN_DIRECTORIES.contains(part));
    if value.is_empty()
        || value.contains('\0')
        || value.starts_with('/')
        || unsafe_part
        || excluded
        || suffix(value) != ".md"
    {
        return Err("Markdown paths must be safe relative .md paths".into());
    }
    Ok(value.to_string())
}

fn string_field(object: &Map<String, Value>, key: &str) -> Result<String, String> {
    object
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| format!("{key}: a string is required"))
}

/// The registry entry and its public form for the contract digest (`model_dump(exclude_none)`).
fn parse_entry(value: &Value) -> Result<(Entry, Value), String> {
    let object = value.as_object().ok_or("a target must be an object")?;
    let kind = object.get("kind").and_then(Value::as_str).unwrap_or("");
    let allowed: &[&str] = match kind {
        "file" => &["kind", "id", "path", "description"],
        "skill_collection" => &["kind", "id", "root", "description"],
        "markdown_root" => &["kind", "id", "root", "files", "allow_create", "description"],
        _ => return Err(format!("unknown target kind {kind:?}")),
    };
    if let Some(extra) = object.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(format!("{extra}: extra inputs are not permitted"));
    }
    let id = string_field(object, "id")?;
    if !stable_id(&id) {
        return Err("target IDs must be nonblank stable identifiers".into());
    }
    let mut public = Map::new();
    public.insert("kind".into(), json!(kind));
    public.insert("id".into(), json!(id));
    let entry = match kind {
        "file" => {
            let path = string_field(object, "path")?;
            configured_path(&path, true)?;
            public.insert("path".into(), json!(path));
            Entry::File { id, path }
        }
        "skill_collection" => {
            let root = string_field(object, "root")?;
            configured_path(&root, false)?;
            public.insert("root".into(), json!(root));
            Entry::Skills { id, root }
        }
        _ => {
            let root = string_field(object, "root")?;
            configured_path(&root, false)?;
            let mut files = object
                .get("files")
                .and_then(Value::as_array)
                .ok_or("files: a list is required")?
                .iter()
                .map(|file| {
                    file.as_str()
                        .ok_or_else(|| "Markdown paths must be nonblank".to_string())
                        .and_then(markdown_relative)
                })
                .collect::<Result<Vec<_>, _>>()?;
            if files.iter().collect::<HashSet<_>>().len() != files.len() {
                return Err("Markdown root files must be unique".into());
            }
            files.sort();
            let allow_create = object
                .get("allow_create")
                .and_then(Value::as_bool)
                .ok_or("allow_create: a boolean is required")?;
            public.insert("root".into(), json!(root));
            public.insert("files".into(), json!(files));
            public.insert("allow_create".into(), json!(allow_create));
            Entry::Markdown {
                id,
                root,
                files,
                allow_create,
            }
        }
    };
    match object.get("description") {
        None | Some(Value::Null) => {}
        Some(Value::String(text)) => {
            let text = crate::text::py_strip(text);
            if text.is_empty() || text.chars().count() > 500 {
                return Err("description: must be 1 to 500 characters".into());
            }
            public.insert("description".into(), json!(text));
        }
        Some(_) => return Err("description: a string is required".into()),
    }
    Ok((entry, Value::Object(public)))
}

/// `base / value` with `~` expanded, unless `value` is absolute (Python's `_resolve`).
fn resolve(base: &Path, value: &str) -> PathBuf {
    let expanded = expand_user(value);
    if expanded.is_absolute() {
        expanded
    } else {
        base.join(expanded)
    }
}

/// `path` with `.` and `..` folded away, as `Path.resolve(strict=False)` leaves a path whose
/// folders hold no symlinks (capture refuses symlinks anyway).
fn normalized(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

fn is_symlink(path: &Path) -> bool {
    path.symlink_metadata()
        .map(|meta| meta.file_type().is_symlink())
        .unwrap_or(false)
}

fn reject_symlinks(path: &Path) -> Result<(), String> {
    let path = normalized(path);
    let mut current = Some(path.as_path());
    while let Some(folder) = current {
        if is_symlink(folder) {
            return Err(format!(
                "target path contains a symlink: {}",
                path.display()
            ));
        }
        current = folder.parent();
    }
    Ok(())
}

/// A file's text as Python's `read_text` gives it: UTF-8 with `\r\n` and `\r` read as `\n`.
fn read_text(path: &Path, locator: &str) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
    let text =
        String::from_utf8(bytes).map_err(|_| format!("target is not valid UTF-8: {locator}"))?;
    Ok(text.replace("\r\n", "\n").replace('\r', "\n"))
}

impl Registry {
    /// Loads the registry at `path`, as `load_target_registry` does.
    pub fn load(path: &str) -> Result<Registry, String> {
        let expanded = expand_user(path);
        let registry_path = std::fs::canonicalize(&expanded).map_err(|error| {
            format!(
                "[Errno {}] {}: '{}'",
                error.raw_os_error().unwrap_or(0),
                os_error_text(&error),
                failed_component(&expanded).display()
            )
        })?;
        let text = std::fs::read_to_string(&registry_path).map_err(|error| error.to_string())?;
        let document: Value = serde_json::from_str(&text).map_err(|error| error.to_string())?;
        let object = document
            .as_object()
            .ok_or("the registry must be an object")?;
        if let Some(extra) = object
            .keys()
            .find(|key| !["schema_version", "targets"].contains(&key.as_str()))
        {
            return Err(format!("{extra}: extra inputs are not permitted"));
        }
        if object.get("schema_version") != Some(&json!("1")) {
            return Err("schema_version: Input should be '1'".into());
        }
        let parsed = object
            .get("targets")
            .and_then(Value::as_array)
            .ok_or("targets: a list is required")?
            .iter()
            .map(parse_entry)
            .collect::<Result<Vec<_>, _>>()?;
        let (entries, public): (Vec<Entry>, Vec<Value>) = parsed.into_iter().unzip();
        let ids: HashSet<&str> = entries.iter().map(Entry::id).collect();
        if ids.len() != entries.len() {
            return Err("duplicate target IDs".into());
        }
        let base = registry_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default();
        let mut resolved: Vec<(PathBuf, bool)> = Vec::new();
        for entry in &entries {
            let (value, container) = match entry {
                Entry::File { path, .. } => (path, false),
                Entry::Skills { root, .. } | Entry::Markdown { root, .. } => (root, true),
            };
            let path = normalized(&resolve(&base, value));
            for (other, other_container) in &resolved {
                let inside = |a: &Path, b: &Path| a != b && b.starts_with(a);
                let mut overlaps = &path == other;
                if container && *other_container {
                    overlaps = overlaps || inside(&path, other) || inside(other, &path);
                } else if container {
                    overlaps = overlaps || inside(&path, other);
                } else if *other_container {
                    overlaps = overlaps || inside(other, &path);
                }
                if overlaps {
                    return Err("overlapping registry targets".into());
                }
            }
            resolved.push((path, container));
        }
        let digest = revision_hash(&json!({"schema_version": "1", "targets": public}));
        Ok(Registry {
            path: registry_path,
            source_text: text,
            base,
            entries,
            public,
            digest,
        })
    }

    fn capture_path(&self, locator: &str, path: &Path) -> Result<Value, String> {
        reject_symlinks(path)?;
        if !path.exists() {
            return Ok(target_snapshot(locator, None));
        }
        if !path.is_file() {
            return Err(format!("target is not a file: {locator}"));
        }
        Ok(target_snapshot(locator, Some(read_text(path, locator)?)))
    }

    /// Every admitted file as one bundle, scoped by the registry's contract digest.
    pub fn capture(&self) -> Result<Value, String> {
        let mut targets = Vec::new();
        for entry in &self.entries {
            match entry {
                Entry::File { id, path } => {
                    targets.push(
                        self.capture_path(&format!("file:{id}"), &resolve(&self.base, path))?,
                    );
                }
                Entry::Markdown {
                    id, root, files, ..
                } => {
                    let root = resolve(&self.base, root);
                    reject_symlinks(&root)?;
                    if root.exists() && !root.is_dir() {
                        return Err(format!("Markdown root is not a directory: {id}"));
                    }
                    for relative in files {
                        targets.push(self.capture_path(
                            &format!("markdown:{id}/{relative}"),
                            &root.join(relative),
                        )?);
                    }
                }
                Entry::Skills { id, root } => {
                    let root = resolve(&self.base, root);
                    reject_symlinks(&root)?;
                    if !root.exists() {
                        continue;
                    }
                    if !root.is_dir() {
                        return Err(format!("skill collection is not a directory: {id}"));
                    }
                    let mut children: Vec<PathBuf> = std::fs::read_dir(&root)
                        .map_err(|error| error.to_string())?
                        .filter_map(|child| child.ok().map(|child| child.path()))
                        .collect();
                    children.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
                    for child in children {
                        reject_symlinks(&child)?;
                        if !child.is_dir() {
                            continue;
                        }
                        let skill = child.join("SKILL.md");
                        if skill.exists() || is_symlink(&skill) {
                            let name = child.file_name().unwrap_or_default().to_string_lossy();
                            if !stable_id(&name) {
                                return Err(format!(
                                    "invalid skill directory name in collection {id}"
                                ));
                            }
                            targets.push(
                                self.capture_path(&format!("skills:{id}/{name}/SKILL.md"), &skill)?,
                            );
                        }
                    }
                }
            }
        }
        Ok(bundle_snapshot(
            targets,
            json!({"kind": "registry", "target_id": self.digest, "patterns": []}),
        ))
    }

    /// The public contract reflection pins and shows the proposal writer
    /// (`TargetRegistry.contract_manifest`): each target's kind, ID, description, allowed
    /// actions, and locator format, plus the registry's digest.
    pub fn contract_manifest(&self) -> Value {
        let targets: Vec<Value> = self
            .entries
            .iter()
            .zip(&self.public)
            .map(|(entry, public)| {
                let mut profile = Map::new();
                profile.insert("kind".into(), public["kind"].clone());
                profile.insert("id".into(), json!(entry.id()));
                if let Some(description) = public.get("description") {
                    profile.insert("description".into(), description.clone());
                }
                let (actions, format) = match entry {
                    Entry::File { id, .. } => (json!(["update", "create"]), format!("file:{id}")),
                    Entry::Skills { id, .. } => (
                        json!(["update", "create"]),
                        format!("skills:{id}/<skill-name>/SKILL.md"),
                    ),
                    Entry::Markdown {
                        id, allow_create, ..
                    } => (
                        if *allow_create {
                            json!(["update", "create"])
                        } else {
                            json!(["update"])
                        },
                        format!("markdown:{id}/<relative-path.md>"),
                    ),
                };
                profile.insert("allowed_actions".into(), actions);
                profile.insert("locator_format".into(), json!(format));
                Value::Object(profile)
            })
            .collect();
        json!({"schema_version": "1", "targets": targets, "digest": self.digest})
    }

    /// The file `locator` names (`TargetRegistry.resolve_locator`). With
    /// `require_absent_for_create`, a Markdown root must allow creates (any safe path in it),
    /// and the file must not exist yet.
    pub fn resolve_locator(
        &self,
        locator: &str,
        require_absent_for_create: bool,
    ) -> Result<PathBuf, LocatorError> {
        let key = || LocatorError::Key(locator.to_string());
        let mut found = None;
        for entry in &self.entries {
            match entry {
                Entry::File { id, path } if locator == format!("file:{id}") => {
                    found = Some(resolve(&self.base, path));
                }
                Entry::Skills { id, root } if locator.starts_with(&format!("skills:{id}/")) => {
                    let relative = &locator[format!("skills:{id}/").len()..];
                    let parts: Vec<&str> = relative
                        .split('/')
                        .filter(|part| !part.is_empty() && *part != ".")
                        .collect();
                    if parts.len() != 2 || parts[1] != "SKILL.md" || !stable_id(parts[0]) {
                        return Err(LocatorError::Value(
                            "skill locators must be <skill>/SKILL.md".into(),
                        ));
                    }
                    found = Some(resolve(&self.base, root).join(parts[0]).join("SKILL.md"));
                }
                Entry::Markdown {
                    id,
                    root,
                    files,
                    allow_create,
                } if locator.starts_with(&format!("markdown:{id}/")) => {
                    let relative = markdown_relative(&locator[format!("markdown:{id}/").len()..])
                        .map_err(LocatorError::Value)?;
                    if require_absent_for_create {
                        if !allow_create {
                            return Err(key());
                        }
                    } else if !files.contains(&relative) {
                        return Err(key());
                    }
                    found = Some(resolve(&self.base, root).join(relative));
                }
                _ => continue,
            }
            break;
        }
        let path = found.ok_or_else(key)?;
        reject_symlinks(&path).map_err(LocatorError::Value)?;
        if require_absent_for_create && path.exists() {
            return Err(LocatorError::Value(format!(
                "create target already exists: {locator}"
            )));
        }
        Ok(path)
    }

    /// One admitted locator's current snapshot (`capture_locator`).
    pub fn capture_locator(&self, locator: &str) -> Result<Value, String> {
        let path = self.resolve_locator(locator, false).map_err(|e| match e {
            LocatorError::Key(l) | LocatorError::Value(l) => l,
        })?;
        self.capture_path(locator, &path)
    }

    /// Serializes drift checks and publication across processes (`promotion_guard`): an
    /// exclusive `flock` on `<registry>.promotion-lock`, held while the returned file lives.
    pub fn promotion_guard(&self) -> std::io::Result<std::fs::File> {
        use std::os::fd::AsRawFd;
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(format!("{}.promotion-lock", self.path.display()))?;
        // SAFETY: flock on a file descriptor this process owns.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(file)
    }

    /// Adds admitted Markdown create paths to the registry file before publication
    /// (`register_creates`); returns the locators it added.
    pub fn register_creates(&mut self, locators: &[String]) -> Result<Vec<String>, String> {
        let mut additions: Vec<(String, BTreeSet<String>)> = Vec::new();
        for locator in locators {
            for entry in &self.entries {
                if let Entry::Markdown {
                    id, allow_create, ..
                } = entry
                    && let Some(relative) = locator.strip_prefix(&format!("markdown:{id}/"))
                {
                    if !allow_create {
                        return Err(format!("'{locator}'"));
                    }
                    let relative = markdown_relative(relative)?;
                    match additions.iter_mut().find(|(i, _)| i == id) {
                        Some((_, set)) => {
                            set.insert(relative);
                        }
                        None => additions.push((id.clone(), BTreeSet::from([relative]))),
                    }
                    break;
                }
            }
        }
        let mut registered = Vec::new();
        let mut entries = self.entries.clone();
        for entry in &mut entries {
            if let Entry::Markdown { id, files, .. } = entry
                && let Some((_, added)) = additions.iter().find(|(i, _)| i == id)
            {
                for relative in added {
                    if !files.contains(relative) {
                        registered.push(format!("markdown:{id}/{relative}"));
                        files.push(relative.clone());
                    }
                }
                files.sort();
            }
        }
        if registered.is_empty() {
            return Ok(Vec::new());
        }
        self.replace_entries(entries)?;
        Ok(registered)
    }

    /// Removes registrations an unsuccessful create added (`unregister_absent_creates`).
    pub fn unregister_absent_creates(&mut self, locators: &[String]) -> Result<(), String> {
        let mut removals: Vec<(String, String)> = Vec::new();
        for locator in locators {
            let rest = locator.strip_prefix("markdown:").unwrap_or(locator);
            let (id, relative) = rest.split_once('/').unwrap_or((rest, ""));
            let path = self.resolve_locator(locator, false).map_err(|e| match e {
                LocatorError::Key(l) | LocatorError::Value(l) => l,
            })?;
            if path.exists() {
                return Err(format!("cannot unregister an existing target: {locator}"));
            }
            removals.push((id.to_string(), relative.to_string()));
        }
        let mut entries = self.entries.clone();
        for entry in &mut entries {
            if let Entry::Markdown { id, files, .. } = entry {
                files.retain(|f| !removals.iter().any(|(i, r)| i == id && r == f));
            }
        }
        self.replace_entries(entries)
    }

    /// Rewrites the registry file with `entries` (`_replace_entries`), refusing when someone
    /// else changed it since it was loaded.
    fn replace_entries(&mut self, entries: Vec<Entry>) -> Result<(), String> {
        let current = std::fs::read_to_string(&self.path).map_err(|e| e.to_string())?;
        if current != self.source_text {
            return Err("target registry changed after it was loaded".into());
        }
        let public: Vec<Value> = entries
            .iter()
            .zip(&self.public)
            .map(|(entry, old)| {
                let mut map = Map::new();
                map.insert("kind".into(), old["kind"].clone());
                map.insert("id".into(), json!(entry.id()));
                match entry {
                    Entry::File { path, .. } => {
                        map.insert("path".into(), json!(path));
                    }
                    Entry::Skills { root, .. } => {
                        map.insert("root".into(), json!(root));
                    }
                    Entry::Markdown {
                        root,
                        files,
                        allow_create,
                        ..
                    } => {
                        map.insert("root".into(), json!(root));
                        map.insert("files".into(), json!(files));
                        map.insert("allow_create".into(), json!(allow_create));
                    }
                }
                if let Some(description) = old.get("description") {
                    map.insert("description".into(), description.clone());
                }
                Value::Object(map)
            })
            .collect();
        let document = json!({"schema_version": "1", "targets": public});
        let content = canonical_json::dumps(&document, &canonical_json::INDENTED_ASCII) + "\n";
        crate::state::write_atomic(&self.path, &content).map_err(|e| e.to_string())?;
        self.entries = entries;
        self.public = public;
        self.source_text = content;
        Ok(())
    }

    /// Whether the registry still admits `locator` (`resolve_locator` without creating).
    fn admits(&self, locator: &str) -> bool {
        self.resolve_locator(locator, false).is_ok()
    }

    /// The capture plus an explicit missing target for each of `include_missing` the capture
    /// lacks (`TargetPromoter.capture`).
    pub fn capture_including(
        &self,
        include_missing: &[String],
    ) -> Result<Result<Value, PromotionError>, String> {
        let captured = self.capture()?;
        let present = locators(&captured);
        let missing: BTreeSet<&String> = include_missing
            .iter()
            .filter(|locator| !present.contains(locator))
            .collect();
        if missing.is_empty() {
            return Ok(Ok(captured));
        }
        let mut targets = captured["targets"].as_array().cloned().unwrap_or_default();
        for locator in missing {
            if !self.admits(locator) {
                return Ok(Err(promotion_error(
                    format!("target is no longer admitted by the registry: {locator}"),
                    std::slice::from_ref(locator),
                )));
            }
            targets.push(target_snapshot(locator, None));
        }
        Ok(Ok(bundle_snapshot(targets, captured["scope"].clone())))
    }
}

/// Where `Path.resolve(strict=True)` stops on a missing path: its existing folders resolved,
/// then the first component that doesn't exist.
fn failed_component(path: &Path) -> PathBuf {
    let mut prefix = PathBuf::new();
    for component in path.components() {
        let next = prefix.join(component);
        match std::fs::canonicalize(&next) {
            Ok(resolved) => prefix = resolved,
            Err(_) => return next,
        }
    }
    prefix
}

fn os_error_text(error: &std::io::Error) -> String {
    let text = error.to_string();
    match text.find(" (os error") {
        Some(index) => text[..index].to_string(),
        None => text,
    }
}

/// The registry the settings name, as `plugin/review.py` `promoter` loads it.
fn promoter(registry: Option<&str>) -> Result<Registry, PromotionError> {
    let Some(path) = registry.filter(|path| !path.is_empty()) else {
        return Err(promotion_error(
            "No target registry is set in Monopole's settings".into(),
            &[],
        ));
    };
    let path = expand_user(path).display().to_string();
    Registry::load(&path).map_err(|error| {
        promotion_error(
            format!("The target registry {path} can't be read: {error}"),
            &[],
        )
    })
}

/// A pending review with its live drift check (`ReviewService.overlay`): `stale` and
/// `changed_targets`, plus `current` and `stale_reason` when the managed files no longer match
/// the evaluated baseline. Other reviews come back unchanged.
pub fn overlay(
    review: Value,
    baseline: Option<&Value>,
    registry: Option<&str>,
) -> Result<Value, String> {
    let Value::Object(review) = review else {
        return Ok(review);
    };
    if review.get("status") != Some(&json!("pending")) {
        return Ok(Value::Object(review));
    }
    let mut derived: Map<String, Value> = review
        .into_iter()
        .filter(|(key, _)| {
            !["stale", "changed_targets", "current", "stale_reason"].contains(&key.as_str())
        })
        .collect();
    let Some(baseline) = baseline else {
        derived.insert("stale".into(), json!(true));
        derived.insert("changed_targets".into(), json!([]));
        derived.insert("current".into(), Value::Null);
        derived.insert(
            "stale_reason".into(),
            json!("Past baseline snapshot is unavailable"),
        );
        return Ok(Value::Object(derived));
    };
    let baseline_locators = locators(baseline);
    let captured = match promoter(registry) {
        Ok(registry) => registry.capture_including(&baseline_locators)?,
        Err(error) => Err(error),
    };
    let (current, changed, reason) = match captured {
        Err(error) => {
            let changed = if error.changed.is_empty() {
                baseline_locators
            } else {
                error.changed
            };
            (None, changed, Some(error.message))
        }
        Ok(current) if current == *baseline => (Some(current), Vec::new(), None),
        Ok(current) if current["scope"] != baseline["scope"] => {
            let all: BTreeSet<String> = baseline_locators
                .into_iter()
                .chain(locators(&current))
                .collect();
            (
                Some(current),
                all.into_iter().collect(),
                Some("target_changed".to_string()),
            )
        }
        Ok(current) => {
            let changed = changed_locators(baseline, &current);
            (Some(current), changed, Some("baseline_changed".to_string()))
        }
    };
    derived.insert("stale".into(), json!(reason.is_some()));
    derived.insert("changed_targets".into(), json!(changed));
    if let Some(reason) = reason {
        derived.insert("current".into(), current.unwrap_or(Value::Null));
        derived.insert("stale_reason".into(), json!(reason));
    }
    Ok(Value::Object(derived))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn registry(folder: &Path, targets: Value) -> String {
        let path = folder.join("targets.json");
        let document = json!({"schema_version": "1", "targets": targets});
        std::fs::write(&path, document.to_string()).unwrap();
        path.display().to_string()
    }

    fn captured(registry: &Registry) -> Vec<String> {
        locators(&registry.capture().unwrap())
    }

    fn markdown_root(files: Value) -> Value {
        json!([{"kind": "markdown_root", "id": "repo", "root": "repo", "files": files,
                "allow_create": true}])
    }

    #[test]
    fn a_skill_collection_captures_each_direct_skill_folder_by_name() {
        let folder = tempfile::tempdir().unwrap();
        let skills = folder.path().join("skills");
        for (dir, file) in [
            ("beta", "SKILL.md"),
            ("alpha", "SKILL.md"),
            ("alpha", "extra.md"),
            ("nested/child", "SKILL.md"),
            ("empty", "README.md"),
        ] {
            std::fs::create_dir_all(skills.join(dir)).unwrap();
            std::fs::write(skills.join(dir).join(file), dir).unwrap();
        }
        std::fs::write(skills.join("loose.md"), "not a folder").unwrap();
        let path = registry(
            folder.path(),
            json!([
                {"kind": "file", "id": "soul", "path": "SOUL.md"},
                {"kind": "skill_collection", "id": "repo-skills", "root": "skills"},
            ]),
        );

        let loaded = Registry::load(&path).unwrap();

        assert_eq!(
            captured(&loaded),
            [
                "file:soul",
                "skills:repo-skills/alpha/SKILL.md",
                "skills:repo-skills/beta/SKILL.md"
            ]
        );
        std::fs::create_dir_all(skills.join("bad name")).unwrap();
        std::fs::write(skills.join("bad name/SKILL.md"), "bad").unwrap();
        let error = loaded.capture().unwrap_err();
        assert_eq!(
            error,
            "invalid skill directory name in collection repo-skills"
        );
    }

    #[test]
    fn a_missing_skill_collection_captures_nothing() {
        let folder = tempfile::tempdir().unwrap();
        let path = registry(
            folder.path(),
            json!([{"kind": "skill_collection", "id": "s", "root": "skills"}]),
        );
        assert!(captured(&Registry::load(&path).unwrap()).is_empty());
    }

    #[test]
    fn a_markdown_create_registers_its_file_sorted_and_undo_removes_it() {
        let folder = tempfile::tempdir().unwrap();
        std::fs::create_dir(folder.path().join("repo")).unwrap();
        std::fs::write(folder.path().join("repo/AGENTS.md"), "old").unwrap();
        let path = registry(
            folder.path(),
            markdown_root(json!(["zeta.md", "AGENTS.md"])),
        );
        let mut loaded = Registry::load(&path).unwrap();
        let created = "markdown:repo/skills/new/SKILL.md".to_string();

        let added = loaded
            .register_creates(&[created.clone(), "markdown:repo/AGENTS.md".into()])
            .unwrap();

        assert_eq!(added, std::slice::from_ref(&created));
        let document: Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(
            document["targets"][0]["files"],
            json!(["AGENTS.md", "skills/new/SKILL.md", "zeta.md"])
        );
        let reloaded = Registry::load(&path).unwrap();
        assert!(
            reloaded
                .capture_including(std::slice::from_ref(&created))
                .unwrap()
                .is_ok()
        );
        // Registering again adds nothing and leaves the file alone.
        assert!(
            loaded
                .register_creates(std::slice::from_ref(&created))
                .unwrap()
                .is_empty()
        );

        loaded
            .unregister_absent_creates(std::slice::from_ref(&created))
            .unwrap();
        let document: Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(
            document["targets"][0]["files"],
            json!(["AGENTS.md", "zeta.md"])
        );
    }

    #[test]
    fn undo_refuses_a_create_whose_file_exists() {
        let folder = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(folder.path().join("repo/new")).unwrap();
        let path = registry(folder.path(), markdown_root(json!([])));
        let mut loaded = Registry::load(&path).unwrap();
        let created = "markdown:repo/new/AGENTS.md".to_string();
        loaded
            .register_creates(std::slice::from_ref(&created))
            .unwrap();
        std::fs::write(folder.path().join("repo/new/AGENTS.md"), "# New").unwrap();

        let error = loaded
            .unregister_absent_creates(std::slice::from_ref(&created))
            .unwrap_err();

        assert_eq!(
            error,
            format!("cannot unregister an existing target: {created}")
        );
    }

    #[test]
    fn a_create_is_refused_when_the_root_disallows_it_or_the_registry_changed() {
        let folder = tempfile::tempdir().unwrap();
        let created = "markdown:repo/new/AGENTS.md".to_string();
        let closed = json!([{"kind": "markdown_root", "id": "repo", "root": "repo",
                             "files": [], "allow_create": false}]);
        let path = registry(folder.path(), closed);
        let mut loaded = Registry::load(&path).unwrap();
        assert_eq!(
            loaded
                .register_creates(std::slice::from_ref(&created))
                .unwrap_err(),
            format!("'{created}'")
        );

        let path = registry(folder.path(), markdown_root(json!([])));
        let mut loaded = Registry::load(&path).unwrap();
        let human_edit = r#"{"schema_version": "1", "targets": [], "note": "human edit"}"#;
        std::fs::write(&path, human_edit).unwrap();
        assert_eq!(
            loaded
                .register_creates(std::slice::from_ref(&created))
                .unwrap_err(),
            "target registry changed after it was loaded"
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), human_edit);
    }
}
