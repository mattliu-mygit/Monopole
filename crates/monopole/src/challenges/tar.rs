//! The tar archives that carry workspaces and runtime files into a sandbox and a final
//! workspace back out.
//!
//! `write` gives the bytes Python's `tarfile` writes in its default PAX format: one ustar
//! header per file (mtime, uid, and gid as given, names past 100 characters or not ASCII in a
//! pax `path` record), the end-of-archive blocks, and padding to a 10240-byte record.
//! `read` takes what a guest's `tar -cf` writes (ustar, pax, or GNU long names) and refuses
//! anything but regular files and directories.

const BLOCK: usize = 512;
const RECORD: usize = 20 * BLOCK;

/// One regular file to archive.
pub struct Entry<'a> {
    pub path: &'a str,
    pub content: &'a [u8],
    pub mode: u32,
}

/// A regular file read from an archive.
#[derive(Debug, Clone, PartialEq)]
pub struct File {
    pub path: String,
    pub content: Vec<u8>,
    pub mode: u32,
}

fn octal(out: &mut Vec<u8>, value: u64, digits: usize) {
    out.extend(format!("{value:0width$o}", width = digits - 1).bytes());
    out.push(0);
}

fn text(out: &mut Vec<u8>, value: &str, length: usize) {
    let mut bytes: Vec<u8> = value
        .chars()
        .map(|c| if c.is_ascii() { c as u8 } else { b'?' })
        .collect();
    bytes.truncate(length);
    bytes.resize(length, 0);
    out.extend(bytes);
}

fn header(name: &str, kind: u8, mode: u32, size: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(BLOCK);
    text(&mut out, name, 100);
    octal(&mut out, u64::from(mode & 0o7777), 8);
    octal(&mut out, 0, 8); // uid
    octal(&mut out, 0, 8); // gid
    octal(&mut out, size, 12);
    octal(&mut out, 0, 12); // mtime
    out.extend(b"        "); // checksum, summed as spaces
    out.push(kind);
    text(&mut out, "", 100); // linkname
    out.extend(b"ustar\x0000");
    text(&mut out, "", 32); // uname
    text(&mut out, "", 32); // gname
    text(&mut out, "", 8); // devmajor
    text(&mut out, "", 8); // devminor
    text(&mut out, "", 155); // prefix
    out.resize(BLOCK, 0);
    let sum: u32 = out.iter().map(|b| u32::from(*b)).sum();
    out[148..155].copy_from_slice(format!("{sum:06o}\0").as_bytes());
    out
}

fn pad(out: &mut Vec<u8>) {
    let remainder = out.len() % BLOCK;
    if remainder > 0 {
        out.resize(out.len() + BLOCK - remainder, 0);
    }
}

/// One pax record, `"<length> <keyword>=<value>\n"`, whose length counts itself.
fn pax_record(keyword: &str, value: &str) -> Vec<u8> {
    let base = keyword.len() + value.len() + 3;
    let mut length = 0;
    loop {
        let next = base + length.to_string().len();
        if next == length {
            break;
        }
        length = next;
    }
    format!("{length} {keyword}={value}\n").into_bytes()
}

/// The archive Python's `tarfile` (PAX format) writes for these files, in order.
pub fn write(entries: &[Entry]) -> Vec<u8> {
    let mut out = Vec::new();
    for entry in entries {
        if !entry.path.is_ascii() || entry.path.chars().count() > 100 {
            let records = pax_record("path", entry.path);
            out.extend(header("././@PaxHeader", b'x', 0, records.len() as u64));
            out.extend(records);
            pad(&mut out);
        }
        out.extend(header(
            entry.path,
            b'0',
            entry.mode,
            entry.content.len() as u64,
        ));
        out.extend(entry.content);
        pad(&mut out);
    }
    out.resize(out.len() + 2 * BLOCK, 0);
    let remainder = out.len() % RECORD;
    if remainder > 0 {
        out.resize(out.len() + RECORD - remainder, 0);
    }
    out
}

fn field(block: &[u8], start: usize, length: usize) -> String {
    let raw = &block[start..start + length];
    let end = raw.iter().position(|b| *b == 0).unwrap_or(raw.len());
    String::from_utf8_lossy(&raw[..end]).into_owned()
}

fn number(block: &[u8], start: usize, length: usize) -> Result<u64, String> {
    let raw = &block[start..start + length];
    if raw[0] == 0o200 {
        return Ok(raw[1..].iter().fold(0u64, |n, b| (n << 8) | u64::from(*b)));
    }
    let digits = field(block, start, length);
    let digits = digits.trim_matches(|c: char| c == ' ' || c == '\0');
    if digits.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(digits, 8).map_err(|_| "archive has an invalid number field".to_string())
}

/// Limits a read enforces as it goes, before holding everything in memory.
pub struct Limits {
    pub files: usize,
    pub file_bytes: u64,
    pub total_bytes: u64,
}

/// The regular files in `archive`, directories skipped; names keep the archive's form.
pub fn read(archive: &[u8], limits: &Limits) -> Result<Vec<File>, String> {
    let mut files = Vec::new();
    let mut total = 0u64;
    let mut offset = 0;
    let mut long_name: Option<String> = None;
    let mut pax_path: Option<String> = None;
    let mut pax_size: Option<u64> = None;
    while offset + BLOCK <= archive.len() {
        let block = &archive[offset..offset + BLOCK];
        if block.iter().all(|b| *b == 0) {
            break;
        }
        let stored = number(block, 148, 8)?;
        let sum: u64 = block
            .iter()
            .enumerate()
            .map(|(i, b)| {
                if (148..156).contains(&i) {
                    32
                } else {
                    u64::from(*b)
                }
            })
            .sum();
        if stored != sum {
            return Err("archive has a header with a bad checksum".into());
        }
        let kind = block[156];
        let size = pax_size.take().map_or_else(|| number(block, 124, 12), Ok)?;
        let start = offset + BLOCK;
        let end = start
            .checked_add(usize::try_from(size).map_err(|_| "archive entry is too large")?)
            .filter(|end| *end <= archive.len())
            .ok_or("archive is truncated")?;
        let data = &archive[start..end];
        offset = end.div_ceil(BLOCK) * BLOCK;
        match kind {
            b'L' => {
                long_name = Some(field(data, 0, data.len()));
                continue;
            }
            b'x' => {
                let records = String::from_utf8_lossy(data);
                for line in records.split_terminator('\n') {
                    let Some((_, record)) = line.split_once(' ') else {
                        return Err("archive has an invalid pax record".into());
                    };
                    match record.split_once('=') {
                        Some(("path", value)) => pax_path = Some(value.to_string()),
                        Some(("size", value)) => {
                            pax_size = Some(value.parse().map_err(|_| "invalid pax size")?);
                        }
                        _ => {}
                    }
                }
                continue;
            }
            b'g' => continue,
            _ => {}
        }
        let mut name = field(block, 0, 100);
        let prefix = field(block, 345, 155);
        if !prefix.is_empty() && &block[257..263] == b"ustar\0" {
            name = format!("{prefix}/{name}");
        }
        let name = pax_path.take().or(long_name.take()).unwrap_or(name);
        let directory = kind == b'5' || ((kind == b'0' || kind == 0) && name.ends_with('/'));
        if directory {
            continue;
        }
        if !matches!(kind, b'0' | 0 | b'7') {
            return Err("final workspace archive contains a non-file entry".into());
        }
        if files.len() >= limits.files {
            return Err("final workspace archive exceeds the maximum file count".into());
        }
        if size > limits.file_bytes {
            return Err("final workspace archive contains an oversized file".into());
        }
        total += size;
        if total > limits.total_bytes {
            return Err("final workspace archive exceeds the maximum total size".into());
        }
        files.push(File {
            path: name,
            content: data.to_vec(),
            mode: (number(block, 100, 8)? & 0o7777) as u32,
        });
    }
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: Limits = Limits {
        files: 100,
        file_bytes: 1 << 20,
        total_bytes: 1 << 22,
    };

    #[test]
    fn reads_back_what_it_writes() {
        let long = format!("{}/file.txt", "d".repeat(120));
        let entries = [
            Entry {
                path: "a.txt",
                content: b"one",
                mode: 0o644,
            },
            Entry {
                path: &long,
                content: b"",
                mode: 0o755,
            },
            Entry {
                path: "caf\u{e9}.md",
                content: &[0u8; 600],
                mode: 0o600,
            },
        ];
        let archive = write(&entries);
        assert_eq!(archive.len() % RECORD, 0);
        let files = read(&archive, &LIMITS).unwrap();
        let found: Vec<(&str, usize, u32)> = files
            .iter()
            .map(|f| (f.path.as_str(), f.content.len(), f.mode))
            .collect();
        assert_eq!(
            found,
            [
                ("a.txt", 3, 0o644),
                (long.as_str(), 0, 0o755),
                ("caf\u{e9}.md", 600, 0o600)
            ]
        );
    }

    #[test]
    fn reads_the_system_tar_and_refuses_links() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("w");
        let deep = root.join("x".repeat(90)).join("y".repeat(40));
        std::fs::create_dir_all(&deep).unwrap();
        std::fs::write(deep.join("z.txt"), "deep").unwrap();
        std::fs::write(root.join("top.txt"), "top").unwrap();
        let archive = dir.path().join("a.tar");
        let made = std::process::Command::new("tar")
            .env("COPYFILE_DISABLE", "1")
            .args([
                "-cf",
                archive.to_str().unwrap(),
                "-C",
                root.to_str().unwrap(),
                ".",
            ])
            .status()
            .unwrap();
        assert!(made.success());
        let mut files = read(&std::fs::read(&archive).unwrap(), &LIMITS).unwrap();
        files.sort_by(|a, b| a.path.cmp(&b.path));
        let names: Vec<&str> = files.iter().map(|f| f.path.as_str()).collect();
        let expected = format!("./{}/{}/z.txt", "x".repeat(90), "y".repeat(40));
        assert_eq!(names, ["./top.txt", expected.as_str()]);
        assert_eq!(files[1].content, b"deep");

        std::os::unix::fs::symlink("top.txt", root.join("link")).unwrap();
        let made = std::process::Command::new("tar")
            .env("COPYFILE_DISABLE", "1")
            .args([
                "-cf",
                archive.to_str().unwrap(),
                "-C",
                root.to_str().unwrap(),
                ".",
            ])
            .status()
            .unwrap();
        assert!(made.success());
        let error = read(&std::fs::read(&archive).unwrap(), &LIMITS).unwrap_err();
        assert!(error.contains("non-file entry"), "{error}");
    }

    #[test]
    fn enforces_its_limits_and_checksums() {
        let entries = [
            Entry {
                path: "a",
                content: b"12345",
                mode: 0o644,
            },
            Entry {
                path: "b",
                content: b"12345",
                mode: 0o644,
            },
        ];
        let archive = write(&entries);
        let limited = |files, file_bytes, total_bytes| {
            read(
                &archive,
                &Limits {
                    files,
                    file_bytes,
                    total_bytes,
                },
            )
            .unwrap_err()
        };
        assert!(limited(1, 10, 100).contains("file count"));
        assert!(limited(10, 4, 100).contains("oversized"));
        assert!(limited(10, 10, 9).contains("total size"));
        let mut corrupt = archive.clone();
        corrupt[0] = b'z';
        assert!(read(&corrupt, &LIMITS).unwrap_err().contains("checksum"));
    }
}
