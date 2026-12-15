//! Atomic file writes for generated files (`policy compose --output`,
//! `policy draft --output`, `hook ... --write`).
//!
//! Nothing here follows a symbolic link at a path it writes or backs up:
//! the file replaced is opened without following a link (`O_NOFOLLOW` on
//! Unix, after an `lstat`) and must be a regular file; its backup and the
//! new content are each written to an exclusive sibling temp file
//! (`O_CREAT | O_EXCL`, which never opens an existing name or a link),
//! synced, and renamed into place, so a link planted at `<path>.bak`, or
//! at the path itself, is replaced rather than written through. A temp
//! file is removed after a failure only when this write created it.

use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Where a write's backup of the file it replaced went.
pub(crate) fn backup_path(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(std::ffi::OsStr::to_os_string)
        .unwrap_or_default();
    name.push(".bak");
    path.with_file_name(name)
}

/// A fresh sibling temp file name for `stem` in `parent`.
fn temp_path(parent: &Path, stem: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    parent.join(format!(".{stem}.tmp.{}.{seq}", std::process::id()))
}

/// Create `tmp` exclusively (it must not exist, and a link there is never
/// followed). A `private` one is owner-only on Unix until its final
/// permissions are set; otherwise it takes the process's default mode.
fn create_exclusive(tmp: &Path, private: bool) -> Result<File, String> {
    let mut opts = OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        if private {
            opts.mode(0o600);
        }
        crate::mcp_proxy::no_follow(&mut opts);
    }
    #[cfg(not(unix))]
    let _ = private;
    opts.open(tmp)
        .map_err(|e| format!("cannot create `{}`: {e}", tmp.display()))
}

/// The file at `path`, if any: opened for reading without following a link
/// at the path, and a regular file (checked before the open by `lstat` and
/// after it through the handle).
///
/// # Errors
///
/// A link, a directory or any other non-regular file at `path`, or a
/// failed open.
fn open_existing(path: &Path) -> Result<Option<(File, Metadata)>, String> {
    let refuse = || {
        format!(
            "`{}` is not a regular file; refusing to replace it",
            path.display()
        )
    };
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("cannot inspect `{}`: {e}", path.display())),
        Ok(meta) if !meta.is_file() => return Err(refuse()),
        Ok(_) => {}
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    crate::mcp_proxy::no_follow(&mut opts);
    let file = opts
        .open(path)
        .map_err(|e| format!("cannot open `{}`: {e}", path.display()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("cannot inspect `{}`: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(refuse());
    }
    Ok(Some((file, meta)))
}

/// Fill the new file `tmp` from `fill`, give it `permissions` (it is
/// owner-only until then), sync it and rename it over `dest`. `tmp` is created exclusively here; it is removed
/// after a failure only if it was.
fn replace_via(
    tmp: &Path,
    dest: &Path,
    permissions: Option<fs::Permissions>,
    sync_all: bool,
    fill: impl FnOnce(&mut File) -> io::Result<()>,
) -> Result<(), String> {
    let mut out = create_exclusive(tmp, permissions.is_some())?;
    let result = (|| -> Result<(), String> {
        fill(&mut out).map_err(|e| format!("cannot write `{}`: {e}", tmp.display()))?;
        if let Some(permissions) = permissions {
            out.set_permissions(permissions)
                .map_err(|e| format!("cannot set permissions: {e}"))?;
        }
        let synced = if sync_all {
            out.sync_all()
        } else {
            out.sync_data()
        };
        synced.map_err(|e| format!("cannot sync `{}`: {e}", tmp.display()))?;
        fs::rename(tmp, dest).map_err(|e| format!("cannot replace `{}`: {e}", dest.display()))
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

/// Write `content` to `path` atomically: a unique sibling temp file, synced,
/// then renamed over `path`. An existing file is first backed up to
/// `<path>.bak` (returned) the same way, and its permissions are kept.
///
/// # Errors
///
/// A message naming the step that failed; a temp file this write created
/// is removed.
pub(crate) fn write_atomic(path: &Path, content: &str) -> Result<Option<PathBuf>, String> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("`{}` names no file", path.display()))?;
    let existing = open_existing(path)?;
    let backup = match existing {
        Some((mut source, meta)) => {
            let bak = backup_path(path);
            // Refuse an existing symlink or non-regular file at the backup
            // destination rather than replacing or following it.
            let _ = open_existing(&bak)
                .map_err(|e| format!("cannot back up `{}`: {e}", path.display()))?;
            replace_via(
                &temp_path(&parent, &format!("{file_name}.bak")),
                &bak,
                Some(meta.permissions()),
                false,
                |out| io::copy(&mut source, out).map(drop),
            )
            .map_err(|e| format!("cannot back up `{}`: {e}", path.display()))?;
            Some((bak, meta.permissions()))
        }
        None => None,
    };
    replace_via(
        &temp_path(&parent, file_name),
        path,
        backup.as_ref().map(|(_, permissions)| permissions.clone()),
        true,
        |out| out.write_all(content.as_bytes()),
    )?;
    Ok(backup.map(|(bak, _)| bak))
}

/// Write `bytes` to `path` atomically without leaving a `.bak` file behind
/// (for generated sealed kit artifacts such as `model_card_v4.bin` and
/// `SHA256SUMS`). Refuses any symbolic link or non-regular file at `path`.
///
/// # Errors
///
/// A message naming the step that failed; a temp file this write created is
/// removed.
pub(crate) fn write_bytes_atomic_no_backup(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("`{}` names no file", path.display()))?;
    let existing = open_existing(path)?;
    let permissions = existing.map(|(_, meta)| meta.permissions());
    replace_via(
        &temp_path(&parent, file_name),
        path,
        permissions,
        true,
        |out| out.write_all(bytes),
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "a test reports by panicking")]
mod tests {
    use super::{backup_path, replace_via, write_atomic};
    use std::path::PathBuf;

    fn fresh_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("redeye-fsutil-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn writes_then_backs_up_the_replaced_file() {
        let dir = fresh_dir("write");
        let path = dir.join("out.toml");
        assert_eq!(write_atomic(&path, "one\n").unwrap(), None);
        let bak = write_atomic(&path, "two\n").unwrap().unwrap();
        assert_eq!(bak, backup_path(&path));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "two\n");
        assert_eq!(std::fs::read_to_string(&bak).unwrap(), "one\n");
        assert!(write_atomic(&dir, "x").is_err(), "a directory is refused");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_temp_name_already_taken_is_never_removed() {
        let dir = fresh_dir("taken");
        let tmp = dir.join(".out.toml.tmp.taken");
        let dest = dir.join("out.toml");
        std::fs::write(&tmp, "someone else's\n").unwrap();
        let err = replace_via(&tmp, &dest, None, true, |_| Ok(())).unwrap_err();
        assert!(err.contains("cannot create"), "{err}");
        assert_eq!(
            std::fs::read_to_string(&tmp).unwrap(),
            "someone else's\n",
            "a file this write did not create is left alone"
        );
        assert!(!dest.exists());
        // A temp it did create is removed after a failure.
        let ours = dir.join(".out.toml.tmp.ours");
        let err = replace_via(&ours, &dest, None, true, |_| {
            Err(std::io::Error::other("fill failed"))
        })
        .unwrap_err();
        assert!(err.contains("fill failed"), "{err}");
        assert!(!ours.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn links_at_the_backup_or_the_path_are_never_written_through() {
        use std::os::unix::fs::symlink;
        let dir = fresh_dir("links");
        let victim = dir.join("victim.txt");
        std::fs::write(&victim, "precious\n").unwrap();
        let path = dir.join("out.toml");
        std::fs::write(&path, "one\n").unwrap();
        // A link planted where the backup goes is refused, leaving the link,
        // its target, and the original file untouched.
        symlink(&victim, backup_path(&path)).unwrap();
        let err = write_atomic(&path, "two\n").unwrap_err();
        assert!(err.contains("not a regular file"), "{err}");
        assert_eq!(std::fs::read_to_string(&victim).unwrap(), "precious\n");
        assert!(
            std::fs::symlink_metadata(backup_path(&path))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "one\n");
        // A link at the path itself is refused, its target untouched.
        let linked = dir.join("linked.toml");
        symlink(&victim, &linked).unwrap();
        let err = write_atomic(&linked, "evil\n").unwrap_err();
        assert!(err.contains("not a regular file"), "{err}");
        assert_eq!(std::fs::read_to_string(&victim).unwrap(), "precious\n");
        assert!(!backup_path(&linked).exists(), "nothing was backed up");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
