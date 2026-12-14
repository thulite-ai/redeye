//! Atomic file writes for generated files (`policy compose --output`,
//! `policy draft --output`, `hook ... --write`).

use std::fs::{self, OpenOptions};
use std::io::Write as _;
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

/// Write `content` to `path` atomically: a unique sibling temp file, synced,
/// then renamed over `path`. An existing file is first copied to
/// `<path>.bak` (returned), and its permissions are kept.
///
/// # Errors
///
/// A message naming the step that failed; the temp file is removed.
pub(crate) fn write_atomic(path: &Path, content: &str) -> Result<Option<PathBuf>, String> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("`{}` names no file", path.display()))?;
    let existing = fs::symlink_metadata(path).ok();
    if existing.as_ref().is_some_and(|m| !m.is_file()) {
        return Err(format!(
            "`{}` is not a regular file; refusing to replace it",
            path.display()
        ));
    }
    let backup = if existing.is_some() {
        let bak = backup_path(path);
        fs::copy(path, &bak).map_err(|e| format!("cannot back up `{}`: {e}", path.display()))?;
        Some(bak)
    } else {
        None
    };
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));
    let result = (|| -> Result<(), String> {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp)
            .map_err(|e| format!("cannot create `{}`: {e}", tmp.display()))?;
        file.write_all(content.as_bytes())
            .map_err(|e| format!("cannot write `{}`: {e}", tmp.display()))?;
        if let Some(meta) = &existing {
            fs::set_permissions(&tmp, meta.permissions())
                .map_err(|e| format!("cannot set permissions: {e}"))?;
        }
        file.sync_all()
            .map_err(|e| format!("cannot sync `{}`: {e}", tmp.display()))?;
        fs::rename(&tmp, path).map_err(|e| format!("cannot replace `{}`: {e}", path.display()))
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result.map(|()| backup)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "a test reports by panicking")]
mod tests {
    use super::{backup_path, write_atomic};

    #[test]
    fn writes_then_backs_up_the_replaced_file() {
        let dir = std::env::temp_dir().join(format!("redeye-fsutil-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("out.toml");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(backup_path(&path));
        assert_eq!(write_atomic(&path, "one\n").unwrap(), None);
        let bak = write_atomic(&path, "two\n").unwrap().unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "two\n");
        assert_eq!(std::fs::read_to_string(&bak).unwrap(), "one\n");
        assert!(write_atomic(&dir, "x").is_err(), "a directory is refused");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
