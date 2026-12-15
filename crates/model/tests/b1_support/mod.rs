//! Shared helpers for the version 4 heads' cross-language parity tests: the
//! fixtures' location, a reader for their golden values (binary32 bit
//! patterns written as hex strings in a JSON file), the ULP distance, and a
//! threaded executor.
//!
//! The four micro fixtures are vendored beside this module
//! (`tests/b1_fixtures`), so their tests always run offline. A directory
//! named by `REDEYE_B1_FIXTURES_DIR` is read as well when it is set: the
//! same four fixtures as regenerated there, and the trained 768-wide joint
//! head (`joint_field_head_768_golden.json` there, its weights
//! `joint_head_eps000_br05_q8.safetensors` in that directory or in its
//! sibling `sweep_out`).
#![allow(dead_code, reason = "each test file uses a part")]

use std::path::{Path, PathBuf};

use redeye_model::encoder::EncoderError;
use redeye_model::exec::Executor;

/// The vendored micro fixtures, beside the model crate's tests (so a
/// test of another crate of the workspace reads them too).
pub(crate) fn vendored_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../model/tests/b1_fixtures")
}

/// The directory `REDEYE_B1_FIXTURES_DIR` names, if set and non-empty.
pub(crate) fn env_dir() -> Option<PathBuf> {
    std::env::var_os("REDEYE_B1_FIXTURES_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Every directory a micro fixture is read from: the vendored one, then
/// the environment's.
pub(crate) fn micro_dirs() -> Vec<PathBuf> {
    let mut dirs = vec![vendored_dir()];
    dirs.extend(env_dir());
    dirs
}

/// The trained 768-wide joint head's weights and golden file, when
/// `REDEYE_B1_FIXTURES_DIR` is set and holds them.
pub(crate) fn real_768() -> Option<(PathBuf, PathBuf)> {
    let dir = env_dir()?;
    let golden = dir.join("joint_field_head_768_golden.json");
    let name = "joint_head_eps000_br05_q8.safetensors";
    let weights = [dir.join(name), dir.join("../sweep_out").join(name)]
        .into_iter()
        .find(|p| p.is_file())?;
    golden.is_file().then_some((weights, golden))
}

/// A file's bytes, or a panic naming it.
pub(crate) fn read(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

/// A golden file's text.
pub(crate) struct Golden {
    text: String,
}

impl Golden {
    /// The golden file at `path`.
    pub(crate) fn open(path: &Path) -> Golden {
        Golden {
            text: String::from_utf8(read(path)).expect("golden file is UTF-8"),
        }
    }

    /// The array after `"key":`, between its brackets.
    fn array(&self, key: &str) -> &str {
        let tag = format!("\"{key}\":");
        let at = self
            .text
            .find(&tag)
            .unwrap_or_else(|| panic!("golden file has no {key}"));
        let rest = &self.text[at + tag.len()..];
        let open = rest.find('[').expect("an array");
        let mut depth = 0_usize;
        for (i, c) in rest[open..].char_indices() {
            match c {
                '[' => depth += 1,
                ']' => {
                    depth -= 1;
                    if depth == 0 {
                        return &rest[open + 1..open + i];
                    }
                }
                _ => {}
            }
        }
        panic!("unterminated array {key}")
    }

    /// The binary32 bit patterns of the hex strings under `key`.
    pub(crate) fn hex(&self, key: &str) -> Vec<u32> {
        self.array(key)
            .split(',')
            .map(|item| item.trim().trim_matches('"'))
            .filter(|item| !item.is_empty())
            .map(|item| {
                u32::from_str_radix(item.trim_start_matches("0x"), 16)
                    .unwrap_or_else(|_| panic!("{key}: {item} is not hex"))
            })
            .collect()
    }

    /// The integers under `key`.
    pub(crate) fn ints(&self, key: &str) -> Vec<u32> {
        self.array(key)
            .split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(|item| item.parse().expect("an integer"))
            .collect()
    }

    /// The number after `"key":` (the first such key in the file).
    pub(crate) fn number(&self, key: &str) -> f64 {
        let tag = format!("\"{key}\":");
        let at = self
            .text
            .find(&tag)
            .unwrap_or_else(|| panic!("golden file has no {key}"));
        let rest = self.text[at + tag.len()..].trim_start();
        let end = rest
            .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
            .unwrap_or(rest.len());
        rest[..end].parse().expect("a number")
    }

    /// A dimension (a whole number) under `key`.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the golden files' dimensions are small whole numbers"
    )]
    pub(crate) fn dim(&self, key: &str) -> usize {
        self.number(key) as usize
    }
}

/// Bit patterns as binary32 values.
pub(crate) fn floats(bits: &[u32]) -> Vec<f32> {
    bits.iter().map(|b| f32::from_bits(*b)).collect()
}

/// Binary32 values' bit patterns.
pub(crate) fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// A binary32 bit pattern on the line of ordered integers, so that
/// neighbouring values differ by one (`-0` and `+0` are both zero).
fn ordered(bits: u32) -> i64 {
    let magnitude = i64::from(bits & 0x7fff_ffff);
    if bits & 0x8000_0000 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// The largest distance in units in the last place between `got` and
/// `want`, element by element.
pub(crate) fn max_ulp(got: &[u32], want: &[u32]) -> u64 {
    assert_eq!(got.len(), want.len(), "lengths differ");
    got.iter()
        .zip(want)
        .map(|(g, w)| ordered(*g).abs_diff(ordered(*w)))
        .max()
        .unwrap_or(0)
}

/// A threaded executor: contiguous runs on scoped threads, as the `redeye`
/// binary's.
pub(crate) struct Threads(pub usize);

impl Executor for Threads {
    fn threads(&self) -> usize {
        self.0
    }

    fn for_chunks<T: Send, F>(
        &self,
        output: &mut [T],
        chunk_len: usize,
        work: F,
    ) -> Result<(), EncoderError>
    where
        F: Fn(usize, &mut [T]) -> Result<(), EncoderError> + Sync,
    {
        if chunk_len == 0 {
            return Err(EncoderError::Shape);
        }
        if output.is_empty() {
            return Ok(());
        }
        let chunks = output.len().div_ceil(chunk_len);
        let workers = self.0.min(chunks).max(1);
        let (base, extra) = (chunks / workers, chunks % workers);
        let mut runs = Vec::new();
        let mut rest = output;
        let mut first = 0;
        for w in 0..workers {
            let n = base + usize::from(w < extra);
            let (run, tail) = rest.split_at_mut((n * chunk_len).min(rest.len()));
            runs.push((first, run));
            first += n;
            rest = tail;
        }
        let work = &work;
        std::thread::scope(|scope| {
            let handles: Vec<_> = runs
                .into_iter()
                .map(|(f, run)| scope.spawn(move || work(f, run)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("a worker panicked"))
                .collect::<Result<Vec<()>, _>>()
                .map(|_| ())
        })
    }
}
