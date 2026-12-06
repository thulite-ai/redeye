//! Framing value 1, `task-line-content-line-short-last`: the exact window
//! framing format used by version 3 multi-head encoders.
//!
//! Every piece is tokenized by itself and the id lists are joined. Then:
//!
//! 1. **head** = `[CLS]` + `ids("TASK\n")` + the task's ids + `ids("\n")` +
//!    `[SEP]` + `ids("CONTENT\n")`. With no task, the three task parts are
//!    absent: `[CLS] [SEP] ids("CONTENT\n")`.
//! 2. **body** = the content's ids. **room** = `window - len(head) - 1`. A
//!    call whose room is no more than the overlap is refused.
//! 3. **Windows**: from `at = 0`, `head + body[at..at + room] + [SEP]`,
//!    stopping once `at + room >= len(body)`, else `at += room - overlap`.
//!    Every window carries the whole head (the content line included), the
//!    last window is short (never moved back), and an empty body gives one
//!    window, `head + [SEP]`.
//!
//! **The task.** The definition reads the first `task_max` ids of a longer
//! task. Redeye never cuts by default: [`TaskMode::Refuse`] refuses such a task
//! ([`FramingError::TaskTooLong`]). Only a caller that asks for it
//! ([`TaskMode::CutAsTrained`]) gets the cut, and the cut is in the result's
//! type ([`TaskRead::Cut`]), with both lengths. A task of at most `task_max`
//! ids gives the same windows in both modes.
//!
//! **No cap on the windows**: a content takes as
//! many windows as it needs. What bounds their count is the content's bytes
//! (at most the tokenizer's `INPUT_BYTES`, and under `decode-v5` its
//! footer, `FOOTER_BYTES_MAX`, besides) and the profile's stride;
//! [`windows_needed`] gives that count as a derived fact. Memory does not
//! grow with it: the range list is reserved once, fallibly, and
//! `encoder_text` scores each window and folds it before the next. Time does
//! grow with it, so a caller's deadline is the bound on time. The version 2
//! runner keeps its own cap (`WINDOWS_MAX`, spec), unchanged.
//!
//! Note: nothing selects it, and no image links this crate.

use alloc::vec::Vec;
use core::ops::Range;

use crate::identity::TrainedProfile;

/// The ids of the three fixed lines, each tokenized by itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineIds<'a> {
    /// `ids("TASK\n")`.
    pub task_line: &'a [u32],
    /// `ids("\n")`.
    pub newline: &'a [u32],
    /// `ids("CONTENT\n")`.
    pub content_line: &'a [u32],
}

/// What a task longer than the profile's `task_max` gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TaskMode {
    /// Refused ([`FramingError::TaskTooLong`]): Redeye never cuts. The default.
    Refuse,
    /// Cut to its first `task_max` ids, as the trainer did, and marked
    /// ([`TaskRead::Cut`]).
    CutAsTrained,
}

/// How much of the task the windows read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TaskRead {
    /// No task.
    None,
    /// The whole task, this many ids.
    Whole {
        /// Its ids.
        ids: usize,
    },
    /// The task was cut.
    Cut {
        /// The ids the task had.
        had: usize,
        /// The ids the windows read: the first `task_max`.
        read: usize,
    },
}

/// Why no windows were cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FramingError {
    /// The head leaves the body no more room than the overlap (or no room).
    Room,
    /// A task longer than the profile's `task_max`, under [`TaskMode::Refuse`].
    TaskTooLong {
        /// Its ids.
        len: usize,
        /// The profile's `task_max`.
        limit: usize,
    },
    /// The range list could not be allocated.
    Resource,
    /// A profile number that does not fit this machine's `usize`.
    Profile,
}

impl FramingError {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            FramingError::Room => "redeye-model-framing-room",
            FramingError::TaskTooLong { .. } => "redeye-model-framing-task-too-long",
            FramingError::Resource => "redeye-model-framing-resource",
            FramingError::Profile => "redeye-model-framing-profile",
        }
    }
}

/// One call's windows: the head every window starts with and the body
/// range each window reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Framed {
    head: Vec<u32>,
    ranges: Vec<Range<usize>>,
    task: TaskRead,
}

impl Framed {
    /// The head every window starts with.
    #[must_use]
    pub fn head(&self) -> &[u32] {
        &self.head
    }

    /// Each window's range of the body, in order.
    #[must_use]
    pub fn ranges(&self) -> &[Range<usize>] {
        &self.ranges
    }

    /// How much of the task the windows read.
    #[must_use]
    pub const fn task(&self) -> TaskRead {
        self.task
    }

    /// Window `index` over `body`: the head, the body's range, then `sep`.
    /// `None` past the last window or for a body shorter than the one
    /// framed.
    #[must_use]
    pub fn window(&self, body: &[u32], sep: u32, index: usize) -> Option<Vec<u32>> {
        let range = self.ranges.get(index)?;
        let part = body.get(range.clone())?;
        let mut ids = Vec::new();
        ids.try_reserve_exact(self.head.len().checked_add(part.len())?.checked_add(1)?)
            .ok()?;
        ids.extend_from_slice(&self.head);
        ids.extend_from_slice(part);
        ids.push(sep);
        Some(ids)
    }
}

/// Cut one call's windows by framing value 1.
///
/// # Errors
///
/// [`FramingError::Profile`] for a profile number past `usize`;
/// [`FramingError::TaskTooLong`] for a task past `task_max` under
/// [`TaskMode::Refuse`]; [`FramingError::Room`] where the head leaves the
/// body no more than the overlap; [`FramingError::Resource`] where an
/// allocation fails. Never for the number of windows.
pub fn frame(
    profile: TrainedProfile,
    cls: u32,
    sep: u32,
    lines: LineIds<'_>,
    task: Option<&[u32]>,
    body: usize,
    mode: TaskMode,
) -> Result<Framed, FramingError> {
    let task_max = number(profile.task_max)?;
    let (read, task_read) = match task {
        None => (None, TaskRead::None),
        Some(ids) if ids.len() <= task_max => (Some(ids), TaskRead::Whole { ids: ids.len() }),
        Some(ids) => match mode {
            TaskMode::Refuse => {
                return Err(FramingError::TaskTooLong {
                    len: ids.len(),
                    limit: task_max,
                });
            }
            TaskMode::CutAsTrained => (
                ids.get(..task_max),
                TaskRead::Cut {
                    had: ids.len(),
                    read: task_max,
                },
            ),
        },
    };
    let mut head = Vec::new();
    let task_part = read.map_or(0, |ids| {
        lines
            .task_line
            .len()
            .saturating_add(ids.len())
            .saturating_add(lines.newline.len())
    });
    let head_len = task_part
        .saturating_add(2)
        .saturating_add(lines.content_line.len());
    head.try_reserve_exact(head_len)
        .map_err(|_| FramingError::Resource)?;
    head.push(cls);
    if let Some(ids) = read {
        head.extend_from_slice(lines.task_line);
        head.extend_from_slice(ids);
        head.extend_from_slice(lines.newline);
    }
    head.push(sep);
    head.extend_from_slice(lines.content_line);
    let (room, advance) = stride(profile, head.len())?;
    let count = windows(body, room, advance);
    let mut ranges = Vec::new();
    ranges
        .try_reserve_exact(count)
        .map_err(|_| FramingError::Resource)?;
    let mut at = 0_usize;
    for _ in 0..count {
        ranges.push(at..at.saturating_add(room).min(body));
        at = at.saturating_add(advance);
    }
    Ok(Framed {
        head,
        ranges,
        task: task_read,
    })
}

/// The most windows framing value 1 cuts a content of `content_bytes` bytes
/// into under `profile`, behind a head of `head` ids: a derived fact, never
/// a cap.
///
/// A content of N bytes has at most N body ids: each id the tokenizer gives
/// takes at least one input byte (`redeye-text`'s
/// `encode_ordinary_counted`), and the boundary pre-pass never lengthens a
/// text (its `boundary.rs`). [`frame`] cuts a body of N ids into exactly this
/// many windows, and fewer ids never take more.
///
/// # Errors
///
/// [`FramingError::Profile`] and [`FramingError::Room`], as [`frame`] gives
/// them for that head.
pub fn windows_needed(
    profile: TrainedProfile,
    head: usize,
    content_bytes: usize,
) -> Result<usize, FramingError> {
    let (room, step) = stride(profile, head)?;
    Ok(windows(content_bytes, room, step))
}

/// A profile number as a `usize`.
fn number(n: u32) -> Result<usize, FramingError> {
    usize::try_from(n).map_err(|_| FramingError::Profile)
}

/// The body's room in each window behind a head of `head` ids, and the
/// stride between windows: refused unless the room is more than the overlap.
fn stride(profile: TrainedProfile, head: usize) -> Result<(usize, usize), FramingError> {
    let (window, overlap) = (number(profile.window)?, number(profile.overlap)?);
    let room = window
        .checked_sub(head)
        .and_then(|left| left.checked_sub(1))
        .ok_or(FramingError::Room)?;
    let step = room
        .checked_sub(overlap)
        .filter(|step| *step > 0)
        .ok_or(FramingError::Room)?;
    Ok((room, step))
}

/// The windows a body of `body` ids takes: one within the room, and one more
/// for each stride, or part of one, past it. `step` is at least one.
const fn windows(body: usize, room: usize, step: usize) -> usize {
    if body <= room {
        1
    } else {
        body.saturating_sub(room).div_ceil(step).saturating_add(1)
    }
}
