//! Long content is read in windows, never cut.
//!
//! `AnnotateV1` refuses an input past its token bound, because what a cut
//! would drop is exactly what might be the injection. A refusal is still an
//! unknown, and padding buys one. So content longer than a window is read in
//! overlapping windows that cover every token, and each question's answers
//! are joined toward its cautious side: no window can talk another one's
//! caution down.
//!
//! # The window comes from the model's context
//!
//! A window is counted in tokens, and one call must fit the model's context
//! whole: everything the layout writes besides the content, then one window
//! of content. [`plan`] is the one way to lay a call's windows out. It takes
//! the context and the call's fixed tokens, gives the content what is left,
//! and refuses a call that leaves no room. It never cuts. This crate holds
//! no tokenizer and runs no backbone, so the rest is a duty on the engine,
//! as the tokenizer's rule in [`crate::layout`] is:
//!
//! * `context` is the number of positions the engine runs the backbone at.
//! * `fixed` is the token count of every piece of the call but the content,
//!   as the engine's tokenizer counted it. Where it has not counted, it is
//!   [`Compiled::fixed_ceiling`](crate::layout::Compiled::fixed_ceiling). A
//!   ceiling is never less than the count, so it only makes the window
//!   smaller.
//! * The engine adds no token the layout did not place: no begin- or
//!   end-of-sequence token of its own. The ceiling counts only the layout's
//!   pieces, so with such a token it is one short and the call could pass
//!   its context.
//! * `tokens` is the content's own token count.
//! * An engine gets its windows from [`plan`] and from nowhere else.
//!   [`windows`] takes a window as it is given one and cannot tell whether
//!   it fits.

use alloc::vec::Vec;
use core::ops::Range;

use redeye_core::bounds::model::WINDOWS_MAX;
use redeye_core::bounds::{NORMALIZATION_TOLERANCE, PROBABILITY_SCALE};

use crate::question::{Caution, Question, Shape};

/// Why windows could not be laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WindowError {
    /// A window of no tokens, or an overlap that leaves no step.
    Shape,
    /// More windows than the bound: the content is refused whole.
    TooMany,
    /// A call whose fixed tokens fill or pass the model's context: no
    /// position is left for content, and the call is refused, never cut.
    Context,
}

impl WindowError {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            WindowError::Shape => "redeye-model-window-shape",
            WindowError::TooMany => "redeye-model-window-too-many",
            WindowError::Context => "redeye-model-window-context",
        }
    }
}

/// The token ranges `tokens` of content are read in: each at most `window`
/// long, each sharing at least `overlap` tokens with the one before it, and
/// together covering every token. Content that fits is one range. The last
/// range ends at the content's end and is a full window, so a tail is read
/// with as much before it as any other part.
///
/// # Errors
///
/// [`WindowError::Shape`] for a window of no tokens or an overlap of the
/// whole window; [`WindowError::TooMany`] past [`WINDOWS_MAX`] windows.
pub fn windows(
    tokens: usize,
    window: usize,
    overlap: usize,
) -> Result<Vec<Range<usize>>, WindowError> {
    if window == 0 || overlap >= window {
        return Err(WindowError::Shape);
    }
    if tokens <= window {
        return Ok(alloc::vec![0..tokens]);
    }
    let step = window.saturating_sub(overlap);
    let last = tokens.saturating_sub(window);
    let mut ranges = Vec::new();
    let mut start = 0usize;
    while start < last {
        if ranges.len() >= WINDOWS_MAX.saturating_sub(1) {
            return Err(WindowError::TooMany);
        }
        ranges.push(start..start.saturating_add(window));
        start = start.saturating_add(step);
    }
    ranges.push(last..tokens);
    Ok(ranges)
}

/// The content tokens one pass can read: the model's context less the
/// tokens the call holds besides its content.
///
/// `context` is the number of positions the engine runs the backbone at.
/// `fixed` is the token count of every piece of the call but the content, as
/// the engine's tokenizer counted it, or
/// [`Compiled::fixed_ceiling`](crate::layout::Compiled::fixed_ceiling) where
/// it has not counted.
///
/// # Errors
///
/// [`WindowError::Context`] for a call whose fixed tokens fill or pass the
/// context.
pub const fn content_window(context: usize, fixed: usize) -> Result<usize, WindowError> {
    match context.checked_sub(fixed) {
        Some(room) if room > 0 => Ok(room),
        _ => Err(WindowError::Context),
    }
}

/// The token ranges one call's content is read in, each sized to fit the
/// model's context beside the call's fixed tokens: [`windows`] over
/// [`content_window`]. Every range and the fixed tokens together are at most
/// `context`, the ranges cover every one of the content's `tokens`, and
/// neighbours share at least `overlap`. A call that cannot be laid out so is
/// refused. Nothing is cut.
///
/// An engine gets its windows from here and from nowhere else (this
/// module's own notes say what each count must be).
///
/// # Errors
///
/// [`WindowError::Context`] where the fixed tokens leave the content no
/// room; [`WindowError::Shape`] where the room is no larger than the
/// overlap; [`WindowError::TooMany`] where the content needs more than
/// [`WINDOWS_MAX`] windows of that room.
pub fn plan(
    context: usize,
    fixed: usize,
    tokens: usize,
    overlap: usize,
) -> Result<Vec<Range<usize>>, WindowError> {
    windows(tokens, content_window(context, fixed)?, overlap)
}

/// Why windows' answers could not be joined.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum JoinError {
    /// No window.
    Windows,
    /// An answer with another number of probabilities than its question, a
    /// probability past one, or a `score` or `choice` answer whose
    /// probabilities sum to more than [`NORMALIZATION_TOLERANCE`] from one.
    Shape,
}

impl JoinError {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            JoinError::Windows => "redeye-model-join-windows",
            JoinError::Shape => "redeye-model-join-shape",
        }
    }
}

/// The running totals of the largest per-level totals over every window,
/// read from the cautious end, turned back into one probability per level.
/// `levels` yields each window's probabilities from its cautious end.
fn cautious_levels(count: usize, windows: &[Vec<u32>], reversed: bool) -> Vec<u32> {
    let mut worst = alloc::vec![0u64; count];
    for answer in windows {
        let mut total = 0u64;
        let ordered: Vec<u32> = if reversed {
            answer.iter().rev().copied().collect()
        } else {
            answer.clone()
        };
        for (slot, value) in worst.iter_mut().zip(ordered) {
            total = total.saturating_add(u64::from(value));
            *slot = (*slot).max(total.min(u64::from(PROBABILITY_SCALE)));
        }
    }
    // Every level is somewhere: the last running total is one whatever the
    // windows' rounding left it at.
    if let Some(end) = worst.last_mut() {
        *end = u64::from(PROBABILITY_SCALE);
    }
    let mut before = 0u64;
    let mut joined: Vec<u32> = worst
        .into_iter()
        .map(|total| {
            let share = total.saturating_sub(before);
            before = before.max(total);
            u32::try_from(share).unwrap_or(PROBABILITY_SCALE)
        })
        .collect();
    if reversed {
        joined.reverse();
    }
    joined
}

fn mean(count: usize, windows: &[Vec<u32>]) -> Vec<u32> {
    let divisor = u64::try_from(windows.len()).unwrap_or(u64::MAX);
    let mut joined: Vec<u32> = (0..count)
        .map(|position| {
            let total = windows
                .iter()
                .filter_map(|answer| answer.get(position))
                .fold(0u64, |total, value| total.saturating_add(u64::from(*value)));
            u32::try_from(total.checked_div(divisor).unwrap_or(0)).unwrap_or(PROBABILITY_SCALE)
        })
        .collect();
    // Rounding down leaves a little under one; distribute the shortfall
    // without breaking exact ties in favor of the last option. Only a
    // shortfall is made up: windows may each sum up to the tolerance over
    // one, and so may their mean. The answer sums to one within the
    // tolerance.
    let sum = joined
        .iter()
        .fold(0u32, |sum, value| sum.saturating_add(*value));
    let short = PROBABILITY_SCALE.saturating_sub(sum);
    if short > 0
        && let Some(&max_val) = joined.iter().max()
    {
        let tied_count = joined.iter().filter(|&&value| value == max_val).count();
        if tied_count == 1 {
            if let Some(largest) = joined.iter_mut().find(|value| **value == max_val) {
                *largest = largest.saturating_add(short).min(PROBABILITY_SCALE);
            }
        } else if let Ok(ties) = u32::try_from(tied_count)
            && let Some(each) = short.checked_div(ties)
            && each > 0
        {
            for value in &mut joined {
                if *value == max_val {
                    *value = value.saturating_add(each).min(PROBABILITY_SCALE);
                }
            }
        }
    }
    joined
}

/// Whether `answer`'s probabilities sum to one within
/// [`NORMALIZATION_TOLERANCE`]: the comparison the lowering makes for a
/// trust answer that was never joined.
fn sums_to_one(answer: &[u32]) -> bool {
    let sum = answer
        .iter()
        .fold(0u64, |sum, value| sum.saturating_add(u64::from(*value)));
    sum.abs_diff(u64::from(PROBABILITY_SCALE)) <= u64::from(NORMALIZATION_TOLERANCE)
}

/// One answer for `question` from its answer in each window.
///
/// * `noul` and `set`: each probability's largest value over the windows
///   where higher is cautious, its smallest where lower is.
/// * `score`: the levels' running totals are taken from the cautious end and
///   the largest total at each level kept, so the joined answer leans as far
///   toward caution as its most cautious window at every level.
/// * `choice`: the mean. A `choice` has no cautious side, so nothing that
///   restricts may be read from one.
///
/// A `score` or a `choice` answer is one distribution over its alternatives,
/// so every window's must sum to one within [`NORMALIZATION_TOLERANCE`]. One
/// that does not is malformed and refuses the whole join: a `score` join
/// gives what its windows leave short of one to its last level, and without
/// this check all-zero trust windows would join to the most trusted rank. A
/// `noul`'s and a `set`'s probabilities are independent and are not summed.
///
/// # Errors
///
/// [`JoinError::Windows`] for no window; [`JoinError::Shape`] for an answer
/// of another length than the question's, a probability past one, or a
/// `score` or `choice` window that does not sum to one.
pub fn join(question: &Question, windows: &[Vec<u32>]) -> Result<Vec<u32>, JoinError> {
    if windows.is_empty() {
        return Err(JoinError::Windows);
    }
    let count = question.probabilities();
    if windows.iter().any(|answer| {
        answer.len() != count || answer.iter().any(|value| *value > PROBABILITY_SCALE)
    }) {
        return Err(JoinError::Shape);
    }
    if matches!(question.shape, Shape::Score | Shape::Choice)
        && !windows.iter().all(|answer| sums_to_one(answer))
    {
        return Err(JoinError::Shape);
    }
    let high = question.caution == Some(Caution::High);
    Ok(match question.shape {
        Shape::Choice => mean(count, windows),
        Shape::Score => cautious_levels(count, windows, high),
        Shape::Noul | Shape::Set => (0..count)
            .map(|position| {
                let values = windows.iter().filter_map(|answer| answer.get(position));
                let joined = if high { values.max() } else { values.min() };
                joined.copied().unwrap_or(0)
            })
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use alloc::vec;
    use redeye_core::bounds::{NORMALIZATION_TOLERANCE, PROBABILITY_SCALE};
    use redeye_core::name::Name;

    use super::{join, sums_to_one};
    use crate::question::{Alternative, Question, Shape};

    fn choice_question(names: &[&str]) -> Question {
        Question {
            id: Name::new("route").unwrap_or_else(|_| unreachable!()),
            shape: Shape::Choice,
            caution: None,
            instructions: String::new(),
            alternatives: names
                .iter()
                .map(|n| Alternative {
                    id: Name::new(n).unwrap_or_else(|_| unreachable!()),
                    description: String::new(),
                })
                .collect(),
        }
    }

    #[test]
    fn choice_mean_preserves_exact_ties_without_favoring_last_option() {
        let q3 = choice_question(&["a", "b", "c"]);
        // Exact 3-way tie with 1-ppm shortfall must NOT flip the last option to 333_334.
        let joined3 = join(
            &q3,
            &[
                vec![333_333, 333_333, 333_333],
                vec![333_333, 333_333, 333_333],
            ],
        );
        assert_eq!(joined3, Ok(vec![333_333, 333_333, 333_333]));
        if let Ok(ref probs) = joined3 {
            assert!(sums_to_one(probs));
        }

        // Exact 2-way tie with 2-ppm shortfall distributes 1 ppm equally to both tied options.
        let q2 = choice_question(&["a", "b"]);
        let joined2 = join(&q2, &[vec![500_000, 499_999], vec![499_999, 500_000]]);
        assert_eq!(joined2, Ok(vec![500_000, 500_000]));

        // Exact 2-way tie with odd shortfall at tolerance boundary stays symmetric and within tolerance.
        let low = (PROBABILITY_SCALE >> 1).saturating_sub(NORMALIZATION_TOLERANCE >> 1);
        let joined_odd = join(&q2, &[vec![low, low + 1], vec![low + 1, low]]);
        assert!(joined_odd.is_ok());
        if let Ok(ref probs) = joined_odd {
            assert_eq!(probs.first(), probs.get(1));
            assert!(sums_to_one(probs));
        }

        // Strict unique maximum still absorbs the rounding shortfall.
        let joined_unique = join(&q2, &[vec![600_000, 399_999], vec![600_000, 399_999]]);
        assert_eq!(joined_unique, Ok(vec![600_001, 399_999]));
    }
}
