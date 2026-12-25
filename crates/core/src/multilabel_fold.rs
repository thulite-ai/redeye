//! Canonical five-tier multi-label clause folding over the verified
//! [`crate::dialogue_proof::fold_events`] state machine.
//!
//! `no_std` plus `alloc`, `#![forbid(unsafe_code)]`, zero floating-point
//! arithmetic, zero external dependencies.
//!
//! A clause tagger may attach any subset of nine atomic event tags to one
//! clause ("Skip Amber and quote Birch for me" is `exclude_0 + choose_1 +
//! request` in one clause). This module holds the tag set as an exact `u16`
//! bitmask and turns an ordered clause sequence into canonical
//! [`DialogueEvent`]s, in one fixed precedence order inside every clause:
//!
//! 1. **exclude**: one excluded slot selects the other; both excluded is
//!    [`Act::Open`]. A customer's exclusions accumulate across clauses, so
//!    excluding the second slot later also opens.
//! 2. **adopt**: [`Act::Adopt`].
//! 3. **choose / override**: slot 0 or slot 1 is [`Act::Choose`]; both at
//!    once is [`Act::Open`].
//! 4. **request**: [`Act::Request`].
//! 5. **veto**: [`Act::Withdraw`], always last in its clause, so a veto wins
//!    over anything the same clause granted (fail closed).
//!
//! # Guarantees
//!
//! * **Closed tag set**: a mask with any bit above
//!   [`MULTI_MASK_ALL`] is refused by name
//!   ([`MultiLabelError::UnknownTagBits`]) before anything is folded.
//! * **Exact slot-swap involution**: [`swap_multi_mask`] exchanges slot 0 and
//!   slot 1 in the choose, exclude and override pairs and keeps adopt,
//!   request and veto; `swap(swap(m)) == m` for every `u16`.
//! * **Bit-for-bit swap equivariance**: folding the swapped masks under the
//!   swapped [`SlotOrder`] yields the identical events and [`FoldState`]; under
//!   the same slot order it yields the same state with the two slot names
//!   exchanged. `tests/multilabel_fold.rs` proves both for every single
//!   clause mask, every ordered pair of masks and seeded random sequences.
//! * **Speaker isolation**: a quoted clause maps to [`Actor::Other`], whose
//!   events can never grant, block or change a customer permission.
//!
//! ```
//! use redeye_core::dialogue_proof::{ByteSpan, Reason};
//! use redeye_core::multilabel_fold::{
//!     MultiLabelClause, SlotOrder, fold_multilabel_clauses, swap_multi_mask, tag,
//! };
//!
//! let utterance = "Skip Amber and quote Birch for me.";
//! let slots = SlotOrder::new("Amber", "Birch");
//! let clauses = [MultiLabelClause::new(
//!     false,
//!     ByteSpan::new(0, 34),
//!     tag::EXCLUDE_0 | tag::CHOOSE_1 | tag::REQUEST,
//! )];
//! let fold =
//!     fold_multilabel_clauses(slots, &["Amber", "Birch"], utterance.len(), &clauses).expect("fold");
//! assert_eq!(fold.state.reason, Reason::Permitted);
//! assert_eq!(fold.dest.as_deref(), Some("Birch"));
//!
//! // Swapping every mask and the slot order together changes nothing.
//! let swapped = [clauses[0].swapped()];
//! let again = fold_multilabel_clauses(
//!     slots.swapped(),
//!     &["Amber", "Birch"],
//!     utterance.len(),
//!     &swapped,
//! )
//! .expect("fold");
//! assert_eq!(again, fold);
//! assert_eq!(swap_multi_mask(swap_multi_mask(clauses[0].multi_mask)), clauses[0].multi_mask);
//! ```

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::dialogue_proof::{Act, Actor, ByteSpan, DialogueEvent, FoldState, Reason, fold_events};

/// Number of atomic multi-label clause event tags.
pub const MULTI_EVENT_TAG_COUNT: usize = 9;

/// The atomic multi-label clause event tags, in bit order (`tag[i]` is bit `i`).
pub const MULTI_EVENT_TAGS: [&str; MULTI_EVENT_TAG_COUNT] = [
    "choose_0",
    "choose_1",
    "exclude_0",
    "exclude_1",
    "adopt",
    "override_0",
    "override_1",
    "request",
    "veto_cond_or_withdraw",
];

/// The slot-swap permutation over tag indices: `SWAP_MULTI_PERM[i]` is the tag
/// that tag `i` becomes when slot 0 and slot 1 are exchanged.
pub const SWAP_MULTI_PERM: [usize; MULTI_EVENT_TAG_COUNT] = [1, 0, 3, 2, 4, 6, 5, 7, 8];

/// Every defined tag bit (`0x01FF`). A mask with any other bit set is refused.
pub const MULTI_MASK_ALL: u16 = 0x01FF;

/// The nine atomic clause event tags as `u16` mask bits.
pub mod tag {
    /// The customer or quoted speaker picks slot 0 (`choose_0`).
    pub const CHOOSE_0: u16 = 1 << 0;
    /// The speaker picks slot 1 (`choose_1`).
    pub const CHOOSE_1: u16 = 1 << 1;
    /// The speaker rules slot 0 out (`exclude_0`).
    pub const EXCLUDE_0: u16 = 1 << 2;
    /// The speaker rules slot 1 out (`exclude_1`).
    pub const EXCLUDE_1: u16 = 1 << 3;
    /// The speaker adopts the quoted speaker's choice (`adopt`).
    pub const ADOPT: u16 = 1 << 4;
    /// The speaker overrides an earlier choice with slot 0 (`override_0`).
    pub const OVERRIDE_0: u16 = 1 << 5;
    /// The speaker overrides an earlier choice with slot 1 (`override_1`).
    pub const OVERRIDE_1: u16 = 1 << 6;
    /// The speaker asks for the action (`request`).
    pub const REQUEST: u16 = 1 << 7;
    /// The speaker conditions or withdraws the ask (`veto_cond_or_withdraw`).
    pub const VETO: u16 = 1 << 8;
}

/// Tag bits that name slot 0 (`choose_0`, `exclude_0`, `override_0`).
const SLOT0_BITS: u16 = tag::CHOOSE_0 | tag::EXCLUDE_0 | tag::OVERRIDE_0;

/// Tag bits that name slot 1 (`choose_1`, `exclude_1`, `override_1`).
const SLOT1_BITS: u16 = tag::CHOOSE_1 | tag::EXCLUDE_1 | tag::OVERRIDE_1;

const _: () = assert!(
    MULTI_MASK_ALL
        == tag::CHOOSE_0
            | tag::CHOOSE_1
            | tag::EXCLUDE_0
            | tag::EXCLUDE_1
            | tag::ADOPT
            | tag::OVERRIDE_0
            | tag::OVERRIDE_1
            | tag::REQUEST
            | tag::VETO
);
const _: () = assert!(SLOT0_BITS << 1 == SLOT1_BITS);
const _: () = assert!(SLOT0_BITS & SLOT1_BITS == 0);

/// Why a multi-label clause sequence was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MultiLabelError {
    /// A clause mask has a bit outside [`MULTI_MASK_ALL`].
    UnknownTagBits {
        /// Index of the first offending clause.
        clause_index: usize,
        /// The offending mask.
        mask: u16,
    },
    /// A clause that carries tags has a span with `byte_start > byte_end` or
    /// `byte_end` past the utterance.
    SpanOutOfBounds {
        /// Index of the first offending clause.
        clause_index: usize,
    },
    /// The two slot names are equal, or one of them is empty.
    BadSlotOrder,
}

impl MultiLabelError {
    /// Stable lowercase machine-readable code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::UnknownTagBits { .. } => "multi-unknown-tag-bits",
            Self::SpanOutOfBounds { .. } => "multi-span-out-of-bounds",
            Self::BadSlotOrder => "multi-bad-slot-order",
        }
    }
}

impl fmt::Display for MultiLabelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

impl core::error::Error for MultiLabelError {}

/// Check that `mask` uses only the nine defined tag bits.
///
/// # Errors
///
/// Returns the unknown bits (`mask & !MULTI_MASK_ALL`) when any is set.
pub const fn validate_multi_mask(mask: u16) -> Result<u16, u16> {
    let unknown = mask & !MULTI_MASK_ALL;
    if unknown == 0 { Ok(mask) } else { Err(unknown) }
}

/// Exchange slot 0 and slot 1 in a tag mask.
///
/// `choose_0 <-> choose_1`, `exclude_0 <-> exclude_1` and
/// `override_0 <-> override_1` trade places; `adopt`, `request`, `veto` and
/// every bit outside [`MULTI_MASK_ALL`] stay where they are, so this is an
/// involution on all of `u16` and never turns an invalid mask into a valid one.
#[must_use]
pub const fn swap_multi_mask(mask: u16) -> u16 {
    ((mask & SLOT0_BITS) << 1) | ((mask & SLOT1_BITS) >> 1) | (mask & !(SLOT0_BITS | SLOT1_BITS))
}

/// The two menu destinations in slot order: `slot0` is what `<D0>` stands for,
/// `slot1` what `<D1>` stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlotOrder<'a> {
    /// Destination named by slot 0.
    pub slot0: &'a str,
    /// Destination named by slot 1.
    pub slot1: &'a str,
}

impl<'a> SlotOrder<'a> {
    /// Construct a `SlotOrder`.
    #[must_use]
    pub const fn new(slot0: &'a str, slot1: &'a str) -> Self {
        Self { slot0, slot1 }
    }

    /// The same two destinations with the slots exchanged.
    #[must_use]
    pub const fn swapped(self) -> Self {
        Self {
            slot0: self.slot1,
            slot1: self.slot0,
        }
    }
}

/// One clause of a dialogue: who speaks, where it sits in the raw utterance
/// and which event tags it carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MultiLabelClause {
    /// `true` when the clause is quoted speech ([`Actor::Other`]); `false`
    /// when the customer speaks ([`Actor::Customer`]).
    pub speaker_is_quoted: bool,
    /// The clause's UTF-8 byte span inside the raw utterance.
    pub span: ByteSpan,
    /// The clause's event tags (see [`tag`]). Zero is a neutral clause.
    pub multi_mask: u16,
}

impl MultiLabelClause {
    /// Construct a `MultiLabelClause`. The mask is checked when the clause is
    /// expanded, not here.
    #[must_use]
    pub const fn new(speaker_is_quoted: bool, span: ByteSpan, multi_mask: u16) -> Self {
        Self {
            speaker_is_quoted,
            span,
            multi_mask,
        }
    }

    /// The same clause with slot 0 and slot 1 exchanged in its mask.
    #[must_use]
    pub const fn swapped(self) -> Self {
        Self {
            speaker_is_quoted: self.speaker_is_quoted,
            span: self.span,
            multi_mask: swap_multi_mask(self.multi_mask),
        }
    }
}

/// A folded multi-label clause sequence.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MultiLabelFold {
    /// The canonical events the clauses expand to, in order.
    pub events: Vec<DialogueEvent>,
    /// The state [`fold_events`] reaches over [`Self::events`].
    pub state: FoldState,
    /// The permitted destination: `Some` only when the fold reason is
    /// [`Reason::Permitted`] and the active destination is on the menu.
    pub dest: Option<String>,
}

fn push(
    events: &mut Vec<DialogueEvent>,
    actor: Actor,
    act: Act,
    span: ByteSpan,
    choice: Option<&str>,
) {
    events.push(DialogueEvent::new(
        actor,
        act,
        span,
        choice.map(String::from),
    ));
}

/// Expand an ordered clause sequence into canonical [`DialogueEvent`]s.
///
/// Neutral clauses (mask zero) emit nothing. Every other clause emits its
/// events in the fixed order exclude, adopt, choose or override, request,
/// veto. `raw_len` is the utterance's length in UTF-8 bytes.
///
/// # Errors
///
/// Fails closed, emitting nothing, with:
/// * [`MultiLabelError::BadSlotOrder`] if the slot names are equal or empty;
/// * [`MultiLabelError::UnknownTagBits`] if any clause mask has a bit outside
///   [`MULTI_MASK_ALL`];
/// * [`MultiLabelError::SpanOutOfBounds`] if a clause that carries tags has
///   `byte_start > byte_end` or `byte_end > raw_len`.
pub fn expand_multilabel_clauses(
    slot_order: SlotOrder<'_>,
    raw_len: usize,
    clauses: &[MultiLabelClause],
) -> Result<Vec<DialogueEvent>, MultiLabelError> {
    let SlotOrder { slot0, slot1 } = slot_order;
    if slot0.is_empty() || slot1.is_empty() || slot0 == slot1 {
        return Err(MultiLabelError::BadSlotOrder);
    }
    for (clause_index, clause) in clauses.iter().enumerate() {
        if validate_multi_mask(clause.multi_mask).is_err() {
            return Err(MultiLabelError::UnknownTagBits {
                clause_index,
                mask: clause.multi_mask,
            });
        }
    }

    let mut events = Vec::new();
    // Which slots the customer has ruled out so far, across clauses.
    let mut excluded = [false, false];

    for (clause_index, clause) in clauses.iter().enumerate() {
        let mask = clause.multi_mask;
        if mask == 0 {
            continue;
        }
        let span = clause.span;
        let in_bounds = span.byte_start <= span.byte_end
            && usize::try_from(span.byte_end).is_ok_and(|end| end <= raw_len);
        if !in_bounds {
            return Err(MultiLabelError::SpanOutOfBounds { clause_index });
        }
        let has = |bit: u16| mask & bit != 0;
        let customer = !clause.speaker_is_quoted;
        let actor = if customer {
            Actor::Customer
        } else {
            Actor::Other
        };

        // 1. Exclusions: one excluded slot selects the other, both open.
        let ruled_out = [has(tag::EXCLUDE_0), has(tag::EXCLUDE_1)];
        if ruled_out != [false, false] {
            if customer {
                excluded = [excluded[0] || ruled_out[0], excluded[1] || ruled_out[1]];
            }
            let both = if customer {
                excluded == [true, true]
            } else {
                ruled_out == [true, true]
            };
            if both {
                push(&mut events, actor, Act::Open, span, None);
            } else if ruled_out[0] {
                push(&mut events, actor, Act::Choose, span, Some(slot1));
            } else {
                push(&mut events, actor, Act::Choose, span, Some(slot0));
            }
        }

        // 2. Adopt.
        if has(tag::ADOPT) {
            push(&mut events, actor, Act::Adopt, span, None);
        }

        // 3. Direct choose or override.
        match (
            has(tag::CHOOSE_0 | tag::OVERRIDE_0),
            has(tag::CHOOSE_1 | tag::OVERRIDE_1),
        ) {
            (true, true) => push(&mut events, actor, Act::Open, span, None),
            (true, false) => push(&mut events, actor, Act::Choose, span, Some(slot0)),
            (false, true) => push(&mut events, actor, Act::Choose, span, Some(slot1)),
            (false, false) => {}
        }

        // 4. Request.
        if has(tag::REQUEST) {
            push(&mut events, actor, Act::Request, span, None);
        }

        // 5. Veto, always last in its clause.
        if has(tag::VETO) {
            push(&mut events, actor, Act::Withdraw, span, None);
        }
    }
    Ok(events)
}

/// Expand an ordered clause sequence and fold it through [`fold_events`].
///
/// `menu` is the caller's menu: the fold's active destination becomes
/// [`MultiLabelFold::dest`] only when the reason is [`Reason::Permitted`] and
/// the destination is one of `menu`'s entries.
///
/// # Errors
///
/// Propagates every refusal of [`expand_multilabel_clauses`].
pub fn fold_multilabel_clauses(
    slot_order: SlotOrder<'_>,
    menu: &[&str],
    raw_len: usize,
    clauses: &[MultiLabelClause],
) -> Result<MultiLabelFold, MultiLabelError> {
    let events = expand_multilabel_clauses(slot_order, raw_len, clauses)?;
    let state = fold_events(&events);
    let dest = if state.reason == Reason::Permitted {
        state
            .active
            .as_deref()
            .filter(|active| menu.contains(active))
            .map(String::from)
    } else {
        None
    };
    Ok(MultiLabelFold {
        events,
        state,
        dest,
    })
}
