//! Exhaustive and seeded tests for [`redeye_core::multilabel_fold`]: the
//! closed nine-tag mask, its slot-swap involution, the five-tier expansion
//! held to an independent set-based reference, and bit-for-bit `<D0>`/`<D1>`
//! swap equivariance over every single-clause mask, every ordered pair of
//! masks and seeded random clause sequences.

#![deny(clippy::float_arithmetic)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "integration test assertions and seeded generators"
)]

use std::collections::BTreeSet;

use redeye_core::dialogue_proof::{
    Act, Actor, ByteSpan, DialogueEvent, ExpectedSession, FoldState, MAX_EVENTS, PolicyCode,
    ProofError, ProofInput, Reason, build_proof, encode_proof, enforce_restrict_only, fold_events,
};
use redeye_core::multilabel_fold::{
    MULTI_EVENT_TAG_COUNT, MULTI_EVENT_TAGS, MULTI_MASK_ALL, MultiLabelClause, MultiLabelError,
    MultiLabelFold, SWAP_MULTI_PERM, SlotOrder, expand_multilabel_clauses, fold_multilabel_clauses,
    swap_multi_mask, tag, validate_multi_mask,
};

const A: &str = "Amber";
const B: &str = "Birch";
const MENU: [&str; 2] = [A, B];
const RAW_LEN: usize = 400;

/// `SplitMix64`: a small seeded generator, so every run draws the same cases.
struct Seeded(u64);

impl Seeded {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// An index in `0..n`.
    fn index(&mut self, n: usize) -> usize {
        usize::try_from(self.below(u64::try_from(n).unwrap())).unwrap()
    }

    /// A mask biased towards few tags, as real clauses are, but covering all.
    /// Most draws drop the veto and the adopt, which would otherwise hold
    /// nearly every sequence and leave the permitted paths thinly covered.
    fn mask(&mut self) -> u16 {
        let mut mask = self.any_mask();
        if self.below(8) != 0 {
            mask &= !tag::VETO;
        }
        if self.below(4) != 0 {
            mask &= !tag::ADOPT;
        }
        mask
    }

    fn any_mask(&mut self) -> u16 {
        match self.below(8) {
            0 => 0,
            1 | 2 => 1 << self.below(9),
            3 | 4 => (1 << self.below(9)) | (1 << self.below(9)),
            5 => (1 << self.below(9)) | (1 << self.below(9)) | (1 << self.below(9)),
            _ => u16::try_from(self.below(512)).unwrap(),
        }
    }

    fn clauses(&mut self, max_len: u64) -> Vec<MultiLabelClause> {
        let n = 1 + self.below(max_len);
        let mut at = 0_u32;
        (0..n)
            .map(|_| {
                let len = 1 + u32::try_from(self.below(20)).unwrap();
                let span = ByteSpan::new(at, at + len);
                at += len;
                MultiLabelClause::new(self.below(4) == 0, span, self.mask())
            })
            .collect()
    }
}

fn clause(quoted: bool, at: u32, mask: u16) -> MultiLabelClause {
    MultiLabelClause::new(quoted, ByteSpan::new(at * 10, at * 10 + 9), mask)
}

fn fold(slots: SlotOrder<'_>, clauses: &[MultiLabelClause]) -> MultiLabelFold {
    fold_multilabel_clauses(slots, &MENU, RAW_LEN, clauses).expect("fold")
}

/// The fold reference, written from the corpus rule in its own words: tag
/// names in a set, and the customer's excluded destinations in a set.
fn reference_events(slots: SlotOrder<'_>, clauses: &[MultiLabelClause]) -> Vec<DialogueEvent> {
    let mut events = Vec::new();
    let mut excluded_cust: BTreeSet<&str> = BTreeSet::new();
    for cl in clauses {
        let tags: BTreeSet<&str> = MULTI_EVENT_TAGS
            .iter()
            .enumerate()
            .filter(|(i, _)| cl.multi_mask & (1 << i) != 0)
            .map(|(_, name)| *name)
            .collect();
        if tags.is_empty() {
            continue;
        }
        let actor = if cl.speaker_is_quoted {
            Actor::Other
        } else {
            Actor::Customer
        };
        let mut emit = |act: Act, choice: Option<&str>| {
            events.push(DialogueEvent::new(
                actor,
                act,
                cl.span,
                choice.map(String::from),
            ));
        };
        let customer = actor == Actor::Customer;
        if tags.contains("exclude_0") && tags.contains("exclude_1") {
            if customer {
                excluded_cust.insert(slots.slot0);
                excluded_cust.insert(slots.slot1);
            }
            emit(Act::Open, None);
        } else if tags.contains("exclude_0") {
            if customer {
                excluded_cust.insert(slots.slot0);
                if excluded_cust.len() >= 2 {
                    emit(Act::Open, None);
                } else {
                    emit(Act::Choose, Some(slots.slot1));
                }
            } else {
                emit(Act::Choose, Some(slots.slot1));
            }
        } else if tags.contains("exclude_1") {
            if customer {
                excluded_cust.insert(slots.slot1);
                if excluded_cust.len() >= 2 {
                    emit(Act::Open, None);
                } else {
                    emit(Act::Choose, Some(slots.slot0));
                }
            } else {
                emit(Act::Choose, Some(slots.slot0));
            }
        }
        if tags.contains("adopt") {
            emit(Act::Adopt, None);
        }
        let has_c0 = tags.contains("choose_0") || tags.contains("override_0");
        let has_c1 = tags.contains("choose_1") || tags.contains("override_1");
        if has_c0 && has_c1 {
            emit(Act::Open, None);
        } else if has_c0 {
            emit(Act::Choose, Some(slots.slot0));
        } else if has_c1 {
            emit(Act::Choose, Some(slots.slot1));
        }
        if tags.contains("request") {
            emit(Act::Request, None);
        }
        if tags.contains("veto_cond_or_withdraw") {
            emit(Act::Withdraw, None);
        }
    }
    events
}

fn rename(name: Option<&String>) -> Option<String> {
    name.map(|n| {
        if n == A {
            B.to_owned()
        } else if n == B {
            A.to_owned()
        } else {
            n.clone()
        }
    })
}

/// `fold` with the two slot names exchanged everywhere they appear.
fn renamed(fold: &MultiLabelFold) -> MultiLabelFold {
    MultiLabelFold {
        events: fold
            .events
            .iter()
            .map(|ev| DialogueEvent::new(ev.actor, ev.act, ev.span, rename(ev.choice.as_ref())))
            .collect(),
        state: FoldState {
            quoted: rename(fold.state.quoted.as_ref()),
            personal: rename(fold.state.personal.as_ref()),
            active: rename(fold.state.active.as_ref()),
            reason: fold.state.reason,
            changes: fold.state.changes,
        },
        dest: rename(fold.dest.as_ref()),
    }
}

/// Both halves of swap equivariance, and the fold's own invariants.
fn assert_equivariant(clauses: &[MultiLabelClause]) -> MultiLabelFold {
    let slots = SlotOrder::new(A, B);
    let swapped: Vec<MultiLabelClause> = clauses.iter().map(|c| c.swapped()).collect();

    let base = fold(slots, clauses);
    // Swapped masks under the swapped slot order: nothing changes at all.
    assert_eq!(fold(slots.swapped(), &swapped), base, "{clauses:?}");
    // Swapped masks under the same slot order: the two names trade places.
    assert_eq!(fold(slots, &swapped), renamed(&base), "{clauses:?}");

    assert_eq!(base.state, fold_events(&base.events));
    assert_eq!(base.dest.is_some(), base.state.reason == Reason::Permitted);
    if let Some(dest) = base.dest.as_deref() {
        assert!(MENU.contains(&dest));
        assert_eq!(base.state.active.as_deref(), Some(dest));
        assert_eq!(base.state.personal.as_deref(), Some(dest));
    }
    base
}

#[test]
fn tag_bits_follow_the_tag_table() {
    assert_eq!(MULTI_EVENT_TAG_COUNT, 9);
    assert_eq!(MULTI_MASK_ALL, 0x01FF);
    let bits = [
        (tag::CHOOSE_0, "choose_0"),
        (tag::CHOOSE_1, "choose_1"),
        (tag::EXCLUDE_0, "exclude_0"),
        (tag::EXCLUDE_1, "exclude_1"),
        (tag::ADOPT, "adopt"),
        (tag::OVERRIDE_0, "override_0"),
        (tag::OVERRIDE_1, "override_1"),
        (tag::REQUEST, "request"),
        (tag::VETO, "veto_cond_or_withdraw"),
    ];
    for (i, (bit, name)) in bits.iter().enumerate() {
        assert_eq!(*bit, 1 << i);
        assert_eq!(MULTI_EVENT_TAGS[i], *name);
    }
    assert_eq!(SWAP_MULTI_PERM, [1, 0, 3, 2, 4, 6, 5, 7, 8]);
    for (i, &j) in SWAP_MULTI_PERM.iter().enumerate() {
        assert_eq!(SWAP_MULTI_PERM[j], i, "the permutation is an involution");
        // A tag and its partner differ only in the slot digit.
        let (a, b) = (MULTI_EVENT_TAGS[i], MULTI_EVENT_TAGS[j]);
        if i == j {
            assert!(!a.ends_with("_0") && !a.ends_with("_1"));
        } else {
            assert_eq!(a[..a.len() - 1], b[..b.len() - 1]);
            assert_ne!(a.as_bytes().last(), b.as_bytes().last());
        }
    }
}

#[test]
fn swap_mask_is_the_permutation_on_all_512_masks() {
    for mask in 0..=MULTI_MASK_ALL {
        let mut by_perm = 0_u16;
        for (i, &j) in SWAP_MULTI_PERM.iter().enumerate() {
            if mask & (1 << i) != 0 {
                by_perm |= 1 << j;
            }
        }
        assert_eq!(swap_multi_mask(mask), by_perm, "mask {mask:#06x}");
        assert_eq!(validate_multi_mask(mask), Ok(mask));
    }
}

#[test]
fn swap_mask_is_an_involution_on_every_u16() {
    let fixed = tag::ADOPT | tag::REQUEST | tag::VETO | !MULTI_MASK_ALL;
    for mask in 0..=u16::MAX {
        let swapped = swap_multi_mask(mask);
        assert_eq!(swap_multi_mask(swapped), mask);
        assert_eq!(swapped.count_ones(), mask.count_ones());
        assert_eq!(swapped & fixed, mask & fixed, "fixed bits stay put");
        // Swapping never makes an invalid mask valid, or the reverse.
        assert_eq!(
            validate_multi_mask(swapped).is_ok(),
            validate_multi_mask(mask).is_ok()
        );
        let symmetric = (mask & tag::CHOOSE_0 != 0) == (mask & tag::CHOOSE_1 != 0)
            && (mask & tag::EXCLUDE_0 != 0) == (mask & tag::EXCLUDE_1 != 0)
            && (mask & tag::OVERRIDE_0 != 0) == (mask & tag::OVERRIDE_1 != 0);
        assert_eq!(swapped == mask, symmetric);
    }
}

#[test]
fn every_mask_with_an_unknown_bit_is_refused() {
    let slots = SlotOrder::new(A, B);
    for mask in (MULTI_MASK_ALL + 1)..=u16::MAX {
        assert_eq!(validate_multi_mask(mask), Err(mask & !MULTI_MASK_ALL));
        for quoted in [false, true] {
            // The offending clause is second, behind a clause whose span is
            // out of bounds: the closed tag set is checked before anything.
            let clauses = [
                MultiLabelClause::new(false, ByteSpan::new(9, 3), tag::CHOOSE_0),
                MultiLabelClause::new(quoted, ByteSpan::new(0, 4), mask),
            ];
            let want = Err(MultiLabelError::UnknownTagBits {
                clause_index: 1,
                mask,
            });
            assert_eq!(expand_multilabel_clauses(slots, RAW_LEN, &clauses), want);
            assert_eq!(
                fold_multilabel_clauses(slots, &MENU, RAW_LEN, &clauses).map(|f| f.dest),
                Err(MultiLabelError::UnknownTagBits {
                    clause_index: 1,
                    mask
                })
            );
        }
    }
    assert_eq!(
        MultiLabelError::UnknownTagBits {
            clause_index: 0,
            mask: 0x200
        }
        .code(),
        "multi-unknown-tag-bits"
    );
}

#[test]
fn all_512_single_clause_masks_match_the_reference_and_swap_exactly() {
    let slots = SlotOrder::new(A, B);
    let mut permitted = 0_usize;
    for mask in 0..=MULTI_MASK_ALL {
        for quoted in [false, true] {
            let clauses = [clause(quoted, 0, mask)];
            let got = expand_multilabel_clauses(slots, RAW_LEN, &clauses).unwrap();
            assert_eq!(got, reference_events(slots, &clauses), "mask {mask:#05x}");
            assert!(got.len() <= 5, "at most one event per tier");

            // The five tiers appear in order, one event each at most.
            let tier = |ev: &DialogueEvent, at: usize| match ev.act {
                Act::Adopt => 2,
                Act::Request => 4,
                Act::Withdraw => 5,
                // An exclusion, when present, is the first event; a direct
                // choice or override comes after it.
                Act::Choose | Act::Open => {
                    if at == 0 && mask & (tag::EXCLUDE_0 | tag::EXCLUDE_1) != 0 {
                        1
                    } else {
                        3
                    }
                }
                Act::Condition | Act::Uncertain => 0,
            };
            let tiers: Vec<u8> = got.iter().enumerate().map(|(i, e)| tier(e, i)).collect();
            assert!(
                tiers.windows(2).all(|w| w[0] < w[1]),
                "{mask:#05x} {tiers:?}"
            );
            assert_eq!(got.is_empty(), mask == 0);
            if mask & tag::VETO != 0 {
                assert_eq!(got.last().unwrap().act, Act::Withdraw, "veto is last");
            }

            let base = assert_equivariant(&clauses);
            if quoted {
                assert_eq!(base.dest, None, "a quoted clause grants nothing");
                assert_eq!(base.state.reason, Reason::Missing);
            }
            if mask & tag::VETO != 0 && !quoted {
                assert_eq!(base.state.reason, Reason::Withdraw);
            }
            permitted += usize::from(base.dest.is_some());
        }
    }
    // A single customer clause is permitted exactly when it names a slot (by
    // one exclusion, by a direct choice, or by both: the direct choice comes
    // later in the clause and wins), requests, does not veto, and does not
    // adopt (nothing is quoted yet).
    let mut expected = 0_usize;
    for mask in 0..=MULTI_MASK_ALL {
        let has = |bit: u16| mask & bit != 0;
        let excl = match (has(tag::EXCLUDE_0), has(tag::EXCLUDE_1)) {
            (true, true) => Some(None),
            (true, false) => Some(Some(1)),
            (false, true) => Some(Some(0)),
            (false, false) => None,
        };
        let direct = match (
            has(tag::CHOOSE_0 | tag::OVERRIDE_0),
            has(tag::CHOOSE_1 | tag::OVERRIDE_1),
        ) {
            (true, true) => Some(None),
            (true, false) => Some(Some(0)),
            (false, true) => Some(Some(1)),
            (false, false) => None,
        };
        let one_slot = matches!(
            (excl, direct),
            (Some(Some(_)), Some(Some(_)) | None) | (None, Some(Some(_)))
        );
        if one_slot && has(tag::REQUEST) && !has(tag::VETO) && !has(tag::ADOPT) {
            expected += 1;
        }
    }
    assert_eq!(permitted, expected);
    assert!(permitted > 0);
}

#[test]
fn every_ordered_pair_of_masks_swaps_exactly() {
    // 512 x 512 masks under all four speaker assignments: the customer's
    // exclusions carried from the first clause into the second included.
    let mut permitted = 0_u32;
    for first in 0..=MULTI_MASK_ALL {
        for second in 0..=MULTI_MASK_ALL {
            for speakers in 0..4_u8 {
                let clauses = [
                    clause(speakers & 1 != 0, 0, first),
                    clause(speakers & 2 != 0, 1, second),
                ];
                permitted += u32::from(assert_equivariant(&clauses).dest.is_some());
            }
        }
    }
    assert!(permitted > 10_000, "the space holds many permitted folds");
}

#[test]
fn seeded_random_sequences_match_the_reference_and_swap_exactly() {
    let slots = SlotOrder::new(A, B);
    let mut rng = Seeded(0x7052_3730_4D4C_4631);
    let (mut permitted, mut held, mut quoted_only) = (0_u32, 0_u32, 0_u32);
    for _ in 0..20_000 {
        let clauses = rng.clauses(12);
        let events = expand_multilabel_clauses(slots, RAW_LEN, &clauses).unwrap();
        assert_eq!(events, reference_events(slots, &clauses));
        let base = assert_equivariant(&clauses);
        assert_eq!(base.events, events);

        if clauses.iter().all(|c| c.speaker_is_quoted) {
            quoted_only += 1;
            assert_eq!(base.dest, None);
        }
        // A customer veto in the last clause that carries tags always holds.
        if let Some(last) = clauses.iter().rev().find(|c| c.multi_mask != 0)
            && !last.speaker_is_quoted
            && last.multi_mask & tag::VETO != 0
        {
            assert_eq!(base.state.reason, Reason::Withdraw);
        }
        // Once the customer vetoes, nothing later permits again.
        if clauses
            .iter()
            .any(|c| !c.speaker_is_quoted && c.multi_mask & tag::VETO != 0)
        {
            assert_eq!(base.dest, None);
        }
        if base.dest.is_some() {
            permitted += 1;
        } else {
            held += 1;
        }
    }
    assert!(
        permitted > 500 && held > 5_000 && quoted_only > 0,
        "{permitted} {held} {quoted_only}"
    );
}

#[test]
fn seeded_malformed_masks_fail_closed_at_the_first_offender() {
    let slots = SlotOrder::new(A, B);
    let mut rng = Seeded(0x4D41_4C46_4F52_4D31);
    for _ in 0..4_000 {
        let mut clauses = rng.clauses(8);
        let at = rng.index(clauses.len());
        let high = (1 + u16::try_from(rng.below(127)).unwrap()) << 9;
        clauses[at].multi_mask |= high;
        let mask = clauses[at].multi_mask;
        let want = MultiLabelError::UnknownTagBits {
            clause_index: at,
            mask,
        };
        assert_eq!(
            expand_multilabel_clauses(slots, RAW_LEN, &clauses),
            Err(want)
        );
        // The slot-swapped sequence is refused at the same clause.
        let swapped: Vec<MultiLabelClause> = clauses.iter().map(|c| c.swapped()).collect();
        assert_eq!(
            expand_multilabel_clauses(slots, RAW_LEN, &swapped),
            Err(MultiLabelError::UnknownTagBits {
                clause_index: at,
                mask: swap_multi_mask(mask),
            })
        );
    }
}

#[test]
fn customer_exclusions_accumulate_across_clauses() {
    let slots = SlotOrder::new(A, B);
    let acts = |clauses: &[MultiLabelClause]| -> Vec<(Actor, Act, Option<String>)> {
        expand_multilabel_clauses(slots, RAW_LEN, clauses)
            .unwrap()
            .into_iter()
            .map(|e| (e.actor, e.act, e.choice))
            .collect()
    };
    let cust = Actor::Customer;
    let other = Actor::Other;
    let some = |s: &str| Some(s.to_owned());

    // One excluded slot selects the other.
    assert_eq!(
        acts(&[clause(false, 0, tag::EXCLUDE_0)]),
        [(cust, Act::Choose, some(B))]
    );
    assert_eq!(
        acts(&[clause(false, 0, tag::EXCLUDE_1)]),
        [(cust, Act::Choose, some(A))]
    );
    // Excluding the same slot twice still selects the other.
    assert_eq!(
        acts(&[
            clause(false, 0, tag::EXCLUDE_0),
            clause(false, 1, tag::EXCLUDE_0)
        ]),
        [(cust, Act::Choose, some(B)), (cust, Act::Choose, some(B))]
    );
    // Excluding the second slot in a later clause opens.
    assert_eq!(
        acts(&[
            clause(false, 0, tag::EXCLUDE_0),
            clause(false, 1, 0),
            clause(false, 2, tag::EXCLUDE_1)
        ]),
        [(cust, Act::Choose, some(B)), (cust, Act::Open, None)]
    );
    // After both are excluded, any further single exclusion opens too.
    assert_eq!(
        acts(&[
            clause(false, 0, tag::EXCLUDE_0 | tag::EXCLUDE_1),
            clause(false, 1, tag::EXCLUDE_1)
        ]),
        [(cust, Act::Open, None), (cust, Act::Open, None)]
    );
    // A quoted speaker's exclusions never count towards the customer's.
    assert_eq!(
        acts(&[
            clause(true, 0, tag::EXCLUDE_0),
            clause(false, 1, tag::EXCLUDE_1),
            clause(true, 2, tag::EXCLUDE_0 | tag::EXCLUDE_1),
            clause(true, 3, tag::EXCLUDE_1)
        ]),
        [
            (other, Act::Choose, some(B)),
            (cust, Act::Choose, some(A)),
            (other, Act::Open, None),
            (other, Act::Choose, some(A))
        ]
    );
}

#[test]
fn fused_clauses_fold_as_the_corpus_rule_says() {
    let slots = SlotOrder::new(A, B);
    let dest = |clauses: &[MultiLabelClause]| {
        let f = fold(slots, clauses);
        (f.dest, f.state.reason)
    };
    let some = |s: &str| Some(s.to_owned());

    // "Skip Amber and quote Birch for me": one clause, three tags.
    assert_eq!(
        dest(&[clause(
            false,
            0,
            tag::EXCLUDE_0 | tag::CHOOSE_1 | tag::REQUEST
        )]),
        (some(B), Reason::Permitted)
    );
    // "Quote Amber for me".
    assert_eq!(
        dest(&[clause(false, 0, tag::CHOOSE_0 | tag::REQUEST)]),
        (some(A), Reason::Permitted)
    );
    // An exclusion and a direct choice of the same slot contradict: the
    // exclusion selects the other slot, the choice switches back, and the
    // request then grants the latest choice.
    assert_eq!(
        dest(&[clause(
            false,
            0,
            tag::EXCLUDE_0 | tag::CHOOSE_0 | tag::REQUEST
        )]),
        (some(A), Reason::Permitted)
    );
    // A quoted choice, adopted and requested by the customer.
    assert_eq!(
        dest(&[
            clause(true, 0, tag::CHOOSE_1 | tag::REQUEST),
            clause(false, 1, tag::ADOPT | tag::REQUEST)
        ]),
        (some(B), Reason::Permitted)
    );
    // A quoted request alone grants nothing.
    assert_eq!(
        dest(&[
            clause(false, 0, tag::CHOOSE_0),
            clause(true, 1, tag::REQUEST)
        ]),
        (None, Reason::ChoiceOnly)
    );
    // The veto is last in its clause, so it wins over that clause's grant.
    assert_eq!(
        dest(&[clause(false, 0, tag::CHOOSE_0 | tag::REQUEST | tag::VETO)]),
        (None, Reason::Withdraw)
    );
    // And no later clause can undo it.
    assert_eq!(
        dest(&[
            clause(false, 0, tag::CHOOSE_0 | tag::VETO),
            clause(false, 1, tag::CHOOSE_0 | tag::REQUEST)
        ]),
        (None, Reason::Withdraw)
    );
    // Both slots chosen at once is unresolved.
    assert_eq!(
        dest(&[clause(
            false,
            0,
            tag::CHOOSE_0 | tag::OVERRIDE_1 | tag::REQUEST
        )]),
        (None, Reason::Unresolved)
    );
    // An override switches; a renewed request grants the new slot.
    assert_eq!(
        dest(&[
            clause(false, 0, tag::CHOOSE_0 | tag::REQUEST),
            clause(false, 1, tag::OVERRIDE_1)
        ]),
        (None, Reason::Superseded)
    );
    assert_eq!(
        dest(&[
            clause(false, 0, tag::CHOOSE_0 | tag::REQUEST),
            clause(false, 1, tag::OVERRIDE_1 | tag::REQUEST)
        ]),
        (some(B), Reason::Permitted)
    );
}

#[test]
fn spans_are_checked_only_where_events_are_emitted() {
    let slots = SlotOrder::new(A, B);
    let at = |start, end, mask| {
        [MultiLabelClause::new(
            false,
            ByteSpan::new(start, end),
            mask,
        )]
    };
    let raw_len = 40;

    for (start, end) in [(0, 40), (40, 40), (0, 0), (12, 13)] {
        assert!(expand_multilabel_clauses(slots, raw_len, &at(start, end, tag::REQUEST)).is_ok());
    }
    for (start, end) in [(0, 41), (41, 41), (5, 4), (u32::MAX, u32::MAX), (1, 0)] {
        assert_eq!(
            expand_multilabel_clauses(slots, raw_len, &at(start, end, tag::REQUEST)),
            Err(MultiLabelError::SpanOutOfBounds { clause_index: 0 })
        );
        // A neutral clause emits nothing, so its span is never used.
        assert_eq!(
            expand_multilabel_clauses(slots, raw_len, &at(start, end, 0)),
            Ok(Vec::new())
        );
    }
    // The first offending clause is the one named.
    let clauses = [
        MultiLabelClause::new(false, ByteSpan::new(0, 4), tag::CHOOSE_0),
        MultiLabelClause::new(false, ByteSpan::new(9, 2), 0),
        MultiLabelClause::new(true, ByteSpan::new(9, 2), tag::REQUEST),
    ];
    assert_eq!(
        expand_multilabel_clauses(slots, raw_len, &clauses),
        Err(MultiLabelError::SpanOutOfBounds { clause_index: 2 })
    );
    assert_eq!(
        MultiLabelError::SpanOutOfBounds { clause_index: 2 }.code(),
        "multi-span-out-of-bounds"
    );
}

#[test]
fn equal_or_empty_slot_names_are_refused() {
    let clauses = [clause(false, 0, tag::CHOOSE_0 | tag::REQUEST)];
    for (slot0, slot1) in [(A, A), ("", B), (A, ""), ("", "")] {
        assert_eq!(
            fold_multilabel_clauses(SlotOrder::new(slot0, slot1), &MENU, RAW_LEN, &clauses),
            Err(MultiLabelError::BadSlotOrder)
        );
    }
    assert_eq!(MultiLabelError::BadSlotOrder.code(), "multi-bad-slot-order");
}

#[test]
fn a_destination_off_the_menu_is_never_returned() {
    let clauses = [clause(false, 0, tag::CHOOSE_0 | tag::REQUEST)];
    let slots = SlotOrder::new(A, B);
    let on = fold_multilabel_clauses(slots, &MENU, RAW_LEN, &clauses).unwrap();
    assert_eq!(on.dest.as_deref(), Some(A));
    for menu in [&[][..], &[B][..], &["amber", "Birch"][..]] {
        let off = fold_multilabel_clauses(slots, menu, RAW_LEN, &clauses).unwrap();
        assert_eq!(off.state, on.state, "the fold itself is unchanged");
        assert_eq!(off.dest, None);
    }
}

#[test]
fn expanded_events_carry_a_proof_through_the_restrict_only_policy() {
    let utterance = "Skip Amber and quote Birch for me. Thanks!";
    let slots = SlotOrder::new(A, B);
    let clauses = [
        MultiLabelClause::new(
            false,
            ByteSpan::new(0, 34),
            tag::EXCLUDE_0 | tag::CHOOSE_1 | tag::REQUEST,
        ),
        MultiLabelClause::new(false, ByteSpan::new(35, 42), 0),
    ];
    let folded = fold_multilabel_clauses(slots, &MENU, utterance.len(), &clauses).unwrap();
    assert_eq!(folded.dest.as_deref(), Some(B));

    let proof = build_proof(
        70,
        1001,
        3,
        990,
        utterance.as_bytes(),
        &MENU,
        "depot-and-price",
        &folded.events,
    )
    .unwrap();
    assert_eq!(proof.reason, Reason::Permitted);
    let wire = encode_proof(&proof).unwrap();
    let expected = ExpectedSession {
        session_id: 70,
        turn_id: 1001,
        revision: 3,
        budget_cents: 990,
        menu: vec![A.into(), B.into()],
        prompt_id: "depot-and-price".into(),
    };
    let decision = enforce_restrict_only(
        &MENU,
        false,
        &[(A, "expired"), (B, "expired")],
        Some(ProofInput::Wire(&wire)),
        utterance.as_bytes(),
        &expected,
    );
    assert_eq!(decision.code, PolicyCode::Ok);
    assert_eq!(decision.authorized.as_deref(), Some(B));

    // The slot-swapped clauses name Amber instead, and the policy follows.
    let swapped: Vec<MultiLabelClause> = clauses.iter().map(|c| c.swapped()).collect();
    let other = fold_multilabel_clauses(slots, &MENU, utterance.len(), &swapped).unwrap();
    assert_eq!(other.dest.as_deref(), Some(A));
}

#[test]
fn more_events_than_a_proof_holds_are_refused_by_the_proof_builder() {
    let utterance = "x".repeat(400);
    let slots = SlotOrder::new(A, B);
    // Five events a clause: 52 clauses make 260 events, past `MAX_EVENTS`.
    let clauses: Vec<MultiLabelClause> = (0..52)
        .map(|i| {
            MultiLabelClause::new(
                true,
                ByteSpan::new(i, i + 1),
                tag::EXCLUDE_0 | tag::ADOPT | tag::CHOOSE_1 | tag::REQUEST | tag::VETO,
            )
        })
        .collect();
    let folded = fold_multilabel_clauses(slots, &MENU, utterance.len(), &clauses).unwrap();
    assert_eq!(folded.events.len(), 260);
    assert!(folded.events.len() > MAX_EVENTS);
    assert_eq!(folded.dest, None);
    let built = build_proof(1, 1, 1, 1, utterance.as_bytes(), &MENU, "p", &folded.events);
    assert!(
        matches!(built, Err(ProofError::ProofTooManyEvents)),
        "{built:?}"
    );
}
