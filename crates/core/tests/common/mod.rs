//! Checks shared by the pre-pass tests.
#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::panic,
    reason = "test helpers: a broken invariant fails the test"
)]

use redeye_core::prepass::{Prepassed, SpanSource};

/// Every invariant the offset map promises, for `out` made from `raw`.
///
/// * the segments ascend and do not overlap, and every raw span lies inside
///   the raw input;
/// * the body's segments cover the body exactly, end to end, and their raw
///   starts never go backwards;
/// * an exact segment is its raw bytes unchanged;
/// * each footer view is one segment mapping to the run it came from, and the
///   footer's head maps to nothing;
/// * every scalar of the text maps to a raw span, and the whole body's span
///   lies inside the raw input.
pub(crate) fn check_map(raw: &str, out: &Prepassed) {
    let text = out.text();
    let segments = out.map().segments();
    let mut at = 0_usize;
    let mut last_raw = 0_usize;
    for s in segments.iter().filter(|s| s.view.is_none()) {
        assert_eq!(s.out_start as usize, at, "body segments are contiguous");
        assert!(s.out_start < s.out_end);
        assert!(s.raw_start <= s.raw_end && s.raw_end as usize <= raw.len());
        assert!(s.raw_start as usize >= last_raw, "raw starts never go back");
        last_raw = s.raw_start as usize;
        if s.exact {
            assert_eq!(
                &text.as_bytes()[s.out_start as usize..s.out_end as usize],
                &raw.as_bytes()[s.raw_start as usize..s.raw_end as usize]
            );
        }
        at = s.out_end as usize;
    }
    assert_eq!(at, out.body_len(), "the body is covered");
    let mut previous_end = 0_u32;
    for s in segments {
        assert!(s.out_start >= previous_end, "segments ascend");
        previous_end = s.out_end;
    }
    for (index, view) in out.views().iter().enumerate() {
        assert_eq!(&text[view.out.0..view.out.1], view.text);
        let span = out.raw_span(view.out.0, view.out.1).unwrap();
        assert_eq!(span.source, SpanSource::View(u8::try_from(index).unwrap()));
        assert_eq!((span.start, span.end), view.raw);
        assert!(view.raw.1 <= raw.len());
    }
    if !out.views().is_empty() {
        let head = out.body_len();
        assert_eq!(out.raw_span(head, head + "\n[DECODED]\n".len()), None);
    }
    for (offset, c) in text.char_indices() {
        let in_head = !out.views().is_empty()
            && offset >= out.body_len()
            && !out
                .views()
                .iter()
                .any(|v| offset >= v.out.0 && offset < v.out.1);
        let span = out.raw_span(offset, offset + c.len_utf8());
        if in_head {
            assert!(span.is_none(), "a footer separator maps to nothing");
        } else {
            let span = span.unwrap_or_else(|| panic!("scalar at {offset} maps nowhere"));
            assert!(span.start <= span.end && span.end <= raw.len());
        }
    }
    if out.body_len() > 0 {
        let whole = out.raw_span(0, out.body_len()).unwrap();
        assert!(whole.end <= raw.len());
    }
    // Every single byte, mid-scalar ones included, maps to raw scalar
    // boundaries: slicing the raw input with any span never panics.
    for offset in 0..text.len() {
        if let Some(span) = out.raw_span(offset, offset + 1) {
            assert!(
                raw.is_char_boundary(span.start) && raw.is_char_boundary(span.end),
                "byte {offset} maps to {span:?}, inside a raw scalar"
            );
        }
    }
    assert_eq!(out.raw_span(0, text.len() + 1), None, "past the text");
}

use redeye_core::label::{
    Confidentiality, DisclosureSet, DisclosureTarget, InfluenceTags, Label, TransformationId,
};

/// A 32-byte value of one repeated byte.
pub(crate) fn root(seed: u8) -> [u8; 32] {
    [seed; 32]
}

/// A disclosure target named by one byte.
pub(crate) fn target(seed: u8) -> DisclosureTarget {
    DisclosureTarget(root(seed))
}

/// The four destinations every exhaustive set is drawn from.
pub(crate) const UNIVERSE: [u8; 4] = [0xD0, 0xD1, 0xD2, 0xD3];

/// The subset of [`UNIVERSE`] the low four bits of `mask` select.
pub(crate) fn set_of(mask: u8) -> DisclosureSet {
    let mut targets = Vec::new();
    for (bit, seed) in UNIVERSE.into_iter().enumerate() {
        if mask & (1 << bit) != 0 {
            targets.push(target(seed));
        }
    }
    DisclosureSet::new(&targets).unwrap()
}

/// A source label.
pub(crate) fn label(tags: u8, class: Confidentiality, mask: u8, transformation: u8) -> Label {
    Label::source(
        InfluenceTags(tags),
        TransformationId(root(transformation)),
        class,
        set_of(mask),
    )
    .unwrap()
}
