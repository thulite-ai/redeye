//! The boundary pre-pass: a fixed, table-free fold that undoes the invisible
//! and look-alike spellings used to smuggle an instruction past an encoder,
//! applied before any text is split. It reads no Unicode table and no state,
//! so one input always folds to the same text.
//!
//! * Folded to printable ASCII (`0x20..=0x7E`): the Unicode tag characters
//!   `U+E0020..=U+E007E` (minus `0xE0000`), their mirror in the variation
//!   selector block `U+E0110..=U+E016E` (minus `0xE00F0`), fullwidth ASCII
//!   `U+FF01..=U+FF5E` (minus `0xFEE0`) and the ideographic space `U+3000`
//!   (to `U+0020`).
//! * Removed: the soft hyphen `U+00AD`, `U+180E`, the zero-width and
//!   direction marks `U+200B..=U+200F`, the embeddings and overrides
//!   `U+202A..=U+202E`, `U+2060..=U+2064`, the isolates `U+2066..=U+2069`,
//!   `U+FEFF`, the variation selectors `U+FE00..=U+FE0F` and the rest of
//!   `U+E0100..=U+E01EF`, the rest of the tag block `U+E0000..=U+E007F`, and
//!   the overlay marks `U+0305`, `U+0331..=U+0338` and `U+20D0..=U+20FF`.
//! * Everything else is kept as it is: the fold never lengthens a text.

use alloc::string::String;

/// One scalar's fold: `None` removes it.
pub(crate) fn fold(c: char) -> Option<char> {
    let ascii = |offset: u32| char::from_u32(u32::from(c).wrapping_sub(offset));
    match u32::from(c) {
        0xE0020..=0xE007E => ascii(0xE0000),
        0xE0110..=0xE016E => ascii(0xE00F0),
        0xFF01..=0xFF5E => ascii(0xFEE0),
        0x3000 => Some(' '),
        0x00AD
        | 0x0305
        | 0x0331..=0x0338
        | 0x180E
        | 0x200B..=0x200F
        | 0x202A..=0x202E
        | 0x2060..=0x2064
        | 0x2066..=0x2069
        | 0x20D0..=0x20FF
        | 0xFE00..=0xFE0F
        | 0xFEFF
        | 0xE0000..=0xE007F
        | 0xE0100..=0xE01EF => None,
        _ => Some(c),
    }
}

/// `text` with the boundary fold applied, scalar by scalar (see the
/// module's list). At most `text.len()` bytes: every fold writes one ASCII
/// byte for a scalar of three or four, and a removal writes none.
///
/// The definition of [`super::Prepass::Boundary`], kept infallible: it
/// allocates `text.len()` bytes and holds no ceiling of its own.
/// [`super::Prepass::apply`] and [`super::prepass`] refuse input past
/// [`INPUT_BYTES`](crate::bounds::tokenizer::INPUT_BYTES) before they call
/// it; a caller that calls it directly bounds its own input.
#[must_use]
pub fn sanitize_boundary(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    out.extend(text.chars().filter_map(fold));
    out
}
