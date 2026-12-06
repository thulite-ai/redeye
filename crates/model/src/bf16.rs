//! BF16 storage and its exact widening.
//!
//! Weights are stored as little-endian BF16: the high sixteen bits of a
//! binary32. Widening puts them back as those high bits with zeros below, so
//! every BF16 value, subnormals included, becomes exactly the binary32 it
//! names; nothing rounds, and nothing flushes to zero. The profile never
//! narrows an activation to BF16. [`Bf16::from_f32_rne`] is the converter's
//! rule (round to nearest, ties to even), used to make fixtures and frozen
//! here so that converters and golden vectors share it.

/// One BF16 value, by its bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Bf16(u16);

/// The exponent field's bits in a BF16.
const EXPONENT_MASK: u16 = 0x7f80;

impl Bf16 {
    /// A value from its bits.
    #[must_use]
    pub const fn from_bits(bits: u16) -> Bf16 {
        Bf16(bits)
    }

    /// Its bits.
    #[must_use]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Exact widening: the binary32 whose high half these bits are.
    #[must_use]
    pub fn to_f32(self) -> f32 {
        f32::from_bits(u32::from(self.0) << 16)
    }

    /// Whether the value is neither NaN nor infinite.
    #[must_use]
    pub const fn is_finite(self) -> bool {
        self.0 & EXPONENT_MASK != EXPONENT_MASK
    }

    /// The converter's narrowing: round to nearest, ties to even. A NaN has
    /// no BF16 a converter may write and is refused (`None`); a value past
    /// BF16's largest rounds to infinity, which the loader then refuses as a
    /// nonfinite parameter.
    #[must_use]
    pub fn from_f32_rne(value: f32) -> Option<Bf16> {
        if value.is_nan() {
            return None;
        }
        let bits = value.to_bits();
        let odd = (bits >> 16) & 1;
        // Cannot wrap: the largest non-NaN pattern is 0xff80_0000 and the
        // increment is at most 0x8000.
        let rounded = bits.wrapping_add(0x7fff_u32.wrapping_add(odd)) >> 16;
        u16::try_from(rounded).ok().map(Bf16)
    }
}
