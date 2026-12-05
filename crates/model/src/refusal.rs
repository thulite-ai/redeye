//! The runtime's refusals that the Q8 seam names.
//!
//! Frozen for the parallel slices: the variants here are the ones the Q8
//! kernels and their backends return. Both enums are `#[non_exhaustive]`, so
//! the encoder runtime's port adds its own variants without breaking a
//! backend.

use crate::prim::Primitive;

/// Why the runtime refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Refusal {
    /// A correctly rounded primitive could not certify its result, or its
    /// argument is outside the primitive's reduction domain.
    NumericPrimitiveUnresolved {
        /// The primitive.
        primitive: Primitive,
        /// The argument's binary32 bits.
        argument: u32,
    },
    /// A segmented tensor's segments are malformed, or a read past the last
    /// segment's actual length.
    SegmentSpan {
        /// The element asked for, or the segment found wrong.
        at: usize,
    },
    /// A state or scratch allocation could not be made within the plan.
    ResourcePlanExceeded,
    /// A kernel backend refused before computing: the processor or its
    /// floating-point environment is not what the backend needs, or an
    /// operand is not the shape the seam documents. A missing feature is
    /// refused, never run.
    KernelUnavailable(KernelFault),
}

/// Why a kernel backend refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum KernelFault {
    /// CPUID or XCR0 lacks a feature or register state the backend uses,
    /// named.
    FeatureMissing {
        /// The feature.
        feature: &'static str,
    },
    /// MXCSR's control bits are not the profile's 0x1f80 (the sticky
    /// exception flags are ignored).
    Mxcsr {
        /// MXCSR as found.
        found: u32,
    },
    /// An arm64 backend's FPCR is not the profile's: some bit is set (every
    /// one of its 64 is checked).
    Fpcr {
        /// FPCR as found, whole.
        found: u64,
    },
    /// An operand's length is not the one the seam documents.
    Shape,
}
