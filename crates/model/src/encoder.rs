//! The encoder runtime's error type, frozen for the parallel slices.
//!
//! The encoder itself (configuration, layers, heads, the safetensors reader)
//! is ported by a later slice, which adds its variants to [`EncoderError`]
//! (it is `#[non_exhaustive]`); every variant here keeps its name and
//! meaning.

use crate::refusal::Refusal;

/// What is wrong with a configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigFault {
    /// No layer, or more than `MAX_LAYERS`.
    LayerCount,
    /// A vocabulary, hidden or intermediate size of zero or past
    /// `MAX_DIMENSION`.
    Dimension,
    /// No head, or `hidden_size != num_heads * head_dim`.
    Heads,
    /// A head size of zero or odd (rotary embeddings pair its halves).
    HeadDim,
    /// A norm epsilon that is not positive and finite.
    NormEps,
    /// Not one window radius per layer, or a radius of zero or past
    /// `ENCODER_WINDOW_MAX`.
    Windows,
    /// Not one rotary base per layer, or one that is not finite or is below
    /// 1, or an inverse frequency computed outside (0, 1].
    RopeTheta,
    /// A position ceiling of zero or past `ENCODER_SEQ_MAX`.
    SeqLen,
}

/// Every way the encoder, its heads or the Q8 kernel refuse, by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EncoderError {
    /// The configuration is malformed or past a bound.
    Config(ConfigFault),
    /// A sequence with no token.
    EmptySequence,
    /// A sequence longer than the configuration admits; refused whole.
    SequenceTooLong {
        /// Its length.
        len: usize,
        /// The ceiling.
        limit: usize,
    },
    /// A token identifier outside the vocabulary.
    TokenOutOfRange {
        /// The token.
        token: u32,
        /// The vocabulary's size.
        vocab: usize,
    },
    /// A tensor, vector or operand of the wrong size.
    Shape,
    /// A dimension or count past its bound, or arithmetic that overflows.
    Bound,
    /// A weight, bias or norm parameter that is NaN or infinite.
    NonfiniteWeight,
    /// An activation, input or output that is NaN or infinite.
    Nonfinite,
    /// A Q8 scale that is not positive and finite.
    QuantScale,
    /// A stored Q8 weight of -128, outside the symmetric range.
    QuantRange,
    /// An allocation failed.
    Resource,
    /// A certified primitive refused.
    Primitive(Refusal),
    /// A head name that is empty, repeated, or not held.
    HeadName,
    /// No head, or more than `ENCODER_HEADS_MAX`, or a head with no output
    /// or more than `ENCODER_HEAD_OUTPUTS_MAX`.
    HeadCount,
    /// No cached option, or more than `ENCODER_OPTIONS_MAX`.
    Options,
    /// A Q8 kernel backend refused (missing CPU feature or non-profile MXCSR).
    Kernel(Refusal),
    /// A `.q8_scale` tensor beside a tensor that is not an `I8` weight: an
    /// unexpected scale is refused, never ignored.
    OrphanScale,
}
