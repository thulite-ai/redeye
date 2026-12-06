//! Model formats and parameter-class tiers for model descriptions and cards.

/// Legacy decoder size class (version 1/2 descriptions).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Tier {
    /// Small decoder tier.
    S,
    /// Medium decoder tier.
    M,
}

impl Tier {
    /// Both sizes, smallest first.
    pub const ALL: [Tier; 2] = [Tier::S, Tier::M];

    /// The size's name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Tier::S => "redeye-s",
            Tier::M => "redeye-m",
        }
    }
}

/// How a model is built, as a version 2 or 3 description names it
/// ([`crate::identity::ModelDescriptionV2`]). The byte is what the
/// description carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum ModelFormat {
    /// A decoder backbone with low-rank adapters and a joint schema head.
    DecoderLoRA = 1,
    /// A bidirectional encoder trained whole, with no adapters, and a head
    /// for each question set it was trained on.
    EncoderMultiHead = 2,
    /// A bidirectional encoder trained whole, with no adapters, that answers
    /// a question given with its options.
    EncoderDynamicOption = 3,
}

impl ModelFormat {
    /// Every format, in the order of its byte.
    pub const ALL: [ModelFormat; 3] = [
        ModelFormat::DecoderLoRA,
        ModelFormat::EncoderMultiHead,
        ModelFormat::EncoderDynamicOption,
    ];

    /// The byte a description carries.
    #[must_use]
    pub const fn byte(self) -> u8 {
        self as u8
    }

    /// The format a byte names, if any.
    #[must_use]
    pub fn from_byte(byte: u8) -> Option<ModelFormat> {
        ModelFormat::ALL
            .into_iter()
            .find(|format| format.byte() == byte)
    }

    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            ModelFormat::DecoderLoRA => "decoder-lora",
            ModelFormat::EncoderMultiHead => "encoder-multi-head",
            ModelFormat::EncoderDynamicOption => "encoder-dynamic-option",
        }
    }

    /// Whether the model is an encoder, whose tier must be an
    /// [`EncoderTier`]; otherwise it is a decoder, whose tier must be a
    /// [`Tier`].
    #[must_use]
    pub const fn is_encoder(self) -> bool {
        match self {
            ModelFormat::DecoderLoRA => false,
            ModelFormat::EncoderMultiHead | ModelFormat::EncoderDynamicOption => true,
        }
    }

    /// Whether the model has adapters.
    #[must_use]
    pub const fn has_adapters(self) -> bool {
        match self {
            ModelFormat::DecoderLoRA => true,
            ModelFormat::EncoderMultiHead | ModelFormat::EncoderDynamicOption => false,
        }
    }

    /// Whether a description of the model must name a head file.
    #[must_use]
    pub const fn requires_head(self) -> bool {
        match self {
            ModelFormat::DecoderLoRA | ModelFormat::EncoderMultiHead => true,
            ModelFormat::EncoderDynamicOption => false,
        }
    }
}

/// An encoder's size class by parameter count. The backbone's bytes are bound
/// by the description's content digests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum EncoderTier {
    /// An encoder of about 140 million parameters.
    E140M = 10,
    /// An encoder of about 150 million parameters.
    E150M = 11,
    /// An encoder of about 308 million parameters.
    E308M = 12,
    /// An encoder of about 380 million parameters.
    E380M = 13,
}

impl EncoderTier {
    /// Every encoder size, smallest first, which is the order of its byte.
    pub const ALL: [EncoderTier; 4] = [
        EncoderTier::E140M,
        EncoderTier::E150M,
        EncoderTier::E308M,
        EncoderTier::E380M,
    ];

    /// The byte a description carries.
    #[must_use]
    pub const fn byte(self) -> u8 {
        self as u8
    }

    /// The encoder size a byte names, if any.
    #[must_use]
    pub fn from_byte(byte: u8) -> Option<EncoderTier> {
        EncoderTier::ALL
            .into_iter()
            .find(|tier| tier.byte() == byte)
    }

    /// The size's name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            EncoderTier::E140M => "redeye-e-140m",
            EncoderTier::E150M => "redeye-e-150m",
            EncoderTier::E308M => "redeye-e-308m",
            EncoderTier::E380M => "redeye-e-380m",
        }
    }
}

/// A model's size under a version 2 or 3 description.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ModelTier {
    /// A decoder's size.
    Decoder(Tier),
    /// An encoder's size.
    Encoder(EncoderTier),
}

impl ModelTier {
    /// Every size, in the order of its byte.
    pub const ALL: [ModelTier; 6] = [
        ModelTier::Decoder(Tier::S),
        ModelTier::Decoder(Tier::M),
        ModelTier::Encoder(EncoderTier::E140M),
        ModelTier::Encoder(EncoderTier::E150M),
        ModelTier::Encoder(EncoderTier::E308M),
        ModelTier::Encoder(EncoderTier::E380M),
    ];

    /// The byte a description carries.
    #[must_use]
    pub const fn byte(self) -> u8 {
        match self {
            ModelTier::Decoder(Tier::S) => 1,
            ModelTier::Decoder(Tier::M) => 2,
            ModelTier::Encoder(tier) => tier.byte(),
        }
    }

    /// The size a byte names, if any.
    #[must_use]
    pub fn from_byte(byte: u8) -> Option<ModelTier> {
        ModelTier::ALL.into_iter().find(|tier| tier.byte() == byte)
    }

    /// The size's name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            ModelTier::Decoder(tier) => tier.name(),
            ModelTier::Encoder(tier) => tier.name(),
        }
    }

    /// Whether this tier names an encoder.
    #[must_use]
    pub const fn is_encoder(self) -> bool {
        matches!(self, ModelTier::Encoder(_))
    }
}
