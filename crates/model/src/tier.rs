//! Model formats, parameter-class tiers and architecture tags for model
//! descriptions and cards.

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
    /// An encoder of about 25 million parameters (fast cascade prefilter).
    E25M = 9,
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
    pub const ALL: [EncoderTier; 5] = [
        EncoderTier::E25M,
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
            EncoderTier::E25M => "redeye-e-25m",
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
    pub const ALL: [ModelTier; 7] = [
        ModelTier::Decoder(Tier::S),
        ModelTier::Decoder(Tier::M),
        ModelTier::Encoder(EncoderTier::E25M),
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

/// A version 4 description's backbone architecture: how the backbone's
/// layers compute, which its configuration file then sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum BackboneArch {
    /// `UltraBERT`: `RMSNorm`, `SwiGLU`, per-layer sliding or full attention.
    UltraBert = 1,
    /// `ModernBERT`: weight-only `LayerNorm`, `GeGLU`, alternating attention.
    ModernBert = 2,
    /// `RedeyeBaseV1`: affine `LayerNorm`, per-head QK-Norm, `GeGLU`, and
    /// the global/local rotary schedule.
    RedeyeBaseV1 = 3,
}

impl BackboneArch {
    /// Every architecture, in the order of its byte.
    pub const ALL: [BackboneArch; 3] = [
        BackboneArch::UltraBert,
        BackboneArch::ModernBert,
        BackboneArch::RedeyeBaseV1,
    ];

    /// The byte a description carries.
    #[must_use]
    pub const fn byte(self) -> u8 {
        self as u8
    }

    /// The architecture a byte names, if any.
    #[must_use]
    pub fn from_byte(byte: u8) -> Option<BackboneArch> {
        BackboneArch::ALL
            .into_iter()
            .find(|arch| arch.byte() == byte)
    }

    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            BackboneArch::UltraBert => "ultrabert",
            BackboneArch::ModernBert => "modernbert",
            BackboneArch::RedeyeBaseV1 => "redeye-base-v1",
        }
    }
}

/// A version 4 description's head architecture: what its head file holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum HeadArch {
    /// One pooled linear head for each question set, as version 3's
    /// encoders have.
    MultiHeadV1 = 1,
    /// The joint field head: the eleven fixed questions of `V1` and `A2`
    /// from one pass over every token's state.
    JointFixedV1 = 2,
    /// The joint field head and, in the same file, the dynamic option head
    /// that scores schema questions from the joint head's memory without
    /// touching the fixed eleven.
    JointSchemaV1 = 3,
}

impl HeadArch {
    /// Every head architecture, in the order of its byte.
    pub const ALL: [HeadArch; 3] = [
        HeadArch::MultiHeadV1,
        HeadArch::JointFixedV1,
        HeadArch::JointSchemaV1,
    ];

    /// The byte a description carries.
    #[must_use]
    pub const fn byte(self) -> u8 {
        self as u8
    }

    /// The head architecture a byte names, if any.
    #[must_use]
    pub fn from_byte(byte: u8) -> Option<HeadArch> {
        HeadArch::ALL.into_iter().find(|arch| arch.byte() == byte)
    }

    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            HeadArch::MultiHeadV1 => "multi-head-v1",
            HeadArch::JointFixedV1 => "joint-fixed-v1",
            HeadArch::JointSchemaV1 => "joint-schema-v1",
        }
    }

    /// Whether the head is the joint field head, whose field vectors a
    /// `FiLM` X-Ray head reads.
    #[must_use]
    pub const fn is_joint(self) -> bool {
        match self {
            HeadArch::MultiHeadV1 => false,
            HeadArch::JointFixedV1 | HeadArch::JointSchemaV1 => true,
        }
    }
}

/// A version 4 description's per-token X-Ray head, if it has one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum XRayHeadKind {
    /// No X-Ray head.
    None = 0,
    /// The span head of version 2.1, over the encoder's states alone.
    SpanV21 = 1,
    /// The `FiLM` hybrid stage-3 head, over the encoder's states and the
    /// joint field head's memory and `V1` field vectors.
    FiLMHybridStage3 = 2,
}

impl XRayHeadKind {
    /// Every kind, in the order of its byte.
    pub const ALL: [XRayHeadKind; 3] = [
        XRayHeadKind::None,
        XRayHeadKind::SpanV21,
        XRayHeadKind::FiLMHybridStage3,
    ];

    /// The byte a description carries.
    #[must_use]
    pub const fn byte(self) -> u8 {
        self as u8
    }

    /// The kind a byte names, if any.
    #[must_use]
    pub fn from_byte(byte: u8) -> Option<XRayHeadKind> {
        XRayHeadKind::ALL
            .into_iter()
            .find(|kind| kind.byte() == byte)
    }

    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            XRayHeadKind::None => "none",
            XRayHeadKind::SpanV21 => "span-v2.1",
            XRayHeadKind::FiLMHybridStage3 => "film-hybrid-stage3",
        }
    }
}
