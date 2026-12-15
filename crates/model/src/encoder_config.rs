//! The encoder's configuration, read from the one file a version 3
//! description pins (its `backbone_configuration`, field 3), and the layout
//! the released encoders' checkpoints have.
//!
//! [`read_configuration`] takes the file's bytes and accepts them only if
//! their content digest is the description's. Then a reader written here
//! (no dependency, and no figure of its own: see the reader's notes) reads
//! exactly one JSON object. Each of its keys is in one of three closed
//! groups:
//!
//! * **read**: every key that defines the computation. It is used, or checked
//!   against the one value this build supports. A value the layout cannot
//!   honour is refused by its key's name ([`ConfigError::Unsupported`]),
//!   never ignored: a bias on the encoder's linear layers, another
//!   activation, another model type or `RoPE` type, a layer type other than
//!   the two, grouped keys and values, or a position ceiling below the
//!   trained window.
//! * **ignored by name** ([`IGNORED_KEYS`]): keys with no effect on an
//!   encoder's forward pass, each with its reason.
//! * **anything else**: refused as [`ConfigError::UnknownKey`], which names
//!   nothing of the file but the key's length.
//!
//! [`released_layout`] is the checkpoint's layout for
//! [`ModelFormat::EncoderMultiHead`] alone, matching the released encoder
//! checkpoints:
//! * no bias on the encoder's linear layers (`attention_bias` and `mlp_bias`
//!   are false);
//! * the unified trunk `LayerNorm(GELU(dense(pooled)))` at the hidden width,
//!   its dense layer and its norm with a bias and the norm's epsilon
//!   `HEAD_NORM_EPS` (1e-5);
//! * one linear head with a bias for each question set, as wide as the set's
//!   questions, named `v1` and `a2` by [`EncoderSets`].
//!
//! Any other format is refused by name. The description's shape digest
//! (field 9) is still read by nothing.
//!
//! [`read_redeye_base_configuration`] reads a `redeye_base_v1` file the same
//! way over its own closed list ([`ConfigKey::REDEYE_BASE`]): affine
//! `LayerNorm` (`norm_type` `layer_norm`, `layer_norm_eps`), per-head QK-Norm
//! (`qk_norm` true), `GeGLU` (`hidden_act` `gelu`), and the global/local
//! rotary schedule (`global_attn_every`, `local_window`, `rope_theta_global`,
//! `rope_theta_local`). A layer `l` is global when `l % global_attn_every`
//! is 0; any other is local, reading `local_window / 2` positions each side.
//!
//! Note: nothing selects it, and no image links this crate.

use alloc::vec::Vec;

use crate::encoder::WeightLoadMode;
use crate::encoder::{ConfigFault, EncoderArch, EncoderConfig, EncoderError, HEAD_NORM_EPS};
use crate::encoder_bundle::{EncoderLayout, HeadLayout, MultiHeadLayout, NamedHeadLayout};
use redeye_core::bounds::encoder::{ENCODER_SEQ_MAX, ENCODER_WINDOW_MAX};
use redeye_core::bounds::runtime::{MAX_DIMENSION, MAX_LAYERS};
use redeye_core::hash::{DigestBytes, digest};

use crate::card::EncoderSets;
use crate::encoder_runner::{A2_HEAD, V1_HEAD};
use crate::identity::{ModelFieldsV3, TrainedProfile};
use crate::tier::ModelFormat;

/// The keys accepted and ignored, each with why it has no effect on an
/// encoder's forward pass as Redeye runs it.
pub const IGNORED_KEYS: [(&str, &str); 14] = [
    (
        "architectures",
        "the Python class names a loader would build",
    ),
    ("attention_dropout", "dropout is inactive at inference"),
    ("auto_map", "the Python modules a loader would import"),
    (
        "bos_token_id",
        "the tokenizer's ids; the windows' ids come from the tokenizer's artifact",
    ),
    (
        "eos_token_id",
        "the tokenizer's ids; the windows' ids come from the tokenizer's artifact",
    ),
    (
        "pad_token_id",
        "Redeye runs each window at its own length and never pads",
    ),
    ("classifier_dropout", "dropout is inactive at inference"),
    (
        "classifier_pooling",
        "a classifier the lab never builds: its own head pools by the mean",
    ),
    ("dtype", "each tensor's type is read from its shard"),
    ("initializer_range", "initialisation for training only"),
    (
        "prediction_head_size",
        "the masked-language head, which the encoder does not run",
    ),
    (
        "tie_word_embeddings",
        "the masked-language head's weights, which the encoder does not run",
    ),
    (
        "transformers_version",
        "the version of the library that wrote the file",
    ),
    (
        "use_cache",
        "a decoding cache, which an encoder does not keep",
    ),
];

/// The keys read, each used or checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConfigKey {
    /// `model_type`: `ultrabert` only (`redeye_base_v1` for
    /// [`ConfigKey::REDEYE_BASE`]).
    ModelType,
    /// `hidden_act`: `silu` only (`SwiGLU`; `gelu`, `GeGLU`, for
    /// [`ConfigKey::REDEYE_BASE`]).
    HiddenAct,
    /// `attention_bias`: false only.
    AttentionBias,
    /// `mlp_bias`: false only.
    MlpBias,
    /// `vocab_size`.
    VocabSize,
    /// `hidden_size`.
    HiddenSize,
    /// `num_hidden_layers`.
    NumHiddenLayers,
    /// `num_attention_heads`.
    NumAttentionHeads,
    /// `num_key_value_heads`: equal to `num_attention_heads` only.
    NumKeyValueHeads,
    /// `head_dim`: times the heads, the hidden size.
    HeadDim,
    /// `intermediate_size`.
    IntermediateSize,
    /// `rms_norm_eps`.
    RmsNormEps,
    /// `layer_types`: one per layer, `sliding_attention` or
    /// `full_attention`.
    LayerTypes,
    /// `sliding_window`: a sliding layer's radius.
    SlidingWindow,
    /// `rope_parameters`: for each layer type exactly `rope_theta` and
    /// `rope_type` `default`.
    RopeParameters,
    /// `max_position_embeddings`: at least the trained window.
    MaxPositionEmbeddings,
    /// `norm_type`: `layer_norm` only (affine, with a bias).
    NormType,
    /// `qk_norm`: true only (per-head affine norm of queries and keys
    /// before rotary positions).
    QkNorm,
    /// `layer_norm_eps`.
    LayerNormEps,
    /// `global_attn_every`: layer `l` is global when `l % global_attn_every`
    /// is 0.
    GlobalAttnEvery,
    /// `local_window`: a local layer's whole span, even; it reads half of
    /// it on each side.
    LocalWindow,
    /// `rope_theta_global`: a global layer's `RoPE` base.
    RopeThetaGlobal,
    /// `rope_theta_local`: a local layer's `RoPE` base.
    RopeThetaLocal,
}

impl ConfigKey {
    /// Every key read, in the order the reader checks them.
    pub const ALL: [ConfigKey; 16] = [
        ConfigKey::ModelType,
        ConfigKey::HiddenAct,
        ConfigKey::AttentionBias,
        ConfigKey::MlpBias,
        ConfigKey::VocabSize,
        ConfigKey::HiddenSize,
        ConfigKey::NumHiddenLayers,
        ConfigKey::NumAttentionHeads,
        ConfigKey::NumKeyValueHeads,
        ConfigKey::HeadDim,
        ConfigKey::IntermediateSize,
        ConfigKey::RmsNormEps,
        ConfigKey::LayerTypes,
        ConfigKey::SlidingWindow,
        ConfigKey::RopeParameters,
        ConfigKey::MaxPositionEmbeddings,
    ];

    /// Every key a `redeye_base_v1` file must hold, in the order
    /// [`read_redeye_base_configuration`] checks them.
    pub const REDEYE_BASE: [ConfigKey; 18] = [
        ConfigKey::ModelType,
        ConfigKey::HiddenAct,
        ConfigKey::NormType,
        ConfigKey::QkNorm,
        ConfigKey::AttentionBias,
        ConfigKey::MlpBias,
        ConfigKey::VocabSize,
        ConfigKey::HiddenSize,
        ConfigKey::NumHiddenLayers,
        ConfigKey::NumAttentionHeads,
        ConfigKey::HeadDim,
        ConfigKey::IntermediateSize,
        ConfigKey::LayerNormEps,
        ConfigKey::GlobalAttnEvery,
        ConfigKey::LocalWindow,
        ConfigKey::RopeThetaGlobal,
        ConfigKey::RopeThetaLocal,
        ConfigKey::MaxPositionEmbeddings,
    ];

    /// The key as the file spells it.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            ConfigKey::ModelType => "model_type",
            ConfigKey::HiddenAct => "hidden_act",
            ConfigKey::AttentionBias => "attention_bias",
            ConfigKey::MlpBias => "mlp_bias",
            ConfigKey::VocabSize => "vocab_size",
            ConfigKey::HiddenSize => "hidden_size",
            ConfigKey::NumHiddenLayers => "num_hidden_layers",
            ConfigKey::NumAttentionHeads => "num_attention_heads",
            ConfigKey::NumKeyValueHeads => "num_key_value_heads",
            ConfigKey::HeadDim => "head_dim",
            ConfigKey::IntermediateSize => "intermediate_size",
            ConfigKey::RmsNormEps => "rms_norm_eps",
            ConfigKey::LayerTypes => "layer_types",
            ConfigKey::SlidingWindow => "sliding_window",
            ConfigKey::RopeParameters => "rope_parameters",
            ConfigKey::MaxPositionEmbeddings => "max_position_embeddings",
            ConfigKey::NormType => "norm_type",
            ConfigKey::QkNorm => "qk_norm",
            ConfigKey::LayerNormEps => "layer_norm_eps",
            ConfigKey::GlobalAttnEvery => "global_attn_every",
            ConfigKey::LocalWindow => "local_window",
            ConfigKey::RopeThetaGlobal => "rope_theta_global",
            ConfigKey::RopeThetaLocal => "rope_theta_local",
        }
    }
}

/// Why a configuration file was refused. No variant holds a byte of the
/// file's text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    /// The bytes' content digest is not the description's
    /// `backbone_configuration`.
    Digest,
    /// Not one JSON object, or a value nested deeper than any key of the
    /// closed lists holds one.
    Syntax,
    /// A key of the closed lists twice in one object.
    Duplicate,
    /// A key that is neither read nor ignored by name: its length in bytes.
    UnknownKey {
        /// The key's length.
        len: usize,
    },
    /// A key the computation needs is absent.
    Missing(ConfigKey),
    /// A key's value is one this build cannot honour, or of the wrong kind.
    Unsupported(ConfigKey),
    /// The configuration the keys make is refused by the encoder's own
    /// rules.
    Encoder(EncoderError),
}

impl ConfigError {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            ConfigError::Digest => "redeye-model-config-digest",
            ConfigError::Syntax => "redeye-model-config-syntax",
            ConfigError::Duplicate => "redeye-model-config-duplicate",
            ConfigError::UnknownKey { .. } => "redeye-model-config-unknown-key",
            ConfigError::Missing(_) => "redeye-model-config-missing",
            ConfigError::Unsupported(_) => "redeye-model-config-unsupported",
            ConfigError::Encoder(_) => "redeye-model-config-encoder",
        }
    }
}

/// What the pinned configuration file gives admission.
#[derive(Clone, Debug, PartialEq)]
pub struct Configuration {
    /// The encoder's configuration.
    pub encoder: EncoderConfig,
    /// The file's `sliding_window`, as written: a sliding layer's radius
    /// (`sliding_radius`) and what the golden probe's floor derives from
    /// ([`probe_floor`]), whether or not a layer slides. For a
    /// `redeye_base_v1` file, half its `local_window`: a local layer's
    /// radius, the same quantity.
    pub sliding_window: usize,
}

/// The fewest ids a version 3 card's golden probe may hold under `profile`
/// and a configuration whose `sliding_window` is `sliding_window`:
/// `min(window, 2 * sliding_window + 3)`.
///
/// PROTECTS: a card, ours or a wrong one, whose probe has no row that
/// neither end of the probe cuts. Under `|i - j| <= sliding_window`, a
/// probe of `2 * sliding_window + 3` ids is the shortest with one position
/// (`sliding_window + 1`) that has a masked position on BOTH sides; at
/// `2 * sliding_window + 2` every position has a masked position on one
/// side only, so a runtime whose mask is wrong only for such an interior
/// row would pass. DERIVES FROM: the pinned configuration's
/// `sliding_window`; a probe is at most one trained window, so the floor is
/// never past the window.
#[must_use]
pub fn probe_floor(profile: TrainedProfile, sliding_window: usize) -> usize {
    let window = usize::try_from(profile.window).unwrap_or(usize::MAX);
    sliding_window
        .saturating_mul(2)
        .saturating_add(3)
        .min(window)
}

/// The encoder's configuration from the file `bytes`, which must be the
/// configuration file `fields` pins, at the trained window `fields` holds
/// (the encoder's position ceiling), and the file's `sliding_window`.
///
/// # Errors
///
/// [`ConfigError::Digest`] before anything is read; then, over the whole
/// file, [`ConfigError::Syntax`] and [`ConfigError::Duplicate`] where they
/// are met and [`ConfigError::UnknownKey`] for the first root key outside the
/// closed lists; then for the keys read, in [`ConfigKey::ALL`]'s order,
/// [`ConfigError::Missing`] and [`ConfigError::Unsupported`] (and, inside
/// `rope_parameters`, [`ConfigError::UnknownKey`] and
/// [`ConfigError::Duplicate`]); last, [`ConfigError::Encoder`] from
/// `EncoderConfig::validate`.
pub fn read_configuration(
    bytes: &[u8],
    fields: &ModelFieldsV3,
) -> Result<Configuration, ConfigError> {
    if digest(1, bytes) != fields.v2.backbone_configuration {
        return Err(ConfigError::Digest);
    }
    let keys = &ConfigKey::ALL;
    let at = Parser::scan(bytes, keys)?;
    configuration(&Found { bytes, keys, at }, fields.profile)
}

/// The `RedeyeBaseV1` encoder's configuration from the file `bytes`, which
/// must be the configuration file `fields` pins, at the trained window
/// `fields` holds.
///
/// # Errors
///
/// As [`read_configuration`], over [`ConfigKey::REDEYE_BASE`] and in its
/// order; `local_window` odd, or more layers' positions than
/// `max_position_embeddings` admits, are [`ConfigError::Unsupported`].
pub fn read_redeye_base_configuration(
    bytes: &[u8],
    fields: &ModelFieldsV3,
) -> Result<Configuration, ConfigError> {
    if digest(1, bytes) != fields.v2.backbone_configuration {
        return Err(ConfigError::Digest);
    }
    let keys = &ConfigKey::REDEYE_BASE;
    let at = Parser::scan(bytes, keys)?;
    redeye_base_configuration(&Found { bytes, keys, at }, fields.profile)
}

/// The declared `redeye_base_v1` `Dual-RoPE` stride (3 local : 1 global).
const REDEYE_BASE_GLOBAL_ATTN_EVERY: usize = 4;
/// The declared `redeye_base_v1` local attention window (`radius = 64`).
const REDEYE_BASE_LOCAL_WINDOW: usize = 128;
/// The declared `redeye_base_v1` one-sided local attention radius (`local_window / 2`).
const REDEYE_BASE_LOCAL_RADIUS: usize = 64;
/// The declared `redeye_base_v1` global `RoPE` theta.
const REDEYE_BASE_ROPE_THETA_GLOBAL: f32 = 160_000.0;
/// The declared `redeye_base_v1` local `RoPE` theta.
const REDEYE_BASE_ROPE_THETA_LOCAL: f32 = 10_000.0;

/// Scalar dimensions parsed from a `redeye_base_v1` configuration file.
#[derive(Clone, Copy)]
struct RedeyeBaseDims {
    vocab_size: usize,
    hidden_size: usize,
    num_layers: usize,
    num_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    radius: usize,
    window: usize,
}

/// Check every scalar bound before reserving per-layer vectors.
fn check_redeye_base_bounds(dims: RedeyeBaseDims) -> Result<(), ConfigError> {
    if dims.num_layers == 0 || dims.num_layers > MAX_LAYERS {
        return Err(ConfigError::Encoder(EncoderError::Config(
            ConfigFault::LayerCount,
        )));
    }
    if [dims.vocab_size, dims.hidden_size, dims.intermediate_size]
        .iter()
        .any(|d| *d == 0 || *d > MAX_DIMENSION)
    {
        return Err(ConfigError::Encoder(EncoderError::Config(
            ConfigFault::Dimension,
        )));
    }
    if dims.head_dim == 0 || !dims.head_dim.is_multiple_of(2) {
        return Err(ConfigError::Encoder(EncoderError::Config(
            ConfigFault::HeadDim,
        )));
    }
    if dims.num_heads == 0 {
        return Err(ConfigError::Encoder(EncoderError::Config(
            ConfigFault::Heads,
        )));
    }
    if dims.radius == 0 || dims.radius > ENCODER_WINDOW_MAX {
        return Err(ConfigError::Encoder(EncoderError::Config(
            ConfigFault::Windows,
        )));
    }
    if dims.window == 0 || dims.window > ENCODER_SEQ_MAX {
        return Err(ConfigError::Encoder(EncoderError::Config(
            ConfigFault::SeqLen,
        )));
    }
    Ok(())
}

/// The configuration a `redeye_base_v1` file's read keys make.
fn redeye_base_configuration(
    file: &Found<'_>,
    profile: TrainedProfile,
) -> Result<Configuration, ConfigError> {
    file.string_is(ConfigKey::ModelType, REDEYE_BASE_TYPE)?;
    file.string_is(ConfigKey::HiddenAct, GELU)?;
    file.string_is(ConfigKey::NormType, LAYER_NORM)?;
    file.true_is(ConfigKey::QkNorm)?;
    file.false_is(ConfigKey::AttentionBias)?;
    file.false_is(ConfigKey::MlpBias)?;
    let vocab_size = file.count(ConfigKey::VocabSize)?;
    let hidden_size = file.count(ConfigKey::HiddenSize)?;
    let num_layers = file.count(ConfigKey::NumHiddenLayers)?;
    let num_heads = file.count(ConfigKey::NumAttentionHeads)?;
    let head_dim = file.count(ConfigKey::HeadDim)?;
    if num_heads.checked_mul(head_dim) != Some(hidden_size) {
        return Err(ConfigError::Unsupported(ConfigKey::HeadDim));
    }
    let intermediate_size = file.count(ConfigKey::IntermediateSize)?;
    let norm_eps = file.positive(ConfigKey::LayerNormEps)?;
    if norm_eps.to_bits() != HEAD_NORM_EPS.to_bits() {
        return Err(ConfigError::Unsupported(ConfigKey::LayerNormEps));
    }
    let every = file.count(ConfigKey::GlobalAttnEvery)?;
    if every != REDEYE_BASE_GLOBAL_ATTN_EVERY {
        return Err(ConfigError::Unsupported(ConfigKey::GlobalAttnEvery));
    }
    let local_window = file.count(ConfigKey::LocalWindow)?;
    if local_window != REDEYE_BASE_LOCAL_WINDOW {
        return Err(ConfigError::Unsupported(ConfigKey::LocalWindow));
    }
    let radius = REDEYE_BASE_LOCAL_RADIUS;
    let global_theta = file.positive(ConfigKey::RopeThetaGlobal)?;
    if global_theta.to_bits() != REDEYE_BASE_ROPE_THETA_GLOBAL.to_bits() {
        return Err(ConfigError::Unsupported(ConfigKey::RopeThetaGlobal));
    }
    let local_theta = file.positive(ConfigKey::RopeThetaLocal)?;
    if local_theta.to_bits() != REDEYE_BASE_ROPE_THETA_LOCAL.to_bits() {
        return Err(ConfigError::Unsupported(ConfigKey::RopeThetaLocal));
    }
    let window = usize::try_from(profile.window)
        .map_err(|_| ConfigError::Unsupported(ConfigKey::MaxPositionEmbeddings))?;
    if file.count(ConfigKey::MaxPositionEmbeddings)? < window {
        return Err(ConfigError::Unsupported(ConfigKey::MaxPositionEmbeddings));
    }
    // Validate dimension and layer bounds BEFORE reserving any per-layer vector.
    check_redeye_base_bounds(RedeyeBaseDims {
        vocab_size,
        hidden_size,
        num_layers,
        num_heads,
        head_dim,
        intermediate_size,
        radius,
        window,
    })?;
    let mut layer_window_radii = Vec::new();
    let mut layer_rope_theta = Vec::new();
    layer_window_radii
        .try_reserve_exact(num_layers)
        .map_err(|_| ConfigError::Syntax)?;
    layer_rope_theta
        .try_reserve_exact(num_layers)
        .map_err(|_| ConfigError::Syntax)?;
    for layer in 0..num_layers {
        let global = layer.checked_rem(every) == Some(0);
        layer_window_radii.push((!global).then_some(radius));
        layer_rope_theta.push(if global { global_theta } else { local_theta });
    }
    let config = EncoderConfig {
        arch: EncoderArch::RedeyeBaseV1,
        vocab_size,
        hidden_size,
        num_layers,
        num_heads,
        head_dim,
        intermediate_size,
        norm_eps,
        layer_window_radii,
        layer_rope_theta,
        max_seq_len: window,
    };
    config.validate().map_err(ConfigError::Encoder)?;
    Ok(Configuration {
        encoder: config,
        sliding_window: radius,
    })
}

/// The configuration the read keys make.
fn configuration(file: &Found<'_>, profile: TrainedProfile) -> Result<Configuration, ConfigError> {
    file.string_is(ConfigKey::ModelType, MODEL_TYPE)?;
    file.string_is(ConfigKey::HiddenAct, HIDDEN_ACT)?;
    file.false_is(ConfigKey::AttentionBias)?;
    file.false_is(ConfigKey::MlpBias)?;
    let vocab_size = file.count(ConfigKey::VocabSize)?;
    let hidden_size = file.count(ConfigKey::HiddenSize)?;
    let num_layers = file.count(ConfigKey::NumHiddenLayers)?;
    let num_heads = file.count(ConfigKey::NumAttentionHeads)?;
    if file.count(ConfigKey::NumKeyValueHeads)? != num_heads {
        return Err(ConfigError::Unsupported(ConfigKey::NumKeyValueHeads));
    }
    let head_dim = file.count(ConfigKey::HeadDim)?;
    if num_heads.checked_mul(head_dim) != Some(hidden_size) {
        return Err(ConfigError::Unsupported(ConfigKey::HeadDim));
    }
    let intermediate_size = file.count(ConfigKey::IntermediateSize)?;
    let norm_eps = file.positive(ConfigKey::RmsNormEps)?;
    let types = file.layer_types(num_layers)?;
    let sliding_window = file.count(ConfigKey::SlidingWindow)?;
    let radius = sliding_radius(sliding_window);
    let (full_theta, sliding_theta) = file.rope()?;
    let window = usize::try_from(profile.window)
        .map_err(|_| ConfigError::Unsupported(ConfigKey::MaxPositionEmbeddings))?;
    if file.count(ConfigKey::MaxPositionEmbeddings)? < window {
        return Err(ConfigError::Unsupported(ConfigKey::MaxPositionEmbeddings));
    }
    let mut layer_window_radii = Vec::new();
    let mut layer_rope_theta = Vec::new();
    layer_window_radii
        .try_reserve_exact(types.len())
        .map_err(|_| ConfigError::Syntax)?;
    layer_rope_theta
        .try_reserve_exact(types.len())
        .map_err(|_| ConfigError::Syntax)?;
    for sliding in types {
        layer_window_radii.push(sliding.then_some(radius));
        layer_rope_theta.push(if sliding { sliding_theta } else { full_theta });
    }
    let config = EncoderConfig {
        arch: EncoderArch::UltraBert,
        vocab_size,
        hidden_size,
        num_layers,
        num_heads,
        head_dim,
        intermediate_size,
        norm_eps,
        layer_window_radii,
        layer_rope_theta,
        max_seq_len: window,
    };
    config.validate().map_err(ConfigError::Encoder)?;
    Ok(Configuration {
        encoder: config,
        sliding_window,
    })
}

/// A sliding layer's one-sided radius from the file's `sliding_window`: the
/// number itself. The encoder reads key `j` from query `i` when
/// `|i - j| <= radius`, matching the reference `transformers` sliding-window
/// mask (`abs(q_idx - kv_idx) <= sliding_window`). So `sliding_window` 128
/// reads 257 keys, as `UltraBERT`'s `attention_windows[l]` does
/// (`encoder.rs`'s module documentation), not `ModernBERT`'s halved width.
const fn sliding_radius(sliding_window: usize) -> usize {
    sliding_window
}

/// Why no layout was made for a description.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutError {
    /// Not [`ModelFormat::EncoderMultiHead`].
    Format,
    /// The description names a question set that `sets` does not give, or
    /// gives one it does not name, so a head would have no name or no width.
    Sets,
}

impl LayoutError {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            LayoutError::Format => "redeye-model-layout-format",
            LayoutError::Sets => "redeye-model-layout-sets",
        }
    }
}

/// The names and widths of the heads a description's checkpoint holds: `v1`
/// for `sets.v1`, then `a2` for `sets.a2`, each as wide as its set's
/// questions.
///
/// # Errors
///
/// [`LayoutError::Format`] for a format other than
/// [`ModelFormat::EncoderMultiHead`]; [`LayoutError::Sets`] unless the
/// description's question sets are exactly the digests of `sets`'s.
pub fn released_heads(
    fields: &ModelFieldsV3,
    sets: EncoderSets<'_>,
) -> Result<Vec<(&'static str, DigestBytes, usize)>, LayoutError> {
    if fields.v2.format != ModelFormat::EncoderMultiHead {
        return Err(LayoutError::Format);
    }
    let mut heads = alloc::vec![(V1_HEAD, sets.v1.digest(), sets.v1.questions().len())];
    if let Some(a2) = sets.a2 {
        heads.push((A2_HEAD, a2.digest(), a2.questions().len()));
    }
    let named = &fields.v2.question_sets;
    if named.len() != heads.len()
        || !heads.iter().all(|(_, set, _)| named.contains(set))
        || !named
            .iter()
            .all(|set| heads.iter().any(|(_, head, _)| head == set))
    {
        return Err(LayoutError::Sets);
    }
    Ok(heads)
}

/// The released encoders' checkpoint layout over `config`, its heads named
/// and sized by `heads` (from [`released_heads`]), its linear weights read
/// each by its own type.
#[must_use]
pub fn released_layout<'a>(
    config: EncoderConfig,
    heads: &'a [NamedHeadLayout<'a>],
) -> MultiHeadLayout<'a> {
    let trunk = config.hidden_size;
    MultiHeadLayout {
        encoder: EncoderLayout {
            config,
            mode: WeightLoadMode::Auto,
            linear_bias: false,
            embedding_norm: false,
            first_attn_norm: true,
        },
        trunk: Some(trunk),
        heads,
        head_norm_eps: HEAD_NORM_EPS,
    }
}

/// `heads` as the loader's named linear heads.
#[must_use]
pub fn head_layouts(heads: &[(&'static str, DigestBytes, usize)]) -> Vec<NamedHeadLayout<'static>> {
    heads
        .iter()
        .map(|&(name, _, outputs)| NamedHeadLayout {
            name,
            head: HeadLayout::Linear { outputs },
        })
        .collect()
}

// --- the reader ---------------------------------------------------------
//
// Two passes, and no figure chosen here: every bound below derives from the
// closed lists.
//
// 1. `scan` reads the whole file once, keeping nothing of it: every value's
//    syntax, every root key's group, a duplicate among the closed lists, and
//    where each read key's value starts.
// 2. Each read key's value is then read where it starts, as the one kind its
//    key takes.
//
// What the reader keeps is the read keys' values: a string no longer than
// the longest one a read key accepts, and one flag per layer. Its work is
// one pass over bytes the caller holds, so the file's length is not a
// bound: the description pins the file by its digest, read first.

/// The deepest a value nests in the shapes the closed lists hold: the file
/// (1), `rope_parameters` (2), one layer type's parameters (3) and their
/// values (4). It bounds the reader's recursion, which the file's length
/// does not.
const DEPTH_MAX: usize = 4;

/// The longest key the reader matches, in bytes (`max_position_embeddings`;
/// a test derives it from the lists). A longer key is unknown, so no more of
/// a key than this is kept.
const KEY_BYTES_MAX: usize = 23;

/// `model_type`'s one value.
const MODEL_TYPE: &str = "ultrabert";
/// `hidden_act`'s one value.
const HIDDEN_ACT: &str = "silu";
/// A `redeye_base_v1` file's `model_type`.
const REDEYE_BASE_TYPE: &str = "redeye_base_v1";
/// A `redeye_base_v1` file's `hidden_act`.
const GELU: &str = "gelu";
/// A `redeye_base_v1` file's `norm_type`.
const LAYER_NORM: &str = "layer_norm";
/// A sliding layer, in `layer_types` and as a key of `rope_parameters`.
const SLIDING: &str = "sliding_attention";
/// A full layer, in `layer_types` and as a key of `rope_parameters`.
const FULL: &str = "full_attention";
/// One layer type's `RoPE` base.
const ROPE_THETA: &str = "rope_theta";
/// One layer type's `RoPE` kind.
const ROPE_TYPE: &str = "rope_type";
/// The one `RoPE` kind.
const ROPE_DEFAULT: &str = "default";

/// Every string a read key accepts as its value: the list the test derives
/// `VALUE_BYTES_MAX` from.
#[cfg(test)]
const ACCEPTED_STRINGS: [&str; 8] = [
    MODEL_TYPE,
    HIDDEN_ACT,
    SLIDING,
    FULL,
    ROPE_DEFAULT,
    REDEYE_BASE_TYPE,
    GELU,
    LAYER_NORM,
];

/// The longest of `ACCEPTED_STRINGS`, in bytes (`sliding_attention`; a
/// test derives it). A longer value is refused by its key, so no more of a
/// value than this is kept.
const VALUE_BYTES_MAX: usize = 17;

/// The most keys one reader reads: the longer of its two closed lists.
const READ_KEYS: usize = if ConfigKey::ALL.len() > ConfigKey::REDEYE_BASE.len() {
    ConfigKey::ALL.len()
} else {
    ConfigKey::REDEYE_BASE.len()
};

/// A string's bytes after its escapes, kept up to `N`, and its whole length.
struct Short<const N: usize> {
    kept: [u8; N],
    len: usize,
}

impl<const N: usize> Short<N> {
    /// The string, if it was kept whole.
    fn text(&self) -> Option<&str> {
        self.kept
            .get(..self.len)
            .and_then(|kept| core::str::from_utf8(kept).ok())
    }
}

/// A root key's group.
enum Group {
    Read(usize),
    Ignored(usize),
    Unknown(usize),
}

fn group(key: &Short<KEY_BYTES_MAX>, keys: &[ConfigKey]) -> Group {
    let Some(text) = key.text() else {
        return Group::Unknown(key.len);
    };
    if let Some(at) = keys.iter().position(|k| k.key() == text) {
        return Group::Read(at);
    }
    if let Some(at) = IGNORED_KEYS.iter().position(|(k, _)| *k == text) {
        return Group::Ignored(at);
    }
    Group::Unknown(key.len)
}

struct Parser<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Parser<'a> {
    /// The first pass: where each of `keys`'s values starts.
    fn scan(
        bytes: &'a [u8],
        keys: &[ConfigKey],
    ) -> Result<[Option<usize>; READ_KEYS], ConfigError> {
        let mut p = Parser { bytes, at: 0 };
        let mut read = [None; READ_KEYS];
        let mut ignored = [false; IGNORED_KEYS.len()];
        let mut unknown = None;
        p.space();
        p.literal(b"{")?;
        p.space();
        if p.peek() == Some(b'}') {
            p.step();
        } else {
            loop {
                p.space();
                let key = p.string::<KEY_BYTES_MAX>()?;
                p.space();
                p.literal(b":")?;
                p.space();
                match group(&key, keys) {
                    Group::Read(at) => {
                        let slot = read.get_mut(at).ok_or(ConfigError::Syntax)?;
                        if slot.is_some() {
                            return Err(ConfigError::Duplicate);
                        }
                        *slot = Some(p.at);
                    }
                    Group::Ignored(at) => {
                        let slot = ignored.get_mut(at).ok_or(ConfigError::Syntax)?;
                        if *slot {
                            return Err(ConfigError::Duplicate);
                        }
                        *slot = true;
                    }
                    Group::Unknown(len) => {
                        unknown.get_or_insert(len);
                    }
                }
                p.skip(2)?;
                p.space();
                match p.bump() {
                    Some(b',') => {}
                    Some(b'}') => break,
                    _ => return Err(ConfigError::Syntax),
                }
            }
        }
        p.space();
        if p.at != bytes.len() {
            return Err(ConfigError::Syntax);
        }
        match unknown {
            Some(len) => Err(ConfigError::UnknownKey { len }),
            None => Ok(read),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.at).copied()
    }

    fn step(&mut self) {
        self.at = self.at.saturating_add(1);
    }

    fn bump(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.step();
        Some(byte)
    }

    fn space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.step();
        }
    }

    fn literal(&mut self, word: &[u8]) -> Result<(), ConfigError> {
        let end = self.at.checked_add(word.len()).ok_or(ConfigError::Syntax)?;
        if self.bytes.get(self.at..end) != Some(word) {
            return Err(ConfigError::Syntax);
        }
        self.at = end;
        Ok(())
    }

    /// One value, its syntax checked and nothing kept.
    fn skip(&mut self, depth: usize) -> Result<(), ConfigError> {
        if depth > DEPTH_MAX {
            return Err(ConfigError::Syntax);
        }
        self.space();
        match self.peek().ok_or(ConfigError::Syntax)? {
            b'{' => self.skip_items(depth, b'}', true),
            b'[' => self.skip_items(depth, b']', false),
            b'"' => self.string::<0>().map(|_| ()),
            b't' => self.literal(b"true"),
            b'f' => self.literal(b"false"),
            b'n' => self.literal(b"null"),
            _ => self.number().map(|_| ()),
        }
    }

    /// An object's members (`keyed`) or an array's items, from the opening
    /// byte to `close`.
    fn skip_items(&mut self, depth: usize, close: u8, keyed: bool) -> Result<(), ConfigError> {
        self.step();
        self.space();
        if self.peek() == Some(close) {
            self.step();
            return Ok(());
        }
        loop {
            if keyed {
                self.space();
                self.string::<0>()?;
                self.space();
                self.literal(b":")?;
            }
            self.skip(depth.saturating_add(1))?;
            self.space();
            match self.bump() {
                Some(b',') => {}
                Some(byte) if byte == close => return Ok(()),
                _ => return Err(ConfigError::Syntax),
            }
        }
    }

    /// A string: the escapes `\"`, `\\`, `\/`, `\b`, `\f`, `\n`, `\r`, `\t`
    /// and `\uXXXX` outside the surrogates; no control byte; UTF-8 whole.
    /// Its first `N` bytes after the escapes are kept, and its whole length
    /// counted.
    fn string<const N: usize>(&mut self) -> Result<Short<N>, ConfigError> {
        self.literal(b"\"")?;
        let mut out = Short {
            kept: [0; N],
            len: 0,
        };
        loop {
            let byte = self.bump().ok_or(ConfigError::Syntax)?;
            let c = match byte {
                b'"' => return Ok(out),
                b'\\' => match self.bump().ok_or(ConfigError::Syntax)? {
                    b'"' => '"',
                    b'\\' => '\\',
                    b'/' => '/',
                    b'b' => '\u{8}',
                    b'f' => '\u{c}',
                    b'n' => '\n',
                    b'r' => '\r',
                    b't' => '\t',
                    b'u' => self.hex()?,
                    _ => return Err(ConfigError::Syntax),
                },
                0..=0x1f => return Err(ConfigError::Syntax),
                _ => {
                    let start = self.at.saturating_sub(1);
                    let width = utf8_width(byte).ok_or(ConfigError::Syntax)?;
                    let end = start.checked_add(width).ok_or(ConfigError::Syntax)?;
                    let piece = self
                        .bytes
                        .get(start..end)
                        .and_then(|piece| core::str::from_utf8(piece).ok())
                        .ok_or(ConfigError::Syntax)?;
                    self.at = end;
                    piece.chars().next().ok_or(ConfigError::Syntax)?
                }
            };
            let mut buffer = [0_u8; 4];
            let encoded = c.encode_utf8(&mut buffer).as_bytes();
            let end = out
                .len
                .checked_add(encoded.len())
                .ok_or(ConfigError::Syntax)?;
            if let Some(slot) = out.kept.get_mut(out.len..end) {
                slot.copy_from_slice(encoded);
            }
            out.len = end;
        }
    }

    fn hex(&mut self) -> Result<char, ConfigError> {
        let mut code = 0_u32;
        for _ in 0..4 {
            let digit = char::from(self.bump().ok_or(ConfigError::Syntax)?)
                .to_digit(16)
                .ok_or(ConfigError::Syntax)?;
            code = code.saturating_mul(16).saturating_add(digit);
        }
        char::from_u32(code).ok_or(ConfigError::Syntax)
    }

    /// A number as JSON spells one: `-? (0 | [1-9][0-9]*) (. [0-9]+)?
    /// ([eE] [+-]? [0-9]+)?`. Its text is a part of the file: nothing is
    /// kept.
    fn number(&mut self) -> Result<&'a str, ConfigError> {
        let start = self.at;
        if self.peek() == Some(b'-') {
            self.step();
        }
        match self.peek() {
            Some(b'0') => self.step(),
            Some(b'1'..=b'9') => self.digits(),
            _ => return Err(ConfigError::Syntax),
        }
        if self.peek() == Some(b'.') {
            self.step();
            self.digits_at_least_one()?;
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.step();
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.step();
            }
            self.digits_at_least_one()?;
        }
        self.bytes
            .get(start..self.at)
            .and_then(|text| core::str::from_utf8(text).ok())
            .ok_or(ConfigError::Syntax)
    }

    fn digits(&mut self) {
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.step();
        }
    }

    fn digits_at_least_one(&mut self) -> Result<(), ConfigError> {
        if !matches!(self.peek(), Some(b'0'..=b'9')) {
            return Err(ConfigError::Syntax);
        }
        self.digits();
        Ok(())
    }

    /// The value here, if it is a string: its first `N` bytes kept
    /// ([`Short::text`] is `None` for a longer one).
    fn short_string<const N: usize>(&mut self) -> Option<Short<N>> {
        if self.peek() != Some(b'"') {
            return None;
        }
        self.string::<N>().ok()
    }

    /// The value here, if it is a number.
    fn number_here(&mut self) -> Option<&'a str> {
        if !matches!(self.peek(), Some(b'-' | b'0'..=b'9')) {
            return None;
        }
        self.number().ok()
    }

    /// One object, read member by member: each key, then `member` reads its
    /// value; the value is not an object, and `member`'s own refusal, are
    /// `not_object` and what `member` returns.
    fn members(
        &mut self,
        not_object: ConfigError,
        mut member: impl FnMut(&mut Self, &Short<KEY_BYTES_MAX>) -> Result<(), ConfigError>,
    ) -> Result<(), ConfigError> {
        if self.peek() != Some(b'{') {
            return Err(not_object);
        }
        self.step();
        self.space();
        if self.peek() == Some(b'}') {
            self.step();
            return Ok(());
        }
        loop {
            self.space();
            let key = self.string::<KEY_BYTES_MAX>()?;
            self.space();
            self.literal(b":")?;
            self.space();
            member(self, &key)?;
            self.space();
            match self.bump() {
                Some(b',') => {}
                Some(b'}') => return Ok(()),
                _ => return Err(ConfigError::Syntax),
            }
        }
    }
}

/// How many bytes a UTF-8 sequence opened by `first` takes.
const fn utf8_width(first: u8) -> Option<usize> {
    match first {
        0x00..=0x7f => Some(1),
        0xc2..=0xdf => Some(2),
        0xe0..=0xef => Some(3),
        0xf0..=0xf4 => Some(4),
        _ => None,
    }
}

/// The second pass: each read key's value, read where it starts.
struct Found<'a> {
    bytes: &'a [u8],
    keys: &'static [ConfigKey],
    at: [Option<usize>; READ_KEYS],
}

impl<'a> Found<'a> {
    fn value(&self, key: ConfigKey) -> Result<Parser<'a>, ConfigError> {
        let at = self
            .keys
            .iter()
            .position(|k| *k == key)
            .and_then(|place| self.at.get(place).copied().flatten())
            .ok_or(ConfigError::Missing(key))?;
        Ok(Parser {
            bytes: self.bytes,
            at,
        })
    }

    fn string_is(&self, key: ConfigKey, want: &str) -> Result<(), ConfigError> {
        let mut p = self.value(key)?;
        match p.short_string::<VALUE_BYTES_MAX>() {
            Some(text) if text.text() == Some(want) => Ok(()),
            _ => Err(ConfigError::Unsupported(key)),
        }
    }

    fn false_is(&self, key: ConfigKey) -> Result<(), ConfigError> {
        self.value(key)?
            .literal(b"false")
            .map_err(|_| ConfigError::Unsupported(key))
    }

    fn true_is(&self, key: ConfigKey) -> Result<(), ConfigError> {
        self.value(key)?
            .literal(b"true")
            .map_err(|_| ConfigError::Unsupported(key))
    }

    /// A count: a JSON number that `usize` reads (digits only: no sign,
    /// fraction or exponent; JSON writes no `+`), nonzero.
    fn count(&self, key: ConfigKey) -> Result<usize, ConfigError> {
        self.value(key)?
            .number_here()
            .and_then(|text| text.parse::<usize>().ok())
            .filter(|n| *n > 0)
            .ok_or(ConfigError::Unsupported(key))
    }

    /// A positive finite binary32 value.
    fn positive(&self, key: ConfigKey) -> Result<f32, ConfigError> {
        self.value(key)?
            .number_here()
            .and_then(positive_number)
            .ok_or(ConfigError::Unsupported(key))
    }

    /// One flag per layer, true for a sliding layer: exactly `layers` of
    /// them, so what is kept is no longer than the layer count.
    fn layer_types(&self, layers: usize) -> Result<Vec<bool>, ConfigError> {
        let key = ConfigKey::LayerTypes;
        let unsupported = ConfigError::Unsupported(key);
        let mut p = self.value(key)?;
        p.literal(b"[").map_err(|_| unsupported)?;
        let mut types = Vec::new();
        loop {
            p.space();
            let sliding = match p
                .short_string::<VALUE_BYTES_MAX>()
                .as_ref()
                .and_then(Short::text)
            {
                Some(SLIDING) => true,
                Some(FULL) => false,
                _ => return Err(unsupported),
            };
            if types.len() == layers {
                return Err(unsupported);
            }
            types.try_reserve(1).map_err(|_| unsupported)?;
            types.push(sliding);
            p.space();
            match p.bump() {
                Some(b',') => {}
                Some(b']') => break,
                _ => return Err(ConfigError::Syntax),
            }
        }
        if types.len() == layers {
            Ok(types)
        } else {
            Err(unsupported)
        }
    }

    /// The full and the sliding layers' `RoPE` bases. The object holds
    /// exactly the two layer types; another key in it is unknown.
    fn rope(&self) -> Result<(f32, f32), ConfigError> {
        let unsupported = ConfigError::Unsupported(ConfigKey::RopeParameters);
        let mut sliding = None;
        let mut full = None;
        self.value(ConfigKey::RopeParameters)?
            .members(unsupported, |p, name| {
                let slot = match name.text() {
                    Some(SLIDING) => &mut sliding,
                    Some(FULL) => &mut full,
                    _ => return Err(ConfigError::UnknownKey { len: name.len }),
                };
                if slot.is_some() {
                    return Err(ConfigError::Duplicate);
                }
                *slot = Some(rope_base(p, unsupported)?);
                Ok(())
            })?;
        full.zip(sliding).ok_or(unsupported)
    }
}

/// One layer type's parameters: exactly `rope_theta`, positive and finite,
/// and `rope_type` `default`; another key is unknown.
fn rope_base(p: &mut Parser<'_>, unsupported: ConfigError) -> Result<f32, ConfigError> {
    let mut theta = None;
    let mut default = false;
    p.members(unsupported, |p, parameter| {
        match parameter.text() {
            Some(ROPE_THETA) => {
                if theta.is_some() {
                    return Err(ConfigError::Duplicate);
                }
                theta = Some(
                    p.number_here()
                        .and_then(positive_number)
                        .ok_or(unsupported)?,
                );
            }
            Some(ROPE_TYPE) => {
                if default {
                    return Err(ConfigError::Duplicate);
                }
                let kind = p.short_string::<VALUE_BYTES_MAX>();
                if kind.as_ref().and_then(Short::text) != Some(ROPE_DEFAULT) {
                    return Err(unsupported);
                }
                default = true;
            }
            _ => {
                return Err(ConfigError::UnknownKey { len: parameter.len });
            }
        }
        Ok(())
    })?;
    theta.filter(|_| default).ok_or(unsupported)
}

/// A JSON number's text as a positive finite binary32 value.
fn positive_number(text: &str) -> Option<f32> {
    let wide = text.parse::<f64>().ok()?;
    #[allow(
        clippy::cast_possible_truncation,
        reason = "binary32 is the encoder's own arithmetic: the nearest value, as the lab's harness reads it"
    )]
    let narrow = wide as f32;
    (narrow.is_finite() && narrow > 0.0).then_some(narrow)
}

#[cfg(test)]
mod tests {
    use super::{
        ACCEPTED_STRINGS, ConfigKey, FULL, IGNORED_KEYS, KEY_BYTES_MAX, ROPE_THETA, ROPE_TYPE,
        SLIDING, VALUE_BYTES_MAX,
    };

    /// The two kept lengths are the lists' longest, not chosen figures.
    #[test]
    fn the_kept_lengths_are_the_closed_lists_longest() {
        let keys = ConfigKey::ALL
            .iter()
            .chain(ConfigKey::REDEYE_BASE.iter())
            .map(|k| k.key())
            .chain(IGNORED_KEYS.iter().map(|(k, _)| *k))
            .chain([SLIDING, FULL, ROPE_THETA, ROPE_TYPE]);
        assert_eq!(keys.map(str::len).max(), Some(KEY_BYTES_MAX));
        assert_eq!(
            ACCEPTED_STRINGS.iter().map(|s| s.len()).max(),
            Some(VALUE_BYTES_MAX)
        );
    }
}
