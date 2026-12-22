//! Encoder checkpoint checks. `verify_shards` checks the
//! shard digests before parsing. The caller loads a model and can
//! submit it to a separate admission API that requires a bit-exact
//! golden self-test.
//!
//! **Dormant**, like the rest of the encoder runtime: nothing selects it and
//! no image links it; its tests use synthetic weights only.
//!
//! # The order
//!
//! 1. [`verify_shards`]: the shards are as many as the [`ShardManifest`]'s
//!    digests (one to `SAFETENSORS_SHARDS_MAX`), and each shard's SHA-256
//!    ([`shard_digest`], `redeye_core::hash::sha256::sha256`) is the manifest's at
//!    its position, in order. The first shard that differs is refused as
//!    `DigestMismatch { shard }` before any shard is parsed, so a header is
//!    never read from bytes the manifest does not name. Only then is the
//!    [`ShardSet`] parsed, and the whole checkpoint held to the
//!    pre-quantized pairing ([`check_q8_pairs`]).
//! 2. The caller maps the tensors to a model (for example with
//!    [`crate::encoder::load_linear_as`]).
//! 3. [`admit_multi_head`] or [`admit_option_model`]: `k.enter()` first, then
//!    every [`GoldenSelfTest`] of the probe is run through the backend `k`
//!    (the same `_with_q8` passes inference uses), and every output's binary32
//!    bits (`f32::to_bits`) must equal the pinned ones. Only then is the
//!    model returned, sealed in [`AdmittedMultiHead`] or
//!    [`AdmittedOptionModel`]; on any refusal the model is dropped and no
//!    handle to it is returned.
//!
//! # One sealed entry point
//!
//! The three steps above are separate calls, so nothing in their types
//! ties an [`AdmittedMultiHead`] to shards that passed [`verify_shards`].
//! [`load_and_admit_multi_head`] and [`load_and_admit_option_model`] are the
//! one call that does all three, in order, over shard bytes the caller hands
//! over ([`Vec<u8>`], owned: no other handle can change them between the
//! digest and the load):
//!
//! 1. the probe is held to the layout first: every head of a multi-head
//!    layout pinned by a `ClassifierHead` test, and an option model's
//!    scorer pinned by `OptionScore` tests over at least two different
//!    options (`ProbeCoverage` otherwise, an empty probe included);
//! 2. [`verify_shards`]: the count, every digest, then the parse and
//!    [`check_q8_pairs`];
//! 3. every parameter read from the verified set by the layout, each linear
//!    layer only through [`load_linear_as`] or [`load_linear_slice_as`],
//!    every norm through [`load_vector`], and every tensor the checkpoint
//!    holds read (`UnreadTensors` otherwise), a fused weight to its last
//!    row (`Encoder(Shape)` for rows past its parts);
//! 4. [`admit_multi_head`] or [`admit_option_model`] through the backend.
//!
//! Only then is the model sealed, with the backend it was admitted under,
//! in an [`AdmittedMultiHeadEncoder`] or [`AdmittedOptionEncoder`]. Neither
//! has a public constructor, a `Clone`, or a way out of its seal, and each
//! runs every pass through the backend it holds, so its outputs can only be
//! the ones the self-test checked that backend computes. (The probe-only
//! [`admit_multi_head`] and [`admit_option_model`] are unchanged, and the
//! handles they return are other types.)
//!
//! The tensor names are this crate's (see [`EncoderLayout`]): a converter
//! writes a trained checkpoint under them; nothing here reads another
//! naming.
//!
//! The pinned bits are those of the Q8 profile `q8-i32-sequential-v1`
//! ([`crate::quant_i8::Q8_PROFILE`]) and the crate's correctly rounded
//! primitives; every backend that keeps the seam's contract gives them, so
//! one probe admits a model under `ScalarQ8` and under a SIMD backend alike.
//!
//! # What it proves, and what it does not
//!
//! The digests prove the bytes are the ones the manifest names; the
//! self-test proves this build, on this backend, computes the pinned outputs
//! from them. Neither proves the manifest or the probe is genuine: both must
//! come from where the checkpoint's authority does (compiled in, or signed),
//! never from beside the shards. A self-test also covers only the outputs
//! it pins; it is a check that the whole pipeline is the one expected, not
//! a proof of every input.

/// Every head's logits, and every token's `X-Ray` logits when asked, from
/// one encoder pass ([`AdmittedMultiHeadEncoder::score_with_xray`]).
pub type HeadsAndXRay = (Vec<Vec<f32>>, Option<Vec<f32>>);

use alloc::string::String;
use alloc::vec::Vec;

use redeye_core::bounds::encoder::{ENCODER_OPTIONS_MAX, SAFETENSORS_SHARDS_MAX};
use redeye_core::hash::sha256::{SHA256_BYTES, sha256};

use crate::encoder::{
    AffineNorm, ClassifierHead, EncoderArch, EncoderConfig, EncoderError, EncoderLayer,
    EncoderModel, EncoderWeights, HeadTrunk, LoopConfig, MAX_RECURRENT_LOOPS, MultiHeadClassifier,
    MultiHeadModel, NamedHead, OptionHead, OptionModel, Projection, Q8_SCALE_SUFFIX,
    RedeyeBaseLayerNorms, RedeyeBaseNorms, WeightLoadMode, check_q8_pairs, check_q8_pairs_owned,
    load_linear_as, load_linear_slice_as, load_vector,
};
use crate::exec::Executor;
use crate::quant_i8::{LinearLayer, Q8Kernels, Q8Matrix};
use crate::safetensors::{Dtype, OwnedShardSet, SafetensorsError, ShardSet};

/// Every way admission refuses, by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BundleError {
    /// No shard, more than `SAFETENSORS_SHARDS_MAX`, or not as many shards
    /// as the manifest names digests.
    ShardCount,
    /// The shard at this position is not the bytes the manifest names
    /// (a changed bit, a wrong file, or the right files in the wrong order).
    DigestMismatch {
        /// Its position, from zero.
        shard: usize,
    },
    /// The checkpoint, its pairing, a load or a self-test pass refused (a
    /// refusing backend is `Encoder(Kernel)`).
    Encoder(EncoderError),
    /// A probe with no test, a test this kind of model cannot run, or an
    /// output of another length than its pinned bits.
    SelfTestShape,
    /// An output's bits differ from the pinned ones: the first such output.
    SelfTestMismatch {
        /// Its position among the probe's pinned values, the tests in order
        /// and each test's values in order.
        index: usize,
        /// The pinned binary32 bits.
        expected_bits: u32,
        /// The bits computed.
        got_bits: u32,
    },
    /// A probe that leaves part of the model unpinned: a
    /// head of the layout no `ClassifierHead` test names, or an option
    /// model's scorer pinned over fewer than two different options; an empty
    /// probe is one.
    ProbeCoverage,
    /// A layout the loader cannot read by name: a head name that is empty or
    /// holds a byte other than an ASCII letter, digit, `_` or `-`.
    Layout,
    /// The checkpoint holds tensors the layout does not read: every tensor
    /// of a checkpoint admitted whole is read, none ignored (and a fused
    /// weight with rows past its parts is refused as `Encoder(Shape)`).
    UnreadTensors {
        /// The tensors the shards hold.
        held: usize,
        /// The distinct tensors the layout read.
        read: usize,
    },
}

impl From<EncoderError> for BundleError {
    fn from(e: EncoderError) -> BundleError {
        BundleError::Encoder(e)
    }
}

/// The SHA-256 of every shard of one checkpoint, in the order the shards
/// are given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardManifest<'a> {
    /// One digest per shard.
    pub expected_sha256: &'a [[u8; SHA256_BYTES]],
}

/// The digest a [`ShardManifest`] pins for one shard: SHA-256 of its bytes.
#[must_use]
pub fn shard_digest(shard: &[u8]) -> [u8; SHA256_BYTES] {
    sha256(shard)
}

/// The checkpoint the manifest names: every shard's digest checked, in
/// order, before any is parsed; then the [`ShardSet`] and
/// [`check_q8_pairs`].
///
/// # Errors
///
/// `ShardCount` for no shard, more than `SAFETENSORS_SHARDS_MAX`, or a count
/// other than the manifest's, before any digest; `DigestMismatch` for the
/// first shard whose digest differs, before any parse; `Encoder(Safetensors)`
/// from the parse; `Encoder` from [`check_q8_pairs`].
pub fn verify_shards<'a>(
    shards: &'a [&'a [u8]],
    manifest: &ShardManifest<'_>,
) -> Result<ShardSet<'a>, BundleError> {
    if shards.is_empty()
        || shards.len() > SAFETENSORS_SHARDS_MAX
        || shards.len() != manifest.expected_sha256.len()
    {
        return Err(BundleError::ShardCount);
    }
    for (shard, (bytes, want)) in shards.iter().zip(manifest.expected_sha256).enumerate() {
        if shard_digest(bytes) != *want {
            return Err(BundleError::DigestMismatch { shard });
        }
    }
    let set = ShardSet::parse(shards).map_err(EncoderError::Safetensors)?;
    check_q8_pairs(&set)?;
    Ok(set)
}

/// What one self-test pins: the outputs of one pass, as binary32 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelfTestTarget<'a> {
    /// The pooled vector of the test's tokens
    /// (`EncoderModel::forward_hidden_with_q8`), `hidden_size` values. Either
    /// kind of model.
    PooledHidden(&'a [u32]),
    /// One named head's logits over the pooled vector, through the shared
    /// trunk if there is one (`MultiHeadClassifier::head_logits_with_q8`). A
    /// multi-head model only.
    ClassifierHead {
        /// The head's name.
        head: &'a str,
        /// Its logits' bits, in order.
        expected_bits: &'a [u32],
    },
    /// The score of the test's tokens as a scene against `option_tokens` as
    /// the one cached option (`OptionModel::encode_option_with_q8`, then
    /// `score_scene_against_options_with_q8`). An option model only.
    OptionScore {
        /// The option's tokens.
        option_tokens: &'a [u32],
        /// The score's bits.
        expected_bits: u32,
    },
}

/// One pinned self-test: fixed tokens and the exact bits they give.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GoldenSelfTest<'a> {
    /// The sequence the test encodes (the scene, for an option score).
    pub token_ids: &'a [u32],
    /// The outputs pinned.
    pub target: SelfTestTarget<'a>,
}

/// A multi-head model's probe: at least one test, each `PooledHidden` or
/// `ClassifierHead`, every one run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GoldenProbe<'a> {
    /// The tests, in order.
    pub tests: &'a [GoldenSelfTest<'a>],
}

/// An option model's probe: at least one test, each `PooledHidden` or
/// `OptionScore`, every one run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptionGoldenProbe<'a> {
    /// The tests, in order.
    pub tests: &'a [GoldenSelfTest<'a>],
}

/// `got`'s bits against `want`'s, the first difference named at its
/// position after `offset`; returns the offset past them.
fn compare(got: &[f32], want: &[u32], offset: usize) -> Result<usize, BundleError> {
    if got.len() != want.len() {
        return Err(BundleError::SelfTestShape);
    }
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if g.to_bits() != *w {
            return Err(BundleError::SelfTestMismatch {
                index: offset.checked_add(i).ok_or(BundleError::SelfTestShape)?,
                expected_bits: *w,
                got_bits: g.to_bits(),
            });
        }
    }
    offset
        .checked_add(want.len())
        .ok_or(BundleError::SelfTestShape)
}

/// A multi-head model that passed its golden self-test. Sealed: only
/// [`admit_multi_head`] makes one.
#[derive(Debug, PartialEq)]
pub struct AdmittedMultiHead {
    model: MultiHeadModel,
    backend: &'static str,
}

impl AdmittedMultiHead {
    /// The model.
    #[must_use]
    pub fn model(&self) -> &MultiHeadModel {
        &self.model
    }

    /// The model, out of its seal.
    #[must_use]
    pub fn into_inner(self) -> MultiHeadModel {
        self.model
    }

    /// The name of the backend it was admitted under
    /// ([`Q8Kernels::name`]).
    #[must_use]
    pub fn backend(&self) -> &'static str {
        self.backend
    }
}

/// An option model that passed its golden self-test. Sealed: only
/// [`admit_option_model`] makes one.
#[derive(Debug, PartialEq)]
pub struct AdmittedOptionModel {
    model: OptionModel,
    backend: &'static str,
}

impl AdmittedOptionModel {
    /// The model.
    #[must_use]
    pub fn model(&self) -> &OptionModel {
        &self.model
    }

    /// The model, out of its seal.
    #[must_use]
    pub fn into_inner(self) -> OptionModel {
        self.model
    }

    /// The name of the backend it was admitted under
    /// ([`Q8Kernels::name`]).
    #[must_use]
    pub fn backend(&self) -> &'static str {
        self.backend
    }
}

/// Admit a multi-head model: every test of `probe` through `k`, every
/// output's bits the pinned ones.
///
/// # Errors
///
/// `Encoder(Kernel)` from `k.enter()`, before anything else;
/// `SelfTestShape` for a probe with no test or an `OptionScore` test, before
/// any pass; then, test by test, `Encoder` from a pass (`HeadName` for a
/// head the classifier does not hold), `SelfTestShape` for an output of
/// another length, `SelfTestMismatch` for the first output whose bits
/// differ. The model is dropped on every refusal.
pub fn admit_multi_head<K: Q8Kernels + ?Sized>(
    model: MultiHeadModel,
    probe: &GoldenProbe<'_>,
    k: &K,
) -> Result<AdmittedMultiHead, BundleError> {
    k.enter()?;
    if probe.tests.is_empty()
        || probe
            .tests
            .iter()
            .any(|t| matches!(t.target, SelfTestTarget::OptionScore { .. }))
    {
        return Err(BundleError::SelfTestShape);
    }
    let mut offset = 0_usize;
    for test in probe.tests {
        let pooled = model.encoder().forward_hidden_with_q8(test.token_ids, k)?;
        offset = match test.target {
            SelfTestTarget::PooledHidden(want) => compare(&pooled, want, offset)?,
            SelfTestTarget::ClassifierHead {
                head,
                expected_bits,
            } => {
                let logits = model.classifier().head_logits_with_q8(head, &pooled, k)?;
                compare(&logits, expected_bits, offset)?
            }
            SelfTestTarget::OptionScore { .. } => return Err(BundleError::SelfTestShape),
        };
    }
    Ok(AdmittedMultiHead {
        model,
        backend: k.name(),
    })
}

/// Admit an option model: every test of `probe` through `k`, every output's
/// bits the pinned ones.
///
/// # Errors
///
/// `Encoder(Kernel)` from `k.enter()`, before anything else;
/// `SelfTestShape` for a probe with no test or a `ClassifierHead` test,
/// before any pass; then, test by test, `Encoder` from a pass,
/// `SelfTestShape` for an output of another length, `SelfTestMismatch` for
/// the first output whose bits differ. The model is dropped on every
/// refusal.
pub fn admit_option_model<K: Q8Kernels + ?Sized>(
    model: OptionModel,
    probe: &OptionGoldenProbe<'_>,
    k: &K,
) -> Result<AdmittedOptionModel, BundleError> {
    k.enter()?;
    if probe.tests.is_empty()
        || probe
            .tests
            .iter()
            .any(|t| matches!(t.target, SelfTestTarget::ClassifierHead { .. }))
    {
        return Err(BundleError::SelfTestShape);
    }
    let mut offset = 0_usize;
    for test in probe.tests {
        offset = match test.target {
            SelfTestTarget::PooledHidden(want) => {
                let pooled = model.encoder().forward_hidden_with_q8(test.token_ids, k)?;
                compare(&pooled, want, offset)?
            }
            SelfTestTarget::OptionScore {
                option_tokens,
                expected_bits,
            } => {
                let option = model.encode_option_with_q8(option_tokens, k)?;
                let scores = model.score_scene_against_options_with_q8(
                    test.token_ids,
                    core::slice::from_ref(&option),
                    k,
                )?;
                compare(&scores, &[expected_bits], offset)?
            }
            SelfTestTarget::ClassifierHead { .. } => return Err(BundleError::SelfTestShape),
        };
    }
    Ok(AdmittedOptionModel {
        model,
        backend: k.name(),
    })
}

// ---------------------------------------------------------------------------
// The sealed entry point.
// ---------------------------------------------------------------------------

/// What an encoder checkpoint holds besides its configuration: each a fact
/// of the architecture stated here, never inferred from which tensors are
/// present. The names (`{l}` a layer's index, from zero):
///
/// * `embeddings.weight`, `[vocab_size, hidden_size]`, `F32` or `BF16`;
///   `embeddings.norm.weight` if `embedding_norm`;
/// * in every layer: `layers.{l}.attn_norm.weight` (in layer 0 only if
///   `first_attn_norm`); `UltraBERT`'s `layers.{l}.attn.q`, `.attn.k` and
///   `.attn.v`, or `ModernBERT`'s fused `layers.{l}.attn.Wqkv` (the query,
///   key and value rows, in that order); `layers.{l}.attn.Wo`;
///   `layers.{l}.mlp_norm.weight`; `UltraBERT`'s `layers.{l}.mlp.gate` and
///   `.mlp.up`, or `ModernBERT`'s fused `layers.{l}.mlp.Wi` (the gate rows,
///   then the up rows); `layers.{l}.mlp.Wo`;
/// * `final_norm.weight`.
///
/// The configuration's `arch` chooses the separate or the fused names. A
/// linear layer `X` is `X.weight`, read in `mode` (an `I8` weight with its
/// `X.weight.q8_scale`), and `X.bias` if `linear_bias`.
#[derive(Clone, Debug, PartialEq)]
pub struct EncoderLayout {
    /// The encoder's shape.
    pub config: EncoderConfig,
    /// How every linear layer's weight is read.
    pub mode: WeightLoadMode,
    /// Every linear layer of the encoder has a bias, or none has.
    pub linear_bias: bool,
    /// A norm follows the embedding lookup.
    pub embedding_norm: bool,
    /// Layer 0 has a pre-attention norm (every later layer has one).
    pub first_attn_norm: bool,
}

impl EncoderLayout {
    /// `UltraBERT`'s: a bias on every linear layer, no embedding norm, a
    /// pre-attention norm in every layer.
    #[must_use]
    pub fn ultra_bert(config: EncoderConfig, mode: WeightLoadMode) -> EncoderLayout {
        EncoderLayout {
            config,
            mode,
            linear_bias: true,
            embedding_norm: false,
            first_attn_norm: true,
        }
    }

    /// `ModernBERT`'s: no linear bias, an embedding norm, and no
    /// pre-attention norm in layer 0, which reads the embedding norm's
    /// output.
    #[must_use]
    pub fn modern_bert(config: EncoderConfig, mode: WeightLoadMode) -> EncoderLayout {
        EncoderLayout {
            config,
            mode,
            linear_bias: false,
            embedding_norm: true,
            first_attn_norm: false,
        }
    }

    /// `RedeyeBaseV1`'s layout ([`EncoderArch::RedeyeBaseV1`]): no bias on
    /// the linear layers, an embedding norm, and every layer's attention
    /// norm. Its tensors are read by the trainer's names, not the other
    /// two's (see [`REDEYE_BASE_TENSORS`]).
    #[must_use]
    pub fn redeye_base(config: EncoderConfig, mode: WeightLoadMode) -> EncoderLayout {
        EncoderLayout {
            config,
            mode,
            linear_bias: false,
            embedding_norm: true,
            first_attn_norm: true,
        }
    }
}

/// `RedeyeBaseV1`'s tensors, as its trainer exports them: the embeddings
/// (`[vocab, hidden]`, binary32), the affine norms' `.weight` and `.bias`
/// (binary32), and each layer's four linear layers (`.weight`, `I8` with a
/// `.weight.q8_scale` or binary32, biasless), `{l}` a layer's index:
///
/// * `tok_emb.weight`, `emb_norm`, `final_norm`;
/// * `layers.{l}.attn_norm`, `layers.{l}.ffn_norm`, and the per-head
///   `layers.{l}.q_norm` and `layers.{l}.k_norm` (`[head_dim]`);
/// * `layers.{l}.qkv` (`[3 * hidden, hidden]`: query, key and value rows in
///   that order), `layers.{l}.wo` (`[hidden, hidden]`), `layers.{l}.wi`
///   (`[2 * intermediate, hidden]`: gate rows, then up rows) and
///   `layers.{l}.wo_ffn` (`[hidden, intermediate]`).
pub const REDEYE_BASE_TENSORS: [&str; 3] = ["tok_emb.weight", "emb_norm", "final_norm"];

/// One classifier head's shape. Every linear layer of a head has a bias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadLayout {
    /// `heads.{name}`: one linear layer to `outputs`.
    Linear {
        /// Its logits.
        outputs: usize,
    },
    /// `heads.{name}.norm` (an affine `LayerNorm`), `heads.{name}.first` to
    /// `inner`, the GELU, and `heads.{name}.second` to `outputs`.
    Mlp {
        /// The first layer's width.
        inner: usize,
        /// Its logits.
        outputs: usize,
    },
}

/// A head's name and shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NamedHeadLayout<'a> {
    /// Its name: ASCII letters, digits, `_` and `-`, nonempty; the
    /// probe's `ClassifierHead` tests name it.
    pub name: &'a str,
    /// Its shape.
    pub head: HeadLayout,
}

/// A multi-head checkpoint: the encoder, an optional shared trunk
/// (`trunk.dense`, a linear layer to the trunk's width with a bias, and
/// `trunk.norm`, an affine `LayerNorm`; `UltraBERT`'s unified `V1+A2`), and
/// the heads in order, each reading the trunk's output or the pooled
/// vector.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiHeadLayout<'a> {
    /// The encoder.
    pub encoder: EncoderLayout,
    /// The shared trunk's width, if there is one.
    pub trunk: Option<usize>,
    /// The heads, in order.
    pub heads: &'a [NamedHeadLayout<'a>],
    /// Every head norm's epsilon, the trunk's included.
    pub head_norm_eps: f32,
}

/// An option-model checkpoint: the encoder and the option head,
/// `head.scene` and `head.option` (each `.norm`, `.first` to its inner
/// width and `.second` to `proj`), `head.scorer.0` (`proj` by `4 * proj`)
/// and `head.scorer.1` (one by `proj`), every linear layer with a bias.
#[derive(Clone, Debug, PartialEq)]
pub struct OptionLayout {
    /// The encoder.
    pub encoder: EncoderLayout,
    /// The projection width.
    pub proj: usize,
    /// The scene projection's inner width.
    pub scene_inner: usize,
    /// The option projection's inner width.
    pub option_inner: usize,
    /// The projections' norms' epsilon and the parameter-free norms'.
    pub head_norm_eps: f32,
}

/// The longest `layers.{l}.` prefix: seven bytes, a `usize` in decimal and
/// the dot.
const LAYER_PREFIX_BYTES: usize = 7 + 20 + 1;

/// The parts joined, allocated fallibly.
fn joined(parts: &[&str]) -> Result<String, EncoderError> {
    let len = parts
        .iter()
        .try_fold(0_usize, |n, p| n.checked_add(p.len()))
        .ok_or(EncoderError::Bound)?;
    let mut name = String::new();
    name.try_reserve_exact(len)
        .map_err(|_| EncoderError::Resource)?;
    for p in parts {
        name.push_str(p);
    }
    Ok(name)
}

/// `layers.{l}.{rest}`, allocated fallibly before it is written.
fn layer_name(l: usize, rest: &str) -> Result<String, EncoderError> {
    use core::fmt::Write as _;
    let mut name = String::new();
    name.try_reserve_exact(LAYER_PREFIX_BYTES.saturating_add(rest.len()))
        .map_err(|_| EncoderError::Resource)?;
    write!(name, "layers.{l}.{rest}").map_err(|_| EncoderError::Resource)?;
    Ok(name)
}

/// Whether every head's name is one the loader reads by name.
fn head_names_admitted(heads: &[NamedHeadLayout<'_>]) -> bool {
    heads.iter().all(|h| {
        !h.name.is_empty()
            && h.name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    })
}

/// The parameters of one verified set, by name, every name read noted.
struct Reader<'s, 'a> {
    set: &'s ShardSet<'a>,
    mode: WeightLoadMode,
    read: Vec<String>,
}

impl Reader<'_, '_> {
    fn note(&mut self, name: String) -> Result<(), EncoderError> {
        self.read
            .try_reserve(1)
            .map_err(|_| EncoderError::Resource)?;
        self.read.push(name);
        Ok(())
    }

    fn vector(&mut self, name: String, len: usize) -> Result<Vec<f32>, EncoderError> {
        let v = load_vector(self.set, &name, len)?;
        self.note(name)?;
        Ok(v)
    }

    /// The weight read, its scale if it was `I8`, and its bias.
    fn noted(
        &mut self,
        weight: String,
        q8: bool,
        bias: Option<String>,
    ) -> Result<(), EncoderError> {
        if q8 {
            let scale = joined(&[&weight, Q8_SCALE_SUFFIX])?;
            self.note(scale)?;
        }
        self.note(weight)?;
        if let Some(b) = bias {
            self.note(b)?;
        }
        Ok(())
    }

    fn bias_of(base: &str, bias: bool) -> Result<Option<String>, EncoderError> {
        if bias {
            joined(&[base, ".bias"]).map(Some)
        } else {
            Ok(None)
        }
    }

    /// `{base}.weight`, `rows` by `cols`, and `{base}.bias` with `bias`.
    fn linear(
        &mut self,
        base: &str,
        bias: bool,
        rows: usize,
        cols: usize,
    ) -> Result<LinearLayer, EncoderError> {
        let weight = joined(&[base, ".weight"])?;
        let bias = Reader::bias_of(base, bias)?;
        let layer = load_linear_as(self.set, self.mode, &weight, bias.as_deref(), rows, cols)?;
        self.noted(weight, layer.is_q8(), bias)?;
        Ok(layer)
    }

    /// The parts of a fused `{base}.weight`, `rows` rows each, in order,
    /// and nothing else: `Shape` unless the parts end at the weight's last
    /// row. Its scale and bias are held to that row count by the slice
    /// loaders, so they cannot hold rows past the parts either.
    fn fused(
        &mut self,
        base: &str,
        bias: bool,
        rows: &[usize],
        cols: usize,
    ) -> Result<Vec<LinearLayer>, EncoderError> {
        let weight = joined(&[base, ".weight"])?;
        let bias = Reader::bias_of(base, bias)?;
        let mut parts = Vec::new();
        parts
            .try_reserve_exact(rows.len())
            .map_err(|_| EncoderError::Resource)?;
        let mut start = 0_usize;
        for n in rows {
            parts.push(load_linear_slice_as(
                self.set,
                self.mode,
                &weight,
                bias.as_deref(),
                start,
                *n,
                cols,
            )?);
            start = start.checked_add(*n).ok_or(EncoderError::Bound)?;
        }
        let total = self
            .set
            .tensor(&weight)
            .and_then(|t| t.shape().first().copied())
            .ok_or(EncoderError::Shape)?;
        if start != total {
            return Err(EncoderError::Shape);
        }
        let q8 = parts.first().is_some_and(LinearLayer::is_q8);
        self.noted(weight, q8, bias)?;
        Ok(parts)
    }

    fn affine(&mut self, base: &str, len: usize, eps: f32) -> Result<AffineNorm, EncoderError> {
        Ok(AffineNorm {
            weight: self.vector(joined(&[base, ".weight"])?, len)?,
            bias: self.vector(joined(&[base, ".bias"])?, len)?,
            eps,
        })
    }

    fn projection(
        &mut self,
        base: &str,
        input: usize,
        inner: usize,
        output: usize,
        eps: f32,
    ) -> Result<Projection, EncoderError> {
        Ok(Projection {
            norm: self.affine(&joined(&[base, ".norm"])?, input, eps)?,
            first: self.linear(&joined(&[base, ".first"])?, true, inner, input)?,
            second: self.linear(&joined(&[base, ".second"])?, true, output, inner)?,
        })
    }

    fn embeddings(&mut self, vocab: usize, hidden: usize) -> Result<Vec<f32>, EncoderError> {
        self.embeddings_named("embeddings.weight", vocab, hidden)
    }

    /// An affine norm's weight and bias, `base.weight` and `base.bias`.
    fn pair(&mut self, base: &str, len: usize) -> Result<(Vec<f32>, Vec<f32>), EncoderError> {
        Ok((
            self.vector(joined(&[base, ".weight"])?, len)?,
            self.vector(joined(&[base, ".bias"])?, len)?,
        ))
    }

    fn embeddings_named(
        &mut self,
        name: &str,
        vocab: usize,
        hidden: usize,
    ) -> Result<Vec<f32>, EncoderError> {
        let name = joined(&[name])?;
        let t = self
            .set
            .tensor(&name)
            .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))?;
        if t.dtype() == Dtype::I8 {
            return Err(EncoderError::Safetensors(SafetensorsError::WrongDtype));
        }
        if t.shape() != [vocab, hidden] {
            return Err(EncoderError::Shape);
        }
        let v = t.to_f32().map_err(EncoderError::Safetensors)?;
        self.note(name)?;
        Ok(v)
    }

    /// Every tensor the set holds was read.
    fn finish(mut self) -> Result<(), BundleError> {
        self.read.sort_unstable();
        self.read.dedup();
        let (held, read) = (self.set.len(), self.read.len());
        if held == read {
            Ok(())
        } else {
            Err(BundleError::UnreadTensors { held, read })
        }
    }
}

/// The next part of a fused layer.
fn part(parts: &mut impl Iterator<Item = LinearLayer>) -> Result<LinearLayer, EncoderError> {
    parts.next().ok_or(EncoderError::Shape)
}

/// Parse a strictly non-negative exact integer encoded in `f32` (`0..=upper`).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "exact small non-negative integer metadata verified via round-trip cast <= upper"
)]
fn parse_exact_small_usize(val: f32, upper: usize) -> Result<usize, EncoderError> {
    if !val.is_finite() || val.is_sign_negative() || val > (upper as f32) {
        return Err(EncoderError::Shape);
    }
    let idx = val as usize;
    if (idx as f32).to_bits() != val.to_bits() {
        return Err(EncoderError::Shape);
    }
    if idx > upper {
        return Err(EncoderError::Shape);
    }
    Ok(idx)
}

/// Optional `v0.4.0` multi-layer residual tap fusion tensor (`F32 [num_layers]`).
const LAYER_TAP_WEIGHTS_TENSOR: &str = "layer_tap_weights";
/// Optional `v0.4.0` looped recurrent-depth spec tensor (`F32 [4]`).
const LOOP_SPEC_TENSOR: &str = "loop_spec";
/// Optional `v0.4.0` looped recurrent-depth step embedding (`F32 [max_loops, hidden]`).
const LOOP_STEP_EMB_TENSOR: &str = "loop_step_emb";
/// Optional `v0.4.0` looped recurrent-depth anchor gate (`F32 [hidden]`).
const LOOP_ANCHOR_GATE_TENSOR: &str = "loop_anchor_gate";

/// A `RedeyeBaseV1` encoder by [`REDEYE_BASE_TENSORS`]' names, plus optional
/// `v0.4.0` multi-layer residual tap fusion and adaptive recurrent-depth tensors.
fn read_redeye_base(
    r: &mut Reader<'_, '_>,
    layout: &EncoderLayout,
) -> Result<EncoderModel, EncoderError> {
    let c = &layout.config;
    if layout.linear_bias || !layout.embedding_norm || !layout.first_attn_norm {
        return Err(EncoderError::Shape);
    }
    let (h, inter, hd) = (c.hidden_size, c.intermediate_size, c.head_dim);
    let [embeddings_name, embedding_norm_name, final_norm_name] = REDEYE_BASE_TENSORS;
    let embeddings = r.embeddings_named(embeddings_name, c.vocab_size, h)?;
    let (embedding_norm, embedding_norm_bias) = r.pair(embedding_norm_name, h)?;
    let mut layers = Vec::new();
    layers
        .try_reserve_exact(c.num_layers)
        .map_err(|_| EncoderError::Resource)?;
    let mut norms = Vec::new();
    norms
        .try_reserve_exact(c.num_layers)
        .map_err(|_| EncoderError::Resource)?;
    for l in 0..c.num_layers {
        let (attn_norm, attn_norm_bias) = r.pair(&layer_name(l, "attn_norm")?, h)?;
        let mut qkv = r
            .fused(&layer_name(l, "qkv")?, false, &[h, h, h], h)?
            .into_iter();
        let (query, key, value) = (part(&mut qkv)?, part(&mut qkv)?, part(&mut qkv)?);
        let (q_norm_weight, q_norm_bias) = r.pair(&layer_name(l, "q_norm")?, hd)?;
        let (k_norm_weight, k_norm_bias) = r.pair(&layer_name(l, "k_norm")?, hd)?;
        let output = r.linear(&layer_name(l, "wo")?, false, h, h)?;
        let (mlp_norm, mlp_norm_bias) = r.pair(&layer_name(l, "ffn_norm")?, h)?;
        let mut wi = r
            .fused(&layer_name(l, "wi")?, false, &[inter, inter], h)?
            .into_iter();
        let (gate, up) = (part(&mut wi)?, part(&mut wi)?);
        let down = r.linear(&layer_name(l, "wo_ffn")?, false, h, inter)?;
        layers.push(EncoderLayer {
            pre_attn_norm: Some(attn_norm),
            query,
            key,
            value,
            output,
            mlp_norm,
            gate,
            up,
            down,
        });
        norms.push(RedeyeBaseLayerNorms {
            attn_norm_bias,
            mlp_norm_bias,
            q_norm_weight,
            q_norm_bias,
            k_norm_weight,
            k_norm_bias,
        });
    }
    let (final_norm, final_norm_bias) = r.pair(final_norm_name, h)?;
    let mut model = EncoderModel::new_redeye_base(
        c.clone(),
        EncoderWeights {
            embeddings,
            embedding_norm: Some(embedding_norm),
            layers,
            final_norm,
        },
        RedeyeBaseNorms {
            embedding_norm_bias,
            layers: norms,
            final_norm_bias,
        },
    )?;
    if r.set.tensor(LAYER_TAP_WEIGHTS_TENSOR).is_some() {
        let tap_weights = r.vector(joined(&[LAYER_TAP_WEIGHTS_TENSOR])?, c.num_layers)?;
        model = model.with_layer_tap_weights(tap_weights)?;
    }
    let has_spec = r.set.tensor(LOOP_SPEC_TENSOR).is_some();
    let has_emb = r.set.tensor(LOOP_STEP_EMB_TENSOR).is_some();
    let has_gate = r.set.tensor(LOOP_ANCHOR_GATE_TENSOR).is_some();
    if has_spec || has_emb || has_gate {
        if !(has_spec && has_emb && has_gate) {
            return Err(EncoderError::Shape);
        }
        let spec = r.vector(joined(&[LOOP_SPEC_TENSOR])?, 4)?;
        let &[ls, le, def_l, max_l] = spec.first_chunk::<4>().ok_or(EncoderError::Shape)?;
        let loop_start = parse_exact_small_usize(ls, c.num_layers)?;
        let loop_end = parse_exact_small_usize(le, c.num_layers)?;
        let max_loops = parse_exact_small_usize(max_l, MAX_RECURRENT_LOOPS)?;
        let default_loops = parse_exact_small_usize(def_l, max_loops)?;
        if max_loops == 0 || default_loops == 0 {
            return Err(EncoderError::Shape);
        }
        let step_emb = r.embeddings_named(LOOP_STEP_EMB_TENSOR, max_loops, h)?;
        let anchor_gate = r.vector(joined(&[LOOP_ANCHOR_GATE_TENSOR])?, h)?;
        model = model.with_loop_config(LoopConfig {
            loop_start,
            loop_end,
            default_loops,
            max_loops,
            step_emb,
            anchor_gate,
        })?;
    }
    Ok(model)
}

/// A `RedeyeBaseV1` encoder read whole from `shards` under `layout`
/// ([`EncoderLayout::redeye_base`]), by [`REDEYE_BASE_TENSORS`]' names:
/// the checkpoint is held to the pre-quantized pairing
/// ([`check_q8_pairs`]) first, and every tensor it holds must be read.
///
/// The shards' digests are the caller's to check ([`verify_shards`]); the
/// sealed entry points of a version 4 card take them from the card.
///
/// # Errors
///
/// `Encoder` for a layout of another architecture (`Shape`), a refused
/// pairing, tensor or parameter; [`BundleError::UnreadTensors`] for a tensor
/// the layout does not read.
pub fn load_redeye_base(
    shards: &ShardSet<'_>,
    layout: &EncoderLayout,
) -> Result<EncoderModel, BundleError> {
    if layout.config.arch != EncoderArch::RedeyeBaseV1 {
        return Err(BundleError::Encoder(EncoderError::Shape));
    }
    check_q8_pairs(shards)?;
    let mut reader = Reader {
        set: shards,
        mode: layout.mode,
        read: Vec::new(),
    };
    let model = read_encoder(&mut reader, layout)?;
    reader.finish()?;
    Ok(model)
}

fn take_owned_vector(
    shards: &mut OwnedShardSet,
    name: &str,
    len: usize,
) -> Result<Vec<f32>, EncoderError> {
    let (dtype, shape, _) = shards
        .tensor(name)
        .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))?;
    if dtype == Dtype::I8 {
        return Err(EncoderError::Safetensors(SafetensorsError::WrongDtype));
    }
    if shape != [len] {
        return Err(EncoderError::Shape);
    }
    shards.take_f32(name).map_err(EncoderError::Safetensors)
}

fn take_owned_pair(
    shards: &mut OwnedShardSet,
    base: &str,
    len: usize,
) -> Result<(Vec<f32>, Vec<f32>), EncoderError> {
    Ok((
        take_owned_vector(shards, &joined(&[base, ".weight"])?, len)?,
        take_owned_vector(shards, &joined(&[base, ".bias"])?, len)?,
    ))
}

fn take_owned_embeddings(
    shards: &mut OwnedShardSet,
    name: &str,
    vocab: usize,
    hidden: usize,
) -> Result<Vec<f32>, EncoderError> {
    let (dtype, shape, _) = shards
        .tensor(name)
        .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))?;
    if dtype == Dtype::I8 {
        return Err(EncoderError::Safetensors(SafetensorsError::WrongDtype));
    }
    if shape != [vocab, hidden] {
        return Err(EncoderError::Shape);
    }
    shards.take_f32(name).map_err(EncoderError::Safetensors)
}

fn take_owned_q8_linear(
    shards: &mut OwnedShardSet,
    base: &str,
    rows: usize,
    cols: usize,
) -> Result<LinearLayer, EncoderError> {
    let weight_name = joined(&[base, ".weight"])?;
    let scale_name = joined(&[&weight_name, Q8_SCALE_SUFFIX])?;
    let (w_dtype, w_shape, _) = shards
        .tensor(&weight_name)
        .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))?;
    if w_dtype != Dtype::I8 {
        return Err(EncoderError::Safetensors(SafetensorsError::WrongDtype));
    }
    if w_shape != [rows, cols] {
        return Err(EncoderError::Shape);
    }
    let (s_dtype, s_shape, _) = shards
        .tensor(&scale_name)
        .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))?;
    if s_dtype != Dtype::F32 {
        return Err(EncoderError::Safetensors(SafetensorsError::WrongDtype));
    }
    if s_shape != [rows] {
        return Err(EncoderError::Shape);
    }
    let weights = shards
        .take_i8(&weight_name)
        .map_err(EncoderError::Safetensors)?;
    let scales = shards
        .take_f32(&scale_name)
        .map_err(EncoderError::Safetensors)?;
    let matrix = Q8Matrix::from_parts(weights, scales, rows, cols)?;
    Ok(LinearLayer::Q8 { matrix, bias: None })
}

fn take_owned_q8_fused(
    shards: &mut OwnedShardSet,
    base: &str,
    part_rows: &[usize],
    cols: usize,
) -> Result<Vec<LinearLayer>, EncoderError> {
    let weight_name = joined(&[base, ".weight"])?;
    let scale_name = joined(&[&weight_name, Q8_SCALE_SUFFIX])?;
    let total_rows = part_rows
        .iter()
        .try_fold(0_usize, |acc, &r| acc.checked_add(r))
        .ok_or(EncoderError::Bound)?;
    let (w_dtype, w_shape, _) = shards
        .tensor(&weight_name)
        .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))?;
    if w_dtype != Dtype::I8 {
        return Err(EncoderError::Safetensors(SafetensorsError::WrongDtype));
    }
    if w_shape != [total_rows, cols] {
        return Err(EncoderError::Shape);
    }
    let (s_dtype, s_shape, _) = shards
        .tensor(&scale_name)
        .ok_or(EncoderError::Safetensors(SafetensorsError::Missing))?;
    if s_dtype != Dtype::F32 {
        return Err(EncoderError::Safetensors(SafetensorsError::WrongDtype));
    }
    if s_shape != [total_rows] {
        return Err(EncoderError::Shape);
    }
    let all_weights = shards
        .take_i8(&weight_name)
        .map_err(EncoderError::Safetensors)?;
    let all_scales = shards
        .take_f32(&scale_name)
        .map_err(EncoderError::Safetensors)?;

    let mut out = Vec::new();
    out.try_reserve_exact(part_rows.len())
        .map_err(|_| EncoderError::Resource)?;
    let mut row_cursor = 0_usize;
    for &rows in part_rows {
        let row_end = row_cursor.checked_add(rows).ok_or(EncoderError::Bound)?;
        let w_start = row_cursor.checked_mul(cols).ok_or(EncoderError::Bound)?;
        let w_end = row_end.checked_mul(cols).ok_or(EncoderError::Bound)?;
        let w_slice = all_weights.get(w_start..w_end).ok_or(EncoderError::Shape)?;
        let s_slice = all_scales
            .get(row_cursor..row_end)
            .ok_or(EncoderError::Shape)?;
        let mut weights = Vec::new();
        weights
            .try_reserve_exact(w_slice.len())
            .map_err(|_| EncoderError::Resource)?;
        weights.extend_from_slice(w_slice);
        let mut scales = Vec::new();
        scales
            .try_reserve_exact(s_slice.len())
            .map_err(|_| EncoderError::Resource)?;
        scales.extend_from_slice(s_slice);
        let matrix = Q8Matrix::from_parts(weights, scales, rows, cols)?;
        out.push(LinearLayer::Q8 { matrix, bias: None });
        row_cursor = row_end;
    }
    Ok(out)
}

/// Move a `RedeyeBaseV1` `Q8Only` encoder directly out of a single-pass
/// streamed [`OwnedShardSet`] without holding a duplicate raw safetensors
/// buffer in RAM.
///
/// # Errors
///
/// Identical to [`load_redeye_base`].
#[allow(
    clippy::too_many_lines,
    reason = "mirrors read_redeye_base field-for-field with zero-copy tensor moves"
)]
pub fn load_redeye_base_owned(
    shards: &mut OwnedShardSet,
    layout: &EncoderLayout,
) -> Result<EncoderModel, BundleError> {
    if layout.config.arch != EncoderArch::RedeyeBaseV1
        || layout.mode != WeightLoadMode::Q8Only
        || layout.linear_bias
        || !layout.embedding_norm
        || !layout.first_attn_norm
    {
        return Err(BundleError::Encoder(EncoderError::Shape));
    }
    layout.config.validate()?;
    check_q8_pairs_owned(shards)?;
    let c = &layout.config;
    let (h, inter, hd) = (c.hidden_size, c.intermediate_size, c.head_dim);
    let [embeddings_name, embedding_norm_name, final_norm_name] = REDEYE_BASE_TENSORS;
    let embeddings = take_owned_embeddings(shards, embeddings_name, c.vocab_size, h)?;
    let (embedding_norm, embedding_norm_bias) = take_owned_pair(shards, embedding_norm_name, h)?;

    let mut layers = Vec::new();
    layers
        .try_reserve_exact(c.num_layers)
        .map_err(|_| BundleError::Encoder(EncoderError::Resource))?;
    let mut norms = Vec::new();
    norms
        .try_reserve_exact(c.num_layers)
        .map_err(|_| BundleError::Encoder(EncoderError::Resource))?;
    for l in 0..c.num_layers {
        let (attn_norm, attn_norm_bias) = take_owned_pair(shards, &layer_name(l, "attn_norm")?, h)?;
        let mut qkv =
            take_owned_q8_fused(shards, &layer_name(l, "qkv")?, &[h, h, h], h)?.into_iter();
        let (query, key, value) = (part(&mut qkv)?, part(&mut qkv)?, part(&mut qkv)?);
        let (q_norm_weight, q_norm_bias) = take_owned_pair(shards, &layer_name(l, "q_norm")?, hd)?;
        let (k_norm_weight, k_norm_bias) = take_owned_pair(shards, &layer_name(l, "k_norm")?, hd)?;
        let output = take_owned_q8_linear(shards, &layer_name(l, "wo")?, h, h)?;
        let (mlp_norm, mlp_norm_bias) = take_owned_pair(shards, &layer_name(l, "ffn_norm")?, h)?;
        let mut wi =
            take_owned_q8_fused(shards, &layer_name(l, "wi")?, &[inter, inter], h)?.into_iter();
        let (gate, up) = (part(&mut wi)?, part(&mut wi)?);
        let down = take_owned_q8_linear(shards, &layer_name(l, "wo_ffn")?, h, inter)?;
        layers.push(EncoderLayer {
            pre_attn_norm: Some(attn_norm),
            query,
            key,
            value,
            output,
            mlp_norm,
            gate,
            up,
            down,
        });
        norms.push(RedeyeBaseLayerNorms {
            attn_norm_bias,
            mlp_norm_bias,
            q_norm_weight,
            q_norm_bias,
            k_norm_weight,
            k_norm_bias,
        });
    }
    let (final_norm, final_norm_bias) = take_owned_pair(shards, final_norm_name, h)?;
    let mut model = EncoderModel::new_redeye_base(
        c.clone(),
        EncoderWeights {
            embeddings,
            embedding_norm: Some(embedding_norm),
            layers,
            final_norm,
        },
        RedeyeBaseNorms {
            embedding_norm_bias,
            layers: norms,
            final_norm_bias,
        },
    )?;
    if shards.tensor(LAYER_TAP_WEIGHTS_TENSOR).is_some() {
        let tap_weights = take_owned_vector(shards, LAYER_TAP_WEIGHTS_TENSOR, c.num_layers)?;
        model = model.with_layer_tap_weights(tap_weights)?;
    }
    let has_spec = shards.tensor(LOOP_SPEC_TENSOR).is_some();
    let has_emb = shards.tensor(LOOP_STEP_EMB_TENSOR).is_some();
    let has_gate = shards.tensor(LOOP_ANCHOR_GATE_TENSOR).is_some();
    if has_spec || has_emb || has_gate {
        if !(has_spec && has_emb && has_gate) {
            return Err(BundleError::Encoder(EncoderError::Shape));
        }
        let spec = take_owned_vector(shards, LOOP_SPEC_TENSOR, 4)?;
        let &[ls, le, def_l, max_l] = spec
            .first_chunk::<4>()
            .ok_or(BundleError::Encoder(EncoderError::Shape))?;
        let loop_start = parse_exact_small_usize(ls, c.num_layers)?;
        let loop_end = parse_exact_small_usize(le, c.num_layers)?;
        let max_loops = parse_exact_small_usize(max_l, MAX_RECURRENT_LOOPS)?;
        let default_loops = parse_exact_small_usize(def_l, max_loops)?;
        if max_loops == 0 || default_loops == 0 {
            return Err(BundleError::Encoder(EncoderError::Shape));
        }
        let step_emb = take_owned_embeddings(shards, LOOP_STEP_EMB_TENSOR, max_loops, h)?;
        let anchor_gate = take_owned_vector(shards, LOOP_ANCHOR_GATE_TENSOR, h)?;
        model = model.with_loop_config(LoopConfig {
            loop_start,
            loop_end,
            default_loops,
            max_loops,
            step_emb,
            anchor_gate,
        })?;
    }
    let unread = shards.remaining_unread();
    if unread != 0 {
        let held = shards.len();
        return Err(BundleError::UnreadTensors {
            held,
            read: held.saturating_sub(unread),
        });
    }
    Ok(model)
}

fn read_encoder(
    r: &mut Reader<'_, '_>,
    layout: &EncoderLayout,
) -> Result<EncoderModel, EncoderError> {
    let c = &layout.config;
    c.validate()?;
    if c.arch == EncoderArch::RedeyeBaseV1 {
        return read_redeye_base(r, layout);
    }
    let (h, inter) = (c.hidden_size, c.intermediate_size);
    let modern = c.arch == EncoderArch::ModernBert;
    let b = layout.linear_bias;
    let embeddings = r.embeddings(c.vocab_size, h)?;
    let embedding_norm = if layout.embedding_norm {
        Some(r.vector(joined(&["embeddings.norm.weight"])?, h)?)
    } else {
        None
    };
    let mut layers = Vec::new();
    layers
        .try_reserve_exact(c.num_layers)
        .map_err(|_| EncoderError::Resource)?;
    for l in 0..c.num_layers {
        let pre_attn_norm = if l > 0 || layout.first_attn_norm {
            Some(r.vector(layer_name(l, "attn_norm.weight")?, h)?)
        } else {
            None
        };
        let (query, key, value) = if modern {
            let mut qkv = r
                .fused(&layer_name(l, "attn.Wqkv")?, b, &[h, h, h], h)?
                .into_iter();
            (part(&mut qkv)?, part(&mut qkv)?, part(&mut qkv)?)
        } else {
            (
                r.linear(&layer_name(l, "attn.q")?, b, h, h)?,
                r.linear(&layer_name(l, "attn.k")?, b, h, h)?,
                r.linear(&layer_name(l, "attn.v")?, b, h, h)?,
            )
        };
        let output = r.linear(&layer_name(l, "attn.Wo")?, b, h, h)?;
        let mlp_norm = r.vector(layer_name(l, "mlp_norm.weight")?, h)?;
        let (gate, up) = if modern {
            let mut wi = r
                .fused(&layer_name(l, "mlp.Wi")?, b, &[inter, inter], h)?
                .into_iter();
            (part(&mut wi)?, part(&mut wi)?)
        } else {
            (
                r.linear(&layer_name(l, "mlp.gate")?, b, inter, h)?,
                r.linear(&layer_name(l, "mlp.up")?, b, inter, h)?,
            )
        };
        let down = r.linear(&layer_name(l, "mlp.Wo")?, b, h, inter)?;
        layers.push(EncoderLayer {
            pre_attn_norm,
            query,
            key,
            value,
            output,
            mlp_norm,
            gate,
            up,
            down,
        });
    }
    let final_norm = r.vector(joined(&["final_norm.weight"])?, h)?;
    EncoderModel::new(
        c.clone(),
        EncoderWeights {
            embeddings,
            embedding_norm,
            layers,
            final_norm,
        },
    )
}

fn read_multi_head(
    r: &mut Reader<'_, '_>,
    layout: &MultiHeadLayout<'_>,
) -> Result<MultiHeadModel, EncoderError> {
    let encoder = read_encoder(r, &layout.encoder)?;
    let h = layout.encoder.config.hidden_size;
    let eps = layout.head_norm_eps;
    let trunk = match layout.trunk {
        Some(m) => Some(HeadTrunk {
            dense: r.linear("trunk.dense", true, m, h)?,
            norm: r.affine("trunk.norm", m, eps)?,
        }),
        None => None,
    };
    let width = layout.trunk.unwrap_or(h);
    let mut heads = Vec::new();
    heads
        .try_reserve_exact(layout.heads.len())
        .map_err(|_| EncoderError::Resource)?;
    for named in layout.heads {
        let base = joined(&["heads.", named.name])?;
        let head = match named.head {
            HeadLayout::Linear { outputs } => {
                ClassifierHead::Linear(r.linear(&base, true, outputs, width)?)
            }
            HeadLayout::Mlp { inner, outputs } => {
                ClassifierHead::Mlp(r.projection(&base, width, inner, outputs, eps)?)
            }
        };
        heads.push(NamedHead {
            name: joined(&[named.name])?,
            head,
        });
    }
    let classifier = match trunk {
        Some(t) => MultiHeadClassifier::with_trunk(h, t, heads)?,
        None => MultiHeadClassifier::new(h, heads)?,
    };
    MultiHeadModel::new(encoder, classifier)
}

fn read_option(r: &mut Reader<'_, '_>, layout: &OptionLayout) -> Result<OptionModel, EncoderError> {
    let encoder = read_encoder(r, &layout.encoder)?;
    let h = layout.encoder.config.hidden_size;
    let (p, eps) = (layout.proj, layout.head_norm_eps);
    let scene = r.projection("head.scene", h, layout.scene_inner, p, eps)?;
    let option = r.projection("head.option", h, layout.option_inner, p, eps)?;
    let four = p.checked_mul(4).ok_or(EncoderError::Bound)?;
    let first = r.linear("head.scorer.0", true, p, four)?;
    let second = r.linear("head.scorer.1", true, 1, p)?;
    OptionModel::new(
        encoder,
        OptionHead::new(h, scene, option, first, second, eps)?,
    )
}

/// Whether the probe has a test, and a `ClassifierHead` test for every head
/// of the layout.
fn covers_every_head(heads: &[NamedHeadLayout<'_>], probe: &GoldenProbe<'_>) -> bool {
    !probe.tests.is_empty()
        && heads.iter().all(|h| {
            probe.tests.iter().any(|t| {
                matches!(t.target, SelfTestTarget::ClassifierHead { head, .. } if head == h.name)
            })
        })
}

/// Whether the probe pins the scorer over at least two different options
/// (two `OptionScore` tests whose options' tokens differ), so the scene
/// projection, the option projection and the scorer all run.
fn covers_the_scorer(probe: &OptionGoldenProbe<'_>) -> bool {
    let mut options = probe.tests.iter().filter_map(|t| match t.target {
        SelfTestTarget::OptionScore { option_tokens, .. } => Some(option_tokens),
        _ => None,
    });
    options
        .next()
        .is_some_and(|first| options.any(|o| o != first))
}

/// The shards borrowed for the parse, allocated fallibly.
fn borrowed(shards: &[Vec<u8>]) -> Result<Vec<&[u8]>, EncoderError> {
    let mut refs = Vec::new();
    refs.try_reserve_exact(shards.len())
        .map_err(|_| EncoderError::Resource)?;
    refs.extend(shards.iter().map(Vec::as_slice));
    Ok(refs)
}

/// The manifest's digests, owned.
fn owned_digests(manifest: &ShardManifest<'_>) -> Result<Vec<[u8; SHA256_BYTES]>, EncoderError> {
    let mut out = Vec::new();
    out.try_reserve_exact(manifest.expected_sha256.len())
        .map_err(|_| EncoderError::Resource)?;
    out.extend_from_slice(manifest.expected_sha256);
    Ok(out)
}

/// A multi-head encoder admitted whole by [`load_and_admit_multi_head`]:
/// its shards' digests, its load by the layout and its golden self-test,
/// in that order, under the backend it holds. Sealed: no public
/// constructor, no `Clone`, no way to the model inside but through the
/// backend.
#[derive(Debug)]
pub struct AdmittedMultiHeadEncoder<K: Q8Kernels> {
    admitted: AdmittedMultiHead,
    k: K,
    shard_sha256: Vec<[u8; SHA256_BYTES]>,
}

/// A head's outputs.
fn outputs(head: &ClassifierHead) -> usize {
    match head {
        ClassifierHead::Linear(l) => l.rows(),
        ClassifierHead::Mlp(p) => p.second.rows(),
    }
}

impl<K: Q8Kernels> AdmittedMultiHeadEncoder<K> {
    /// Every head's logits for one sequence, in the layout's order,
    /// through the backend it was admitted under
    /// ([`MultiHeadModel::classify_with_q8`]).
    ///
    /// # Errors
    ///
    /// As [`MultiHeadModel::classify_with_q8`]: `Kernel` from the backend's
    /// `enter`, first; `EmptySequence`, `SequenceTooLong` and
    /// `TokenOutOfRange` for a sequence the encoder refuses whole.
    pub fn score(&self, token_ids: &[u32]) -> Result<Vec<Vec<f32>>, EncoderError> {
        self.admitted.model().classify_with_q8(token_ids, &self.k)
    }

    /// Run a frozen X-Ray span attribution head over the admitted encoder's
    /// final hidden states through the admitted Q8 backend without altering
    /// any encoder or classifier weights.
    ///
    /// # Errors
    ///
    /// As [`crate::xray::XRaySpanHead::score_encoder_with_q8`].
    pub fn score_xray(
        &self,
        token_ids: &[u32],
        head: &crate::xray::XRaySpanHead,
    ) -> Result<Vec<f32>, EncoderError> {
        head.score_encoder_with_q8(self.admitted.model().encoder(), token_ids, &self.k)
    }

    /// [`AdmittedMultiHeadEncoder::score`] with the encoder pass spread over
    /// `exec`'s workers ([`crate::exec`]); every logit's bits are the serial
    /// pass's.
    ///
    /// # Errors
    ///
    /// As [`AdmittedMultiHeadEncoder::score`]; `Resource` when a worker
    /// cannot run.
    pub fn score_with_exec<E: Executor + ?Sized>(
        &self,
        token_ids: &[u32],
        exec: &E,
    ) -> Result<Vec<Vec<f32>>, EncoderError>
    where
        K: Sync,
    {
        self.admitted
            .model()
            .classify_with_exec(token_ids, &self.k, exec)
    }

    /// Every head's logits and, when `xray` is given, every token's X-Ray
    /// logits, from ONE encoder pass: the final states are computed once,
    /// pooled into the heads exactly as [`AdmittedMultiHeadEncoder::score`]
    /// does (so the head logits are its, bit for bit, with or without
    /// `xray`) and read by the X-Ray head as
    /// [`AdmittedMultiHeadEncoder::score_xray`] does (so the token logits
    /// are its, bit for bit).
    ///
    /// # Errors
    ///
    /// `Shape` for an X-Ray head whose hidden size is not the encoder's,
    /// before anything runs; as [`AdmittedMultiHeadEncoder::score`] and
    /// [`crate::xray::XRaySpanHead::score_tokens_with_q8`].
    pub fn score_with_xray<E: Executor + ?Sized>(
        &self,
        token_ids: &[u32],
        xray: Option<&crate::xray::XRaySpanHead>,
        exec: &E,
    ) -> Result<HeadsAndXRay, EncoderError>
    where
        K: Sync,
    {
        if let Some(head) = xray
            && head.hidden() != self.config().hidden_size
        {
            return Err(EncoderError::Shape);
        }
        let (logits, states) = self
            .admitted
            .model()
            .classify_states_with_exec(token_ids, &self.k, exec)?;
        let tokens = match xray {
            Some(head) => {
                Some(head.score_tokens_with_exec(&states, token_ids.len(), &self.k, exec)?)
            }
            None => None,
        };
        Ok((logits, tokens))
    }

    /// The encoder's configuration.
    #[must_use]
    pub fn config(&self) -> &EncoderConfig {
        self.admitted.model().encoder().config()
    }

    /// How many heads it has.
    #[must_use]
    pub fn head_count(&self) -> usize {
        self.admitted.model().classifier().heads().len()
    }

    /// The head at `index`: its name and its number of logits.
    #[must_use]
    pub fn head(&self, index: usize) -> Option<(&str, usize)> {
        self.admitted
            .model()
            .classifier()
            .heads()
            .get(index)
            .map(|h| (h.name.as_str(), outputs(&h.head)))
    }

    /// The backend every pass runs through.
    #[must_use]
    pub fn backend(&self) -> &K {
        &self.k
    }

    /// The SHA-256 of each shard admitted, in order.
    #[must_use]
    pub fn shard_digests(&self) -> &[[u8; SHA256_BYTES]] {
        &self.shard_sha256
    }
}

/// An option model admitted whole by [`load_and_admit_option_model`], as
/// [`AdmittedMultiHeadEncoder`] is. (Not [`AdmittedOptionModel`]: that names
/// the probe-only check's handle, which no digest check stands behind.)
#[derive(Debug)]
pub struct AdmittedOptionEncoder<K: Q8Kernels> {
    admitted: AdmittedOptionModel,
    k: K,
    shard_sha256: Vec<[u8; SHA256_BYTES]>,
}

/// Option vectors one [`AdmittedOptionEncoder`] encoded, to cache and score
/// scenes against; nothing else makes them.
#[derive(Debug, PartialEq)]
pub struct EncodedOptions {
    vectors: Vec<Vec<f32>>,
}

impl EncodedOptions {
    /// How many options.
    #[must_use]
    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    /// Whether there are none (never, for options encoded).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }

    /// Option `index`'s vector as it was encoded, if there is one.
    #[must_use]
    pub fn vector(&self, index: usize) -> Option<&[f32]> {
        self.vectors.get(index).map(Vec::as_slice)
    }
}

impl<K: Q8Kernels> AdmittedOptionEncoder<K> {
    /// Each option's vector, in order, through the admitted backend
    /// ([`OptionModel::encode_option_with_q8`]).
    ///
    /// # Errors
    ///
    /// `Kernel` from the backend's `enter`, first; `Options` for no option
    /// or more than `ENCODER_OPTIONS_MAX`; as
    /// [`OptionModel::encode_option_with_q8`]; `Resource`.
    pub fn encode_options(&self, options: &[&[u32]]) -> Result<EncodedOptions, EncoderError> {
        self.k.enter()?;
        if options.is_empty() || options.len() > ENCODER_OPTIONS_MAX {
            return Err(EncoderError::Options);
        }
        let mut vectors = Vec::new();
        vectors
            .try_reserve_exact(options.len())
            .map_err(|_| EncoderError::Resource)?;
        for o in options {
            vectors.push(self.admitted.model().encode_option_with_q8(o, &self.k)?);
        }
        Ok(EncodedOptions { vectors })
    }

    /// One scene's score against each encoded option, in order, through the
    /// admitted backend
    /// ([`OptionModel::score_scene_against_options_with_q8`]).
    ///
    /// # Errors
    ///
    /// As [`OptionModel::score_scene_against_options_with_q8`].
    pub fn score_scene(
        &self,
        scene_token_ids: &[u32],
        options: &EncodedOptions,
    ) -> Result<Vec<f32>, EncoderError> {
        self.admitted.model().score_scene_against_options_with_q8(
            scene_token_ids,
            &options.vectors,
            &self.k,
        )
    }

    /// The encoder's configuration.
    #[must_use]
    pub fn config(&self) -> &EncoderConfig {
        self.admitted.model().encoder().config()
    }

    /// The backend every pass runs through.
    #[must_use]
    pub fn backend(&self) -> &K {
        &self.k
    }

    /// The SHA-256 of each shard admitted, in order.
    #[must_use]
    pub fn shard_digests(&self) -> &[[u8; SHA256_BYTES]] {
        &self.shard_sha256
    }
}

/// Admit a multi-head checkpoint whole (see the module's "One sealed entry
/// point"): `k.enter()`; the layout's head names and the probe's coverage;
/// [`verify_shards`] over the owned `shards`; every parameter read by
/// `layout`, every tensor of the checkpoint read (a fused weight to its
/// last row); [`admit_multi_head`]
/// through `k`. The shards are dropped when it returns: the model holds
/// its own copy.
///
/// # Errors
///
/// In that order: `Encoder(Kernel)`; `Layout`; `ProbeCoverage` for an
/// empty probe or a head of the layout no `ClassifierHead` test names; as
/// [`verify_shards`] (`ShardCount`, `DigestMismatch`, then the parse and
/// the pairing), before any tensor is read; `Encoder` from a load or a
/// model's constructor (`Shape` for a fused weight with rows past its
/// parts); `UnreadTensors`; as [`admit_multi_head`].
#[allow(
    clippy::needless_pass_by_value,
    reason = "the shards are taken, not borrowed: no other handle can change them between their digest and their load"
)]
pub fn load_and_admit_multi_head<K: Q8Kernels>(
    shards: Vec<Vec<u8>>,
    manifest: &ShardManifest<'_>,
    layout: &MultiHeadLayout<'_>,
    probe: &GoldenProbe<'_>,
    k: K,
) -> Result<AdmittedMultiHeadEncoder<K>, BundleError> {
    k.enter()?;
    if !head_names_admitted(layout.heads) {
        return Err(BundleError::Layout);
    }
    if !covers_every_head(layout.heads, probe) {
        return Err(BundleError::ProbeCoverage);
    }
    let refs = borrowed(&shards)?;
    let set = verify_shards(&refs, manifest)?;
    let shard_sha256 = owned_digests(manifest)?;
    let mut reader = Reader {
        set: &set,
        mode: layout.encoder.mode,
        read: Vec::new(),
    };
    let model = read_multi_head(&mut reader, layout)?;
    reader.finish()?;
    let admitted = admit_multi_head(model, probe, &k)?;
    Ok(AdmittedMultiHeadEncoder {
        admitted,
        k,
        shard_sha256,
    })
}

/// Admit an option-model checkpoint whole, as
/// [`load_and_admit_multi_head`] does, with [`admit_option_model`].
///
/// # Errors
///
/// In that order: `Encoder(Kernel)`; `ProbeCoverage` for a probe that
/// does not pin the scorer over two different options; as
/// [`verify_shards`]; `Encoder` from a load or a model's constructor
/// (`Shape` for a fused weight with rows past its parts);
/// `UnreadTensors`; as [`admit_option_model`].
#[allow(
    clippy::needless_pass_by_value,
    reason = "the shards are taken, not borrowed: no other handle can change them between their digest and their load"
)]
pub fn load_and_admit_option_model<K: Q8Kernels>(
    shards: Vec<Vec<u8>>,
    manifest: &ShardManifest<'_>,
    layout: &OptionLayout,
    probe: &OptionGoldenProbe<'_>,
    k: K,
) -> Result<AdmittedOptionEncoder<K>, BundleError> {
    k.enter()?;
    if !covers_the_scorer(probe) {
        return Err(BundleError::ProbeCoverage);
    }
    let refs = borrowed(&shards)?;
    let set = verify_shards(&refs, manifest)?;
    let shard_sha256 = owned_digests(manifest)?;
    let mut reader = Reader {
        set: &set,
        mode: layout.encoder.mode,
        read: Vec::new(),
    };
    let model = read_option(&mut reader, layout)?;
    reader.finish()?;
    let admitted = admit_option_model(model, probe, &k)?;
    Ok(AdmittedOptionEncoder {
        admitted,
        k,
        shard_sha256,
    })
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "test module builds synthetic safetensors bundles and asserts fail-closed behavior"
)]
mod v040_bundle_tests {
    use alloc::format;
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;

    use super::{
        BundleError, EncoderLayout, LAYER_TAP_WEIGHTS_TENSOR, LOOP_ANCHOR_GATE_TENSOR,
        LOOP_SPEC_TENSOR, LOOP_STEP_EMB_TENSOR, load_redeye_base,
    };
    use crate::encoder::{EncoderArch, EncoderConfig, EncoderError, WeightLoadMode};
    use crate::quant_i8::ScalarQ8;
    use crate::safetensors::{Dtype, ShardSet, TensorSpec, encode_safetensors};

    type TensorEntry = (String, Dtype, Vec<usize>, Vec<u8>);

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    fn base_redeye_tensors() -> (EncoderConfig, Vec<TensorEntry>) {
        let cfg = EncoderConfig {
            arch: EncoderArch::RedeyeBaseV1,
            vocab_size: 16,
            hidden_size: 8,
            num_layers: 2,
            num_heads: 2,
            head_dim: 4,
            intermediate_size: 16,
            norm_eps: 1e-5,
            layer_window_radii: vec![None, Some(4)],
            layer_rope_theta: vec![160_000.0, 10_000.0],
            max_seq_len: 32,
        };
        let (h, inter, hd) = (8_usize, 16_usize, 4_usize);
        let emb_vals: Vec<f32> = (0..16 * h)
            .map(|i| f32::from(u8::try_from((i % 13) + 1).unwrap()) * 0.1)
            .collect();
        let mut items: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = vec![
            (
                String::from("tok_emb.weight"),
                Dtype::F32,
                vec![16, h],
                f32_bytes(&emb_vals),
            ),
            (
                String::from("emb_norm.weight"),
                Dtype::F32,
                vec![h],
                f32_bytes(&vec![1.0; h]),
            ),
            (
                String::from("emb_norm.bias"),
                Dtype::F32,
                vec![h],
                f32_bytes(&vec![0.0; h]),
            ),
            (
                String::from("final_norm.weight"),
                Dtype::F32,
                vec![h],
                f32_bytes(&vec![1.0; h]),
            ),
            (
                String::from("final_norm.bias"),
                Dtype::F32,
                vec![h],
                f32_bytes(&vec![0.0; h]),
            ),
        ];
        for l in 0..2_usize {
            for (name, len, fill) in [
                ("attn_norm.weight", h, 1.0),
                ("attn_norm.bias", h, 0.0),
                ("q_norm.weight", hd, 1.0),
                ("q_norm.bias", hd, 0.0),
                ("k_norm.weight", hd, 1.0),
                ("k_norm.bias", hd, 0.0),
                ("ffn_norm.weight", h, 1.0),
                ("ffn_norm.bias", h, 0.0),
            ] {
                items.push((
                    format!("layers.{l}.{name}"),
                    Dtype::F32,
                    vec![len],
                    f32_bytes(&vec![fill; len]),
                ));
            }
            for (name, rows, cols) in [
                ("qkv.weight", 3 * h, h),
                ("wo.weight", h, h),
                ("wi.weight", 2 * inter, h),
                ("wo_ffn.weight", h, inter),
            ] {
                let w_bytes: Vec<u8> = (0..rows * cols)
                    .map(|i| {
                        if i % 2 == 0 {
                            3_u8
                        } else {
                            (-2_i8).to_ne_bytes()[0]
                        }
                    })
                    .collect();
                items.push((
                    format!("layers.{l}.{name}"),
                    Dtype::I8,
                    vec![rows, cols],
                    w_bytes,
                ));
                items.push((
                    format!("layers.{l}.{name}.q8_scale"),
                    Dtype::F32,
                    vec![rows],
                    f32_bytes(&vec![0.02; rows]),
                ));
            }
        }
        (cfg, items)
    }

    fn encode(items: &[TensorEntry]) -> Vec<u8> {
        let specs: Vec<TensorSpec<'_>> = items
            .iter()
            .map(|(n, dt, sh, b)| TensorSpec {
                name: n.as_str(),
                dtype: *dt,
                shape: sh.as_slice(),
                bytes: b.as_slice(),
            })
            .collect();
        encode_safetensors(&specs).unwrap()
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "covers baseline, valid v0.4.0 tap+loop bundle, partial trio, and all malformed spec rejections"
    )]
    fn load_redeye_base_reads_optional_tap_and_loop_tensors_and_refuses_malformed() {
        let (cfg, base_items) = base_redeye_tensors();
        let layout = EncoderLayout::redeye_base(cfg, WeightLoadMode::Q8Only);

        // 1. Baseline v0.3 shard without tap/loop loads cleanly with max_loops = 1.
        let bytes_base = encode(&base_items);
        let set_base = ShardSet::single(&bytes_base).unwrap();
        let m_base = load_redeye_base(&set_base, &layout).unwrap();
        assert_eq!(m_base.max_loops(), 1);
        assert!(m_base.layer_tap_weights().is_none());

        // 2. Full v0.4 shard with tap weights + loop trio loads cleanly and supports T=1..=2.
        let mut v4_items = base_items.clone();
        v4_items.push((
            String::from(LAYER_TAP_WEIGHTS_TENSOR),
            Dtype::F32,
            vec![2],
            f32_bytes(&[0.25, 0.75]),
        ));
        v4_items.push((
            String::from(LOOP_SPEC_TENSOR),
            Dtype::F32,
            vec![4],
            f32_bytes(&[0.0, 2.0, 1.0, 2.0]),
        ));
        let step_vals: Vec<f32> = (0..16_u8).map(|i| f32::from(i + 1) * 0.05).collect();
        v4_items.push((
            String::from(LOOP_STEP_EMB_TENSOR),
            Dtype::F32,
            vec![2, 8],
            f32_bytes(&step_vals),
        ));
        v4_items.push((
            String::from(LOOP_ANCHOR_GATE_TENSOR),
            Dtype::F32,
            vec![8],
            f32_bytes(&[0.1; 8]),
        ));
        let bytes_v4 = encode(&v4_items);
        let set_v4 = ShardSet::single(&bytes_v4).unwrap();
        let m_v4 = load_redeye_base(&set_v4, &layout).unwrap();
        assert_eq!(m_v4.max_loops(), 2);
        assert_eq!(m_v4.default_loops(), 1);
        assert_eq!(m_v4.layer_tap_weights(), Some([0.25, 0.75].as_slice()));
        let t1 = m_v4
            .forward_states_with_loops_q8(&[1, 2, 3], 1, &ScalarQ8)
            .unwrap();
        let t2 = m_v4
            .forward_states_with_loops_q8(&[1, 2, 3], 2, &ScalarQ8)
            .unwrap();
        assert_ne!(t1, t2);

        // 3. Partial loop trio (missing loop_anchor_gate) fails closed as Shape.
        let mut partial = base_items.clone();
        partial.push((
            String::from(LOOP_SPEC_TENSOR),
            Dtype::F32,
            vec![4],
            f32_bytes(&[0.0, 2.0, 1.0, 2.0]),
        ));
        partial.push((
            String::from(LOOP_STEP_EMB_TENSOR),
            Dtype::F32,
            vec![2, 8],
            f32_bytes(&[0.0; 16]),
        ));
        let bytes_partial = encode(&partial);
        let set_partial = ShardSet::single(&bytes_partial).unwrap();
        assert_eq!(
            load_redeye_base(&set_partial, &layout),
            Err(BundleError::Encoder(EncoderError::Shape))
        );

        // 4. Fractional, signed-zero (-0.0), NaN, and max_loops > 4 specs all fail closed.
        for (bad_loop_spec, max_l_rows, expected_err) in [
            (
                [0.5_f32, 2.0, 1.0, 2.0],
                2_usize,
                BundleError::Encoder(EncoderError::Shape),
            ),
            (
                [-0.0_f32, 2.0, 1.0, 2.0],
                2_usize,
                BundleError::Encoder(EncoderError::Shape),
            ),
            (
                [f32::NAN, 2.0, 1.0, 2.0],
                2_usize,
                BundleError::Encoder(EncoderError::Safetensors(
                    crate::safetensors::SafetensorsError::Nonfinite { index: 0 },
                )),
            ),
            (
                [0.0_f32, 2.0, 1.0, 5.0],
                5_usize,
                BundleError::Encoder(EncoderError::Shape),
            ),
        ] {
            let mut bad_spec = base_items.clone();
            bad_spec.push((
                String::from(LOOP_SPEC_TENSOR),
                Dtype::F32,
                vec![4],
                f32_bytes(&bad_loop_spec),
            ));
            bad_spec.push((
                String::from(LOOP_STEP_EMB_TENSOR),
                Dtype::F32,
                vec![max_l_rows, 8],
                f32_bytes(&vec![0.0; max_l_rows * 8]),
            ));
            bad_spec.push((
                String::from(LOOP_ANCHOR_GATE_TENSOR),
                Dtype::F32,
                vec![8],
                f32_bytes(&[0.0; 8]),
            ));
            let bytes_bad = encode(&bad_spec);
            let set_bad = ShardSet::single(&bytes_bad).unwrap();
            assert_eq!(
                load_redeye_base(&set_bad, &layout),
                Err(expected_err),
                "spec {bad_loop_spec:?} must fail closed"
            );
        }
    }
}
