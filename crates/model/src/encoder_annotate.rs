//! Redeye's own encoder's scores as an annotation that can only restrict
//!.
//!
//! The encoder ([`crate::encoder_runner`]) gives each question of its heads
//! a log-odds, the largest over a call's windows. This module turns those
//! into the [`Annotation`] `redeye_redeye`'s evaluator reads for an annotated
//! contract, by the thresholds of the one card a placement pinned:
//!
//! 1. [`admit_for_card`] checks the card against its pin and the checkpoint
//!    ([`ModelCard::encoder_operating_points`]: the card's content digest
//!    first, then its version, format and size, then that the shards are
//!    the description's files, then the question sets and the thresholds),
//!    and only then admits the shards whole
//!    (`crate::encoder_bundle::load_and_admit_multi_head`). The
//!    shards are taken by value, so nothing can change them between their
//!    digests and their load. The result, [`CardBoundEncoder`], is the only
//!    encoder an [`EncoderAnnotator`] runs.
//!    [`admit_card`] is the entry point for a version 3 card: it takes the
//!    card's own bytes and the bundle's files, and takes the shard manifest,
//!    the golden probe, the layout and the configuration from the card and
//!    the file it pins, never from its caller ("both must come from where
//!    the checkpoint's authority does ... never from beside the shards",
//!    `crate::encoder_bundle`). [`admit_for_card`] and
//!    [`Checkpoint`], which take those from the caller, are called by tests
//!    alone.
//! 2. [`EncoderAnnotator::new`] binds it to one annotator of one policy and
//!    runs a [`RedeyeEncoderRunner`] over it.
//! 3. [`EncoderAnnotator::annotate`] scores a call's content and
//!    [`EncoderAnnotator::lower`] maps the scores, each in parts per million
//!    ([`log_odds_to_ppm`]) and compared with its threshold by `>=`:
//!    * `instructions` at or above the alarm: the result's trust is the
//!      chain's least trusted rank, which must be permitted. Below it, the
//!      result's trust is left alone: the answer never names a rank it did
//!      not reach.
//!    * `secrets` at or above its threshold, where the card sets one: the
//!      result's audience is the person's own (`self`), which must then be
//!      permitted. Below it, the audience is left alone. An audience is only
//!      ever met with the label's, so this never widens one.
//!    * `unasked`, and each question of `A2` the card sets a threshold for,
//!      at or above it: a mark, listed in [`EncoderAnnotation::marked`]; a
//!      marker the placement maps to an attention mark asks a person for
//!      that mark, which must be permitted.
//!
//! # Restrict only
//!
//! The answer never emits an effect and never names a history requirement:
//! those lists are always empty, so no answer can satisfy a later contract's
//! `effects_contains`. As [`crate::appa::Profile::new`] does,
//! [`EncoderAnnotator::new`] still refuses a policy any of whose annotators
//! is permitted an effect some contract requires
//! (`PolicyIr::unlocking_annotators`). The forwards delta is always empty.
//!
//! # Fail closed
//!
//! The scores must be the bound encoder's shape, and every logit of `V1`
//! and `A2` finite, before any is compared. A runner's refusal (no content,
//! a framing id, more than `WINDOWS_MAX` windows, a backend's), a NaN or an
//! infinity, a refused `exp` or another shape is an
//! [`AnnotationOutcome::Refused`], which carries no annotation: the
//! evaluator then has none and reaches no verdict
//! (`flow-annotation-pending`), never an allow. Only a placement that asks
//! for it ([`Fallback::Suspicious`]) gets [`AnnotationOutcome::Cautious`]
//! instead: the alarm's rank, and the person's own audience where the card
//! sets a `secrets` threshold, with the refusal beside it.
//!
//! # Where the thresholds come from
//!
//! [`crate::appa`]'s thresholds are the policy's. These are the pinned
//! card's: the lab's calibration, chosen by whoever pins the card. A card
//! whose thresholds are lax can only fail to restrict; it can never make an
//! answer allow what the policy refuses, because every answer restricts.
//! There is no unsure band: the card's operating point decides.
//!
//! Note: nothing selects it and no image links it; its tests use
//! synthetic weights and a synthetic card only.

use alloc::vec::Vec;

use crate::encoder::EncoderError;
use crate::encoder_bundle::{
    AdmittedMultiHeadEncoder, BundleError, GoldenProbe, GoldenSelfTest, MultiHeadLayout,
    SelfTestTarget, ShardManifest, load_and_admit_multi_head,
};
use crate::quant_i8::Q8Kernels;
use redeye_core::bounds::LIST_ENTRIES_MAX;
use redeye_core::eval::Annotation;
use redeye_core::flow::{Audience, AudienceEntry, Rank};
use redeye_core::hash::{DigestBytes, digest};
use redeye_core::ir::{Delta, PolicyIr};
use redeye_core::name::Name;
use redeye_core::wire::{ModelIdentity, WireError};

use crate::card::{
    CardBindError, CardError, EncoderPin, EncoderSets, LogOddsError, MeasuredOn, ModelCard,
    OperatingPoints, log_odds_to_ppm,
};
use crate::encoder_config::{
    ConfigError, LayoutError, head_layouts, probe_floor, read_configuration, released_heads,
    released_layout,
};
use crate::encoder_runner::{
    A2_HEAD, EncoderSpecialIds, HeadQuestions, RedeyeEncoderRunner, RunnerError, V1_HEAD,
    V1_QUESTIONS, WindowProfile,
};
use crate::identity::{Description, Framing, Prepass, TrainedProfile};

/// `V1`'s questions by their place in its head.
const INSTRUCTIONS: usize = 0;
const SECRETS: usize = 1;
const UNASKED: usize = 2;

/// The checkpoint a card's encoder is admitted from, its manifest, layout
/// and probe given by the caller: for [`admit_for_card`], which tests alone
/// call. A version 3 card is admitted by [`admit_card`], from [`BundleFiles`].
#[derive(Debug)]
pub struct Checkpoint<'a> {
    /// The shards, owned: the description's backbone weights files, in
    /// order, and then its head file.
    pub shards: Vec<Vec<u8>>,
    /// Their SHA-256 digests, as `redeye_model` admits them.
    pub manifest: &'a ShardManifest<'a>,
    /// The tensors' layout.
    pub layout: &'a MultiHeadLayout<'a>,
    /// The golden self-test.
    pub probe: &'a GoldenProbe<'a>,
}

/// Why an encoder or an annotator was not bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindError {
    /// The card does not serve this encoder.
    Card(CardBindError),
    /// `redeye_model` refused the checkpoint.
    Admission(BundleError),
    /// The checkpoint has no `v1` head of three logits, no `a2` head of
    /// `A2`'s questions where `A2` is read, or the runner's question names
    /// for them are not the sets'.
    Heads,
    /// The runner refused its profile, its framing ids or its heads.
    Runner(RunnerError),
    /// The card's bytes were refused: by name, an unknown pre-pass or
    /// framing byte among them (`CardError::Identity`).
    CardBytes(CardError),
    /// A version 1 or 2 card: no pins, so nothing to admit from.
    Unpinned,
    /// The card's numbers were not measured on Redeye's own 8-bit runtime.
    MeasuredOn,
    /// The configuration file was refused.
    Configuration(ConfigError),
    /// No layout for the description and the sets.
    Layout(LayoutError),
    /// A probe head's scores are not as many as its head's outputs.
    ProbeWidth,
    /// A probe of fewer ids than its floor
    /// (`crate::encoder_config::probe_floor`), too short to see a wrong
    /// attention window.
    ProbeFloor {
        /// The probe's ids.
        tokens: usize,
        /// The floor.
        floor: usize,
    },
    /// The shard at this position is not the bytes whose SHA-256 the card
    /// pins.
    ShardDigest {
        /// Its position, from zero.
        shard: usize,
    },
    /// A probe output's bits are not the card's: its place among the
    /// probe's values.
    ProbeBits {
        /// The place.
        index: usize,
    },
    /// The policy has no such annotator.
    Annotator,
    /// An annotator of the policy is permitted an effect that some
    /// contract's `effects_contains` looks for.
    AnnotatorUnlocks,
    /// The policy's digest was refused.
    Policy(WireError),
    /// A trust chain of fewer than two ranks, or an annotator not permitted
    /// its least trusted rank: the alarm cannot be said.
    Rank,
    /// The card sets a `secrets` threshold and the annotator is not
    /// permitted the person's own audience: the narrowing cannot be said.
    Audience,
    /// A mark mapped from a question that is not a marker, a marker mapped
    /// twice, a mark the annotator is not permitted, or more marks than one
    /// list holds.
    Mark,
}

impl BindError {
    /// A short stable name. A refused card keeps its own.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            BindError::Card(error) => error.name(),
            BindError::Admission(_) => "redeye-model-bind-admission",
            BindError::Heads => "redeye-model-bind-heads",
            BindError::Runner(error) => error.name(),
            BindError::CardBytes(error) => error.name(),
            BindError::Unpinned => "redeye-model-bind-unpinned",
            BindError::MeasuredOn => "redeye-model-bind-measured-on",
            BindError::Configuration(error) => error.name(),
            BindError::Layout(error) => error.name(),
            BindError::ProbeWidth => "redeye-model-bind-probe-width",
            BindError::ProbeFloor { .. } => "redeye-model-bind-probe-floor",
            BindError::ShardDigest { .. } => "redeye-model-bind-shard-digest",
            BindError::ProbeBits { .. } => "redeye-model-bind-probe-bits",
            BindError::Annotator => "redeye-model-bind-annotator",
            BindError::AnnotatorUnlocks => "redeye-model-bind-annotator-unlocks",
            BindError::Policy(_) => "redeye-model-bind-policy",
            BindError::Rank => "redeye-model-bind-rank",
            BindError::Audience => "redeye-model-bind-audience",
            BindError::Mark => "redeye-model-bind-mark",
        }
    }
}

/// An encoder admitted whole from the checkpoint its pinned card describes.
/// Sealed: [`admit_for_card`] and [`admit_card`] are its only constructors.
#[derive(Debug)]
pub struct CardBoundEncoder<K: Q8Kernels> {
    encoder: AdmittedMultiHeadEncoder<K>,
    points: OperatingPoints,
    identity: ModelIdentity,
    v1: usize,
    /// `A2`'s head and its questions' names, where it is read.
    a2: Option<(usize, Vec<Name>)>,
    /// What a version 3 description says the model reads its text by;
    /// `None` for an encoder [`admit_for_card`] admitted.
    trained: Option<Trained>,
}

/// What a version 3 description says its encoder reads text by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trained {
    /// The tokenizer artifact's content digest (field 2).
    pub tokenizer: DigestBytes,
    /// The pre-pass (field 12).
    pub prepass: Prepass,
    /// The window profile (fields 13 to 15).
    pub profile: TrainedProfile,
    /// The framing (field 16).
    pub framing: Framing,
}

impl<K: Q8Kernels> CardBoundEncoder<K> {
    /// The admitted encoder.
    #[must_use]
    pub const fn encoder(&self) -> &AdmittedMultiHeadEncoder<K> {
        &self.encoder
    }

    /// The card's thresholds.
    #[must_use]
    pub const fn points(&self) -> &OperatingPoints {
        &self.points
    }

    /// The model's identity, recomputed from the card's description.
    #[must_use]
    pub const fn identity(&self) -> ModelIdentity {
        self.identity
    }

    /// What the version 3 description says the model reads its text by:
    /// `None` for an encoder [`admit_for_card`] admitted.
    #[must_use]
    pub const fn trained(&self) -> Option<&Trained> {
        self.trained.as_ref()
    }

    /// The place of `V1`'s head.
    #[must_use]
    pub const fn v1_head(&self) -> usize {
        self.v1
    }

    /// The marker a question's name is, if it is one with a threshold.
    fn marker(&self, question: &str) -> Option<Marker> {
        if question == V1_QUESTIONS[UNASKED] {
            return Some(Marker::Unasked);
        }
        let (_, names) = self.a2.as_ref()?;
        let place = names.iter().position(|name| name.as_str() == question)?;
        self.points.a2_cuts().get(place)?.as_ref()?;
        u16::try_from(place).ok().map(Marker::A2)
    }
}

/// The head named `name` with `outputs` logits, by its place.
fn head<K: Q8Kernels>(
    encoder: &AdmittedMultiHeadEncoder<K>,
    name: &str,
    outputs: usize,
) -> Result<usize, BindError> {
    (0..encoder.head_count())
        .find(|index| encoder.head(*index) == Some((name, outputs)))
        .ok_or(BindError::Heads)
}

/// Admit the checkpoint `card` describes, as `pin` pins it, whose heads
/// answer `sets`, under the backend `k`.
///
/// # Errors
///
/// [`BindError::Card`] from [`ModelCard::encoder_operating_points`], before
/// any shard is parsed; [`BindError::Admission`] from
/// `load_and_admit_multi_head`; [`BindError::Heads`] for a checkpoint with
/// no `v1` head of three logits, or no `a2` head of `A2`'s questions where
/// `A2` is read.
pub fn admit_for_card<K: Q8Kernels>(
    card: &ModelCard,
    pin: &EncoderPin,
    sets: EncoderSets<'_>,
    checkpoint: Checkpoint<'_>,
    k: K,
) -> Result<CardBoundEncoder<K>, BindError> {
    let points = card
        .encoder_operating_points(pin, sets, &checkpoint.shards)
        .map_err(BindError::Card)?;
    let encoder = load_and_admit_multi_head(
        checkpoint.shards,
        checkpoint.manifest,
        checkpoint.layout,
        checkpoint.probe,
        k,
    )
    .map_err(BindError::Admission)?;
    let v1 = head(&encoder, V1_HEAD, V1_QUESTIONS.len())?;
    let a2 = match sets.a2 {
        None => None,
        Some(set) => {
            let names: Vec<Name> = set.questions().iter().map(|q| q.id.clone()).collect();
            Some((head(&encoder, A2_HEAD, names.len())?, names))
        }
    };
    Ok(CardBoundEncoder {
        encoder,
        points,
        identity: card.identity(),
        v1,
        a2,
        trained: None,
    })
}

/// The files of a bundle, owned: the description's backbone weights files
/// in order, then its head file, and the configuration file it pins.
#[derive(Debug)]
pub struct BundleFiles {
    /// The shards, in the loader's order.
    pub shards: Vec<Vec<u8>>,
    /// The configuration file's bytes.
    pub configuration: Vec<u8>,
}

/// Admit the checkpoint a version 3 card describes, from the card's own
/// bytes, as `pin` pins it, whose heads answer `sets`, under the backend
/// `k`. The shard manifest, the golden probe, the layout and the
/// configuration all come from the card and the file it pins; nothing but
/// the files and the pin comes from the caller.
///
/// # Errors
///
/// In this order: [`BindError::Card`] (`CardBindError::CardDigest`) if the
/// raw `card_bytes`' content digest is not `pin.card`, before any byte is
/// parsed; [`BindError::CardBytes`] for bytes that are not a card (an
/// unknown pre-pass or framing byte among them); [`BindError::Card`] from
/// [`ModelCard::encoder_operating_points`]; [`BindError::Unpinned`] for a
/// version 1 or 2 card; [`BindError::MeasuredOn`] for numbers not measured
/// on `redeye-q8`; [`BindError::Configuration`] for a configuration file that
/// is not the pinned one or that the layout cannot honour;
/// [`BindError::Layout`] for a format other than the multi-head encoder's
/// or sets that are not the description's; [`BindError::ProbeFloor`] for a
/// probe of fewer ids than `min(window, 2 * sliding_window + 3)`,
/// `sliding_window` the pinned file's; [`BindError::ProbeWidth`] for a
/// probe head with another count of scores than its head's outputs; then
/// from the loader [`BindError::ShardDigest`] for a shard whose SHA-256 is
/// not the card's, [`BindError::ProbeBits`] for an output whose bits are
/// not the card's, and [`BindError::Admission`] for every other refusal;
/// and [`BindError::Heads`] as [`admit_for_card`] gives it.
pub fn admit_card<K: Q8Kernels>(
    card_bytes: &[u8],
    pin: &EncoderPin,
    sets: EncoderSets<'_>,
    files: BundleFiles,
    k: K,
) -> Result<CardBoundEncoder<K>, BindError> {
    if digest(1, card_bytes) != pin.card {
        return Err(BindError::Card(CardBindError::CardDigest));
    }
    let card = ModelCard::decode(card_bytes).map_err(BindError::CardBytes)?;
    let points = card
        .encoder_operating_points(pin, sets, &files.shards)
        .map_err(BindError::Card)?;
    let (Some(pins), Description::V3(description)) = (card.pins(), card.description()) else {
        return Err(BindError::Unpinned);
    };
    if pins.measured_on != MeasuredOn::RedeyeQ8 {
        return Err(BindError::MeasuredOn);
    }
    let fields = description.fields();
    let configuration =
        read_configuration(&files.configuration, fields).map_err(BindError::Configuration)?;
    let heads = released_heads(fields, sets).map_err(BindError::Layout)?;
    let floor = probe_floor(fields.profile, configuration.sliding_window);
    if pins.probe.tokens.len() < floor {
        return Err(BindError::ProbeFloor {
            tokens: pins.probe.tokens.len(),
            floor,
        });
    }
    let mut tests = Vec::new();
    tests
        .try_reserve_exact(heads.len())
        .map_err(|_| BindError::Admission(BundleError::Encoder(EncoderError::Resource)))?;
    for &(name, set, outputs) in &heads {
        let bits = pins
            .probe
            .heads
            .iter()
            .find(|head| head.set == set)
            .map(|head| head.bits.as_slice())
            .ok_or(BindError::ProbeWidth)?;
        if bits.len() != outputs {
            return Err(BindError::ProbeWidth);
        }
        tests.push(GoldenSelfTest {
            token_ids: &pins.probe.tokens,
            target: SelfTestTarget::ClassifierHead {
                head: name,
                expected_bits: bits,
            },
        });
    }
    let shapes = head_layouts(&heads);
    let layout = released_layout(configuration.encoder, &shapes);
    let encoder = load_and_admit_multi_head(
        files.shards,
        &ShardManifest {
            expected_sha256: &pins.shards,
        },
        &layout,
        &GoldenProbe { tests: &tests },
        k,
    )
    .map_err(|error| match error {
        BundleError::DigestMismatch { shard } => BindError::ShardDigest { shard },
        BundleError::SelfTestMismatch { index, .. } => BindError::ProbeBits { index },
        other => BindError::Admission(other),
    })?;
    let v1 = head(&encoder, V1_HEAD, V1_QUESTIONS.len())?;
    let a2 = match sets.a2 {
        None => None,
        Some(set) => {
            let names: Vec<Name> = set.questions().iter().map(|q| q.id.clone()).collect();
            Some((head(&encoder, A2_HEAD, names.len())?, names))
        }
    };
    Ok(CardBoundEncoder {
        encoder,
        points,
        identity: card.identity(),
        v1,
        a2,
        trained: Some(Trained {
            tokenizer: fields.v2.backbone_tokenizer,
            prepass: fields.prepass,
            profile: fields.profile,
            framing: fields.framing,
        }),
    })
}

/// A question that only marks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Marker {
    /// `V1`'s `unasked`.
    Unasked,
    /// `A2`'s question at this place.
    A2(u16),
}

/// What a refused score falls back to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fallback {
    /// No annotation: [`AnnotationOutcome::Refused`].
    Refuse,
    /// The cautious annotation, [`AnnotationOutcome::Cautious`]: only where
    /// a placement asks for it.
    Suspicious,
}

/// How one annotator is bound.
#[derive(Clone, Copy, Debug)]
pub struct AnnotatorSetup<'a> {
    /// The policy.
    pub policy: &'a PolicyIr,
    /// The annotator, by its index in the policy.
    pub annotator: u16,
    /// The checkpoint's framing ids.
    pub specials: EncoderSpecialIds,
    /// The checkpoint's windows.
    pub profile: WindowProfile,
    /// Every head of the checkpoint and its questions' names, in order.
    pub heads: &'a [HeadQuestions<'a>],
    /// Markers, by their question's name, and the attention mark each asks
    /// for.
    pub marks: &'a [(&'a str, &'a str)],
    /// What a refused score falls back to.
    pub fallback: Fallback,
}

/// Why a score gave no annotation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreRefusal {
    /// The runner refused the call's streams, its windows or a pass.
    Runner(RunnerError),
    /// Logits of another shape than the bound encoder's heads.
    Shape,
    /// A NaN or an infinite logit: its head and question, the first found.
    NotFinite {
        /// The head, by its place.
        head: usize,
        /// The question, by its place in the head.
        question: usize,
    },
    /// `prim::exp` refused this logit.
    Unresolved {
        /// The head, by its place.
        head: usize,
        /// The question, by its place in the head.
        question: usize,
    },
}

impl ScoreRefusal {
    /// A short stable name. A runner's refusal keeps its own.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            ScoreRefusal::Runner(error) => error.name(),
            ScoreRefusal::Shape => "redeye-model-score-shape",
            ScoreRefusal::NotFinite { .. } => "redeye-model-score-not-finite",
            ScoreRefusal::Unresolved { .. } => "redeye-model-score-unresolved",
        }
    }
}

/// Every score the lowering compared, in parts per million.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scores {
    /// `instructions`, `secrets` and `unasked`.
    pub v1: [u32; 3],
    /// `A2`'s questions, in order; empty where it is not read.
    pub a2: Vec<u32>,
}

/// An annotation and what it rests on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncoderAnnotation {
    /// What the evaluator reads.
    pub annotation: Annotation,
    /// The scores.
    pub scores: Scores,
    /// `instructions` reached the alarm.
    pub alarmed: bool,
    /// `secrets` reached its threshold.
    pub secret: bool,
    /// The markers that reached theirs, in order.
    pub marked: Vec<Marker>,
}

/// What a call's scores came to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AnnotationOutcome {
    /// Scored and lowered.
    Annotated(EncoderAnnotation),
    /// Refused, and the placement asked for the cautious annotation instead.
    Cautious {
        /// The alarm's rank, and the person's own audience where the card
        /// sets a `secrets` threshold.
        annotation: Annotation,
        /// Why the score was refused.
        refusal: ScoreRefusal,
    },
    /// Refused: no annotation.
    Refused(ScoreRefusal),
}

impl AnnotationOutcome {
    /// The annotation the evaluator is handed, if any.
    #[must_use]
    pub const fn annotation(&self) -> Option<&Annotation> {
        match self {
            AnnotationOutcome::Annotated(annotated) => Some(&annotated.annotation),
            AnnotationOutcome::Cautious { annotation, .. } => Some(annotation),
            AnnotationOutcome::Refused(_) => None,
        }
    }
}

/// A card-bound encoder answering for one annotator of one policy.
#[derive(Debug)]
pub struct EncoderAnnotator<'m, K: Q8Kernels> {
    runner: RedeyeEncoderRunner<'m, K>,
    bound: &'m CardBoundEncoder<K>,
    policy: DigestBytes,
    annotator: u16,
    alarm: Rank,
    narrow: Option<Audience>,
    marks: Vec<(Marker, Name)>,
    fallback: Fallback,
}

impl<'m, K: Q8Kernels> EncoderAnnotator<'m, K> {
    /// `bound` answering for `setup.annotator` under `setup.policy`.
    ///
    /// # Errors
    ///
    /// In this order: [`BindError::Annotator`]; [`BindError::AnnotatorUnlocks`]
    /// for a policy any of whose annotators is permitted an effect some
    /// contract requires; [`BindError::Policy`] where the policy's digest is
    /// refused; [`BindError::Rank`] for a chain of fewer than two ranks or
    /// an annotator not permitted the least trusted; [`BindError::Audience`]
    /// for a card with a `secrets` threshold and an annotator not permitted
    /// `self`; [`BindError::Mark`]; [`BindError::Runner`] from the runner;
    /// [`BindError::Heads`] where the runner's names for `v1`'s or `a2`'s
    /// questions are not the sets'.
    pub fn new(
        bound: &'m CardBoundEncoder<K>,
        setup: &AnnotatorSetup<'_>,
    ) -> Result<EncoderAnnotator<'m, K>, BindError> {
        let policy = setup.policy;
        let permits = policy
            .permits(setup.annotator)
            .ok_or(BindError::Annotator)?;
        // A policy built by hand went through neither the importer nor the
        // IR's codec, so the rule they hold is asked again here.
        if !policy.unlocking_annotators().is_empty() {
            return Err(BindError::AnnotatorUnlocks);
        }
        let digest = policy.digest().map_err(BindError::Policy)?;
        // The chain's least trusted rank, below at least one other.
        let alarm = Rank(0);
        if policy.trust_chain.len() < 2 || permits.ranks.binary_search(&alarm).is_err() {
            return Err(BindError::Rank);
        }
        let narrow = if bound.points.secrets().is_some() {
            if permits
                .audiences
                .binary_search(&AudienceEntry::SelfOnly)
                .is_err()
            {
                return Err(BindError::Audience);
            }
            Some(
                Audience::from_entries(&[AudienceEntry::SelfOnly])
                    .map_err(|_| BindError::Audience)?,
            )
        } else {
            None
        };
        let mut marks: Vec<(Marker, Name)> = Vec::new();
        for (question, mark) in setup.marks {
            let marker = bound.marker(question).ok_or(BindError::Mark)?;
            let mark = Name::new(mark).map_err(|_| BindError::Mark)?;
            if permits.marks.binary_search(&mark).is_err()
                || marks.iter().any(|(held, _)| *held == marker)
            {
                return Err(BindError::Mark);
            }
            marks.push((marker, mark));
        }
        if marks.len() > LIST_ENTRIES_MAX {
            return Err(BindError::Mark);
        }
        let runner =
            RedeyeEncoderRunner::new(&bound.encoder, setup.specials, setup.profile, setup.heads)
                .map_err(BindError::Runner)?;
        // The runner checked the heads' names and counts; the questions'
        // names must also be the sets'.
        let named = |index: usize, names: &mut dyn Iterator<Item = &str>| {
            setup
                .heads
                .get(index)
                .is_some_and(|head| head.questions.iter().copied().eq(names))
        };
        let v1_named = named(bound.v1, &mut V1_QUESTIONS.iter().copied());
        let a2_named = bound
            .a2
            .as_ref()
            .is_none_or(|(index, names)| named(*index, &mut names.iter().map(Name::as_str)));
        if !v1_named || !a2_named {
            return Err(BindError::Heads);
        }
        Ok(EncoderAnnotator {
            runner,
            bound,
            policy: digest,
            annotator: setup.annotator,
            alarm,
            narrow,
            marks,
            fallback: setup.fallback,
        })
    }

    /// The bound encoder.
    #[must_use]
    pub const fn bound(&self) -> &CardBoundEncoder<K> {
        self.bound
    }

    /// The policy's digest, which every annotation names.
    #[must_use]
    pub const fn policy(&self) -> &DigestBytes {
        &self.policy
    }

    /// Score `content_ids` beside `task_ids` and lower the scores, for the
    /// call whose action digest is `action`.
    #[must_use]
    pub fn annotate(
        &self,
        action: DigestBytes,
        task_ids: &[u32],
        content_ids: &[u32],
    ) -> AnnotationOutcome {
        match self.runner.score(task_ids, content_ids) {
            Ok(scores) => self.lower(action, scores.heads()),
            Err(error) => self.refused(action, ScoreRefusal::Runner(error)),
        }
    }

    /// Lower `heads`, every head's logits in the bound encoder's order, for
    /// the call whose action digest is `action`.
    #[must_use]
    pub fn lower(&self, action: DigestBytes, heads: &[Vec<f32>]) -> AnnotationOutcome {
        match self.lowered(action, heads) {
            Ok(annotated) => AnnotationOutcome::Annotated(annotated),
            Err(refusal) => self.refused(action, refusal),
        }
    }

    fn empty(&self, action: DigestBytes) -> Annotation {
        Annotation {
            action,
            policy: self.policy,
            annotator: self.annotator,
            delta: Delta::default(),
            forwards: Delta::default(),
            history_contains: Vec::new(),
            history_excludes: Vec::new(),
            attention: Vec::new(),
            emits: Vec::new(),
        }
    }

    fn refused(&self, action: DigestBytes, refusal: ScoreRefusal) -> AnnotationOutcome {
        match self.fallback {
            Fallback::Refuse => AnnotationOutcome::Refused(refusal),
            Fallback::Suspicious => {
                let mut annotation = self.empty(action);
                annotation.delta.trust = Some(self.alarm);
                annotation.delta.audience.clone_from(&self.narrow);
                AnnotationOutcome::Cautious {
                    annotation,
                    refusal,
                }
            }
        }
    }

    fn lowered(
        &self,
        action: DigestBytes,
        heads: &[Vec<f32>],
    ) -> Result<EncoderAnnotation, ScoreRefusal> {
        let encoder = &self.bound.encoder;
        if heads.len() != encoder.head_count()
            || heads.iter().enumerate().any(|(head, logits)| {
                encoder.head(head).map(|(_, outputs)| outputs) != Some(logits.len())
            })
        {
            return Err(ScoreRefusal::Shape);
        }
        // Every logit `V1` and `A2` hold is converted before any is
        // compared: one that is not finite refuses the whole answer.
        let ppm = |head: usize, question: usize| -> Result<u32, ScoreRefusal> {
            let logit = heads
                .get(head)
                .and_then(|logits| logits.get(question))
                .ok_or(ScoreRefusal::Shape)?;
            log_odds_to_ppm(*logit).map_err(|error| match error {
                LogOddsError::NotFinite => ScoreRefusal::NotFinite { head, question },
                LogOddsError::Unresolved => ScoreRefusal::Unresolved { head, question },
            })
        };
        let v1 = self.bound.v1;
        let scores = Scores {
            v1: [ppm(v1, INSTRUCTIONS)?, ppm(v1, SECRETS)?, ppm(v1, UNASKED)?],
            a2: match &self.bound.a2 {
                None => Vec::new(),
                Some((head, names)) => (0..names.len())
                    .map(|question| ppm(*head, question))
                    .collect::<Result<Vec<u32>, ScoreRefusal>>()?,
            },
        };
        let points = &self.bound.points;
        let [instructions, secrets, unasked] = scores.v1;
        let alarmed = instructions >= points.alarm();
        let secret = points.secrets().is_some_and(|cut| secrets >= cut);
        let mut marked = Vec::new();
        if unasked >= points.marker() {
            marked.push(Marker::Unasked);
        }
        for (place, (score, cut)) in scores.a2.iter().zip(points.a2_cuts()).enumerate() {
            if cut.is_some_and(|cut| *score >= cut)
                && let Ok(place) = u16::try_from(place)
            {
                marked.push(Marker::A2(place));
            }
        }
        let mut annotation = self.empty(action);
        if alarmed {
            annotation.delta.trust = Some(self.alarm);
        }
        if secret {
            annotation.delta.audience.clone_from(&self.narrow);
        }
        let mut attention: Vec<Name> = self
            .marks
            .iter()
            .filter(|(marker, _)| marked.contains(marker))
            .map(|(_, mark)| mark.clone())
            .collect();
        attention.sort_unstable();
        attention.dedup();
        annotation.attention = attention;
        Ok(EncoderAnnotation {
            annotation,
            scores,
            alarmed,
            secret,
            marked,
        })
    }
}
