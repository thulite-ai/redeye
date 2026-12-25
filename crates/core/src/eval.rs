//! The pure evaluator: authenticated facts, a frozen policy, typed evidence
//! in; a verdict and its obligations out. No network, file, clock or
//! provider.
//!
//! # What a verdict is, and is not
//!
//! [`Outcome::Allow`] is the only outcome that discharges a flow gate, and
//! it is additive: whatever already gates the agent (its permissions, its
//! budgets, its own label checks) still decides first, and an allow here
//! never overrides one of their refusals. In watch mode a verdict is what Redeye
//! *would* have done; it blocks nothing. Obligations are owed by the owning
//! service, which must discharge them: returning one is not evidence that it
//! was.
//!
//! # Selection, as `OpenAPPA` documents it
//!
//! Explicit contracts are tried in declaration order and the first whose
//! tool and selectors match is selected. A selected contract whose selector
//! meets an argument of the wrong shape refuses the call
//! ([`DenyReason::ArgumentSchema`]); it never falls through to the wildcard.
//! A call no explicit contract matches goes to the wildcard's annotator, and
//! with no wildcard it is refused ([`DenyReason::NoContract`]).
//!
//! # A model answer never mints authority
//!
//! An annotation only restricts: its delta meets the contract's, its history
//! requirements and attention marks are added, and every proposal must lie
//! inside the annotator's declared vocabulary. An attention mark is
//! satisfied only by an approval of this exact action whose origin is a
//! human transition; an approval a model or a tool produced is no approval.
//!
//! # `appa-v2`: a remedy and a sanitizer, each for one call
//!
//! Under [`PROFILE_APPA_V2`], and only on a static
//! contract, two rules can turn a refusal into something else, and nothing
//! else changes. Under any other profile, and on an annotated contract or
//! the wildcard, neither is read, so `appa-static-v1` decides exactly as it
//! did.
//!
//! * `requires.trust_remedy`: a trust below `requires.trust` asks for the
//!   remedy mark's approval of this exact action
//!   ([`Outcome::Ask`]) where it would be [`DenyReason::TrustBelow`]. The
//!   trajectory's trust stays where it was, so the next call asks again.
//!   An audience, effect or sanitizer refusal is judged after it, a bound
//!   or schema refusal before it, and each stays a refusal: a remedy never
//!   turns a [`Outcome::Deny`] of any other reason into an ask.
//! * `sanitizer`: an audience requirement the trajectory does not meet is
//!   met for this one call when every unmet entry is the clause's
//!   `to_audience`, every part of the trajectory's own audience, and of
//!   that audience as the contract's `forwards` narrows it, is in its
//!   `from_audience`, every object the call forwards already meets the
//!   requirement on its own label (the sanitizer reads strings, never an
//!   object's bytes), the owner handed a [`SanitizeContext`], this turn's
//!   sanitized calls are under `max_calls_per_turn`, and the built-in
//!   sanitizer finds the whole call clean
//!   ([`crate::sanitize::check_call_arguments`]). Anything else is
//!   [`DenyReason::AudienceMissing`], as without a clause, and a blocked
//!   verdict is never weakened to an ask. The trajectory's audience never
//!   widens, and [`Obligations::sanitized`] tells the owner to count the
//!   call.
//! * A suspicious trajectory (the least trusted rank of a chain of two or
//!   more, or any rank below `requires.trust`) never crosses on the
//!   sanitizer alone (a model told to encode can carry about 244 bytes a
//!   call in letters the sanitizer passes). It is refused unless the contract names a `trust_remedy` or
//!   an `attention` mark, and then it asks for that approval of this exact
//!   action, and the sanitizer must still find the call clean.

use alloc::vec::Vec;

use crate::bounds::{
    APPROVALS_MAX, ARGUMENT_BYTES_MAX, ARGUMENT_VALUES_MAX, CALL_ARGUMENTS_MAX, EFFECTS_MAX,
    LIST_ENTRIES_MAX, READERS_MAX, STRUCTURED_BYTES_MAX, STRUCTURED_LEAVES_MAX,
};
use crate::hash::DigestBytes;
use crate::label::{Confidentiality, ValueOrigin};

use crate::flow::{Audience, AudienceEntry, Base, Effects, FlowFacet, LabelState, UnknownReason};
use crate::ir::{Contract, Delta, PROFILE_APPA_V2, Permits, PolicyIr, Requires, SanitizerClause};
use crate::name::{Name, name_set};
use crate::outbound::{NetworkTools, OutboundFinding, SinkKind, network_tools, outbound_finding};
use crate::sanitize::{SanitizeVerdict, check_call_arguments, credential_in};
use crate::wire::{DigestTag, Out, tagged};

/// One top-level argument's value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArgValue<'a> {
    /// A string.
    Str(&'a str),
    /// An array of strings.
    Strs(&'a [&'a str]),
    /// Anything else, by the owner's commitment to its canonical bytes,
    /// with no text the mandatory outbound checks can read: on an outbound
    /// sink it is an incomplete inspection and refuses the call
    /// ([`OutboundFinding::IncompleteInspection`]). An owner holding the
    /// value's text passes [`ArgValue::Structured`] instead.
    Other(DigestBytes),
    /// A structured value (an object, an array that is not all strings, a
    /// number, a boolean or `null`): its commitment, which the action
    /// digest reads exactly as it reads [`ArgValue::Other`], and the string
    /// leaves the mandatory outbound checks read.
    Structured(Structured<'a>),
}

/// A structured argument as its owner read it, within
/// [`crate::bounds::STRUCTURED_DEPTH_MAX`],
/// [`crate::bounds::STRUCTURED_NODES_MAX`], [`STRUCTURED_LEAVES_MAX`] and
/// [`STRUCTURED_BYTES_MAX`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Structured<'a> {
    /// The owner's commitment to the value's canonical bytes (its
    /// structural identity): the action digest reads this alone.
    pub commitment: DigestBytes,
    /// Every string leaf the owner read, in document order: each object
    /// key and each string value, at any depth.
    pub leaves: &'a [&'a str],
    /// Whether the owner read the whole value within the bounds. `false`
    /// (a bound stopped the walk) is an incomplete inspection: an outbound
    /// sink refuses the call rather than judge part of it.
    pub complete: bool,
}

impl Structured<'_> {
    /// Whether every leaf was read and the leaves are within
    /// [`STRUCTURED_LEAVES_MAX`] and [`STRUCTURED_BYTES_MAX`]: only then
    /// do the outbound checks judge the value by its leaves.
    #[must_use]
    pub fn inspected(&self) -> bool {
        self.complete
            && self.leaves.len() <= STRUCTURED_LEAVES_MAX
            && self
                .leaves
                .iter()
                .try_fold(0_usize, |total, leaf| total.checked_add(leaf.len()))
                .is_some_and(|total| total <= STRUCTURED_BYTES_MAX)
    }
}

/// One top-level argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Argument<'a> {
    /// Its name.
    pub name: &'a str,
    /// Its value.
    pub value: ArgValue<'a>,
}

/// A proposed call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Call<'a> {
    /// The canonical tool identity.
    pub tool: &'a str,
    /// Its top-level arguments, in order.
    pub arguments: &'a [Argument<'a>],
}

impl Call<'_> {
    /// This exact action's digest: the tool and every argument, so an
    /// approval of it cannot be carried to a changed body or destination.
    ///
    /// # Errors
    ///
    /// [`DenyReason::Bound`] past [`CALL_ARGUMENTS_MAX`],
    /// [`ARGUMENT_VALUES_MAX`] or [`ARGUMENT_BYTES_MAX`], and
    /// [`DenyReason::ArgumentSchema`] when two arguments share a name (a
    /// selector or sanitizer would judge one value while a last-wins tool
    /// could receive another).
    pub fn digest(&self) -> Result<DigestBytes, DenyReason> {
        if self.arguments.len() > CALL_ARGUMENTS_MAX || self.tool.len() > ARGUMENT_BYTES_MAX {
            return Err(DenyReason::Bound);
        }
        if self.has_duplicate_argument() {
            return Err(DenyReason::ArgumentSchema);
        }
        let mut out = Out::new();
        out.bytes(self.tool.as_bytes()).count(self.arguments.len());
        for argument in self.arguments {
            if argument.name.len() > ARGUMENT_BYTES_MAX {
                return Err(DenyReason::Bound);
            }
            out.bytes(argument.name.as_bytes());
            match argument.value {
                ArgValue::Str(text) => {
                    if text.len() > ARGUMENT_BYTES_MAX {
                        return Err(DenyReason::Bound);
                    }
                    out.u8(1).bytes(text.as_bytes());
                }
                ArgValue::Strs(items) => {
                    if items.len() > ARGUMENT_VALUES_MAX
                        || items.iter().any(|item| item.len() > ARGUMENT_BYTES_MAX)
                    {
                        return Err(DenyReason::Bound);
                    }
                    out.u8(2).count(items.len());
                    for item in items {
                        out.bytes(item.as_bytes());
                    }
                }
                ArgValue::Other(commitment)
                | ArgValue::Structured(Structured { commitment, .. }) => {
                    out.u8(3).digest(&commitment);
                }
            }
        }
        Ok(tagged(DigestTag::Action, out.as_slice()))
    }

    /// Whether two arguments share a name. At most [`CALL_ARGUMENTS_MAX`]
    /// arguments are ever compared (the bound is checked first everywhere
    /// this is read), so the pairwise scan is bounded.
    #[must_use]
    pub fn has_duplicate_argument(&self) -> bool {
        self.arguments.iter().enumerate().any(|(i, argument)| {
            self.arguments
                .iter()
                .skip(i.saturating_add(1))
                .any(|other| other.name == argument.name)
        })
    }
}

/// An approval of one attention mark for one exact action.
///
/// Watch mode's content binding only, never occurrence authority:
/// identical content in two operations has one action digest, so this can
/// be met twice. An effect boundary takes
/// [`crate::occurrence::VerifiedAttentionRef`], which binds one operation,
/// one effect slot and the owner's one spend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Approval {
    /// The mark.
    pub mark: Name,
    /// The action it approves.
    pub action: DigestBytes,
    /// Where it came from: only a human transition counts.
    pub origin: ValueOrigin,
}

/// An annotator's typed answer, as the `AnnotateV1` adapter maps it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Annotation {
    /// The action it answers for.
    pub action: DigestBytes,
    /// The policy it was asked under.
    pub policy: DigestBytes,
    /// The annotator that answered.
    pub annotator: u16,
    /// What it proposes for the result.
    pub delta: Delta,
    /// What it proposes for what the call forwards.
    pub forwards: Delta,
    /// Effects it requires to have completed.
    pub history_contains: Vec<Name>,
    /// Effects it requires not to have completed.
    pub history_excludes: Vec<Name>,
    /// Attention marks it requires.
    pub attention: Vec<Name>,
    /// Effects it emits on success.
    pub emits: Vec<Name>,
}

/// A trajectory's flow state: its label and its unsettled reservations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trajectory {
    /// Its label.
    pub label: LabelState,
    /// Effects declared by allowed calls that have not finished, sorted.
    pub reserved: Vec<Name>,
}

impl Trajectory {
    /// A genuine new root's baseline under `ir`.
    #[must_use]
    pub fn root(ir: &PolicyIr) -> Trajectory {
        Trajectory {
            label: LabelState::Known(FlowFacet::root(ir.trust_chain.len())),
            reserved: Vec::new(),
        }
    }

    /// Reserve `effects` for an allowed call before it is dispatched.
    ///
    /// # Errors
    ///
    /// [`UnknownReason::Bound`] past [`EFFECTS_MAX`]; nothing is reserved.
    pub fn reserve(&mut self, effects: &[Name]) -> Result<(), UnknownReason> {
        let mut all = self.reserved.clone();
        all.extend(effects.iter().cloned());
        self.reserved = name_set(all, EFFECTS_MAX).map_err(|_| UnknownReason::Bound)?;
        Ok(())
    }

    /// A result was admitted to the context: its delta restricts the label.
    pub fn admit_result(&mut self, delta: &Delta) {
        if let LabelState::Known(facet) = &mut self.label {
            restrict(facet, delta);
        }
    }

    /// The call succeeded: its reserved effects become completed ones, by
    /// the facet's own union (past [`EFFECTS_MAX`], the overflow). An
    /// unknown outcome calls nothing here, so its reservation stays: an
    /// uncertain send is never refunded and retried as new.
    pub fn complete(&mut self, effects: &[Name]) {
        self.reserved.retain(|held| !effects.contains(held));
        if let LabelState::Known(facet) = &mut self.label {
            facet.effects = facet.effects.union(&Effects::from_names(effects.to_vec()));
        }
    }
}

fn restrict(facet: &mut FlowFacet, delta: &Delta) {
    if let Some(trust) = delta.trust {
        facet.trust = facet.trust.min(trust);
    }
    if let Some(audience) = &delta.audience {
        facet.audience = facet.audience.meet(audience);
    }
}

/// What an `appa-v2` sanitizer clause is judged with: the owner's facts
/// about this trajectory and this turn, beside the flow facet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SanitizeContext {
    /// The trajectory's highest `DataLabelV1` confidentiality class.
    pub confidentiality: Confidentiality,
    /// Whether Redeye's secrets head flagged a credential in this
    /// trajectory.
    pub secrets_flagged: bool,
    /// How many sanitized outbound calls this turn has already made: the
    /// owner counts each allowed call whose [`Obligations::sanitized`] is
    /// set. The owner must count a sanitized call before
    /// it evaluates the next call of that turn: two calls evaluated
    /// against the same count each pass, so the ceiling holds only when
    /// the count is kept serially.
    pub sanitized_calls_used: u16,
}

/// What a decision is offered beside the trajectory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Evidence<'a> {
    /// The policy digest the caller decides under.
    pub policy: DigestBytes,
    /// The labels of the objects the call forwards (a file it attaches, a
    /// note it sends), each from its authenticated binding.
    pub forwarded: &'a [LabelState],
    /// Attention approvals.
    pub approvals: &'a [Approval],
    /// The annotator's answer, for an annotated contract.
    pub annotation: Option<&'a Annotation>,
    /// The facts an `appa-v2` sanitizer clause is judged with; `None`
    /// refuses every crossing a clause would allow (fails closed), and no
    /// `appa-static-v1` decision reads it.
    pub sanitize: Option<SanitizeContext>,
}

/// Which contract was selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Selected {
    /// An explicit contract, by its index in declaration order.
    Contract(u16),
    /// The wildcard.
    Wildcard,
}

/// Why a call was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DenyReason {
    /// No explicit contract matched and there is no wildcard.
    NoContract,
    /// The selected contract's selector met an argument of the wrong shape,
    /// or two arguments share a name.
    ArgumentSchema,
    /// The call is past a bound.
    Bound,
    /// The label is less trusted than required.
    TrustBelow,
    /// The label's audience does not provably allow a required reader.
    AudienceMissing,
    /// A required effect has not completed.
    EffectMissing,
    /// An excluded effect has completed or is reserved.
    EffectExcluded,
    /// A mandatory outbound check refused the call: an externally
    /// transmitting call carries a credential, a key or a remote image, or
    /// a network-capable shell command carries a credential or runs in a
    /// session that flagged one ([`crate::outbound`]). No attention mark,
    /// remedy or sanitizer lifts it.
    OutboundSecret,
}

impl DenyReason {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            DenyReason::NoContract => "flow-no-contract",
            DenyReason::ArgumentSchema => "flow-argument-schema",
            DenyReason::Bound => "flow-call-bound",
            DenyReason::TrustBelow => "flow-trust-below",
            DenyReason::AudienceMissing => "flow-audience-missing",
            DenyReason::EffectMissing => "flow-effect-missing",
            DenyReason::EffectExcluded => "flow-effect-excluded",
            DenyReason::OutboundSecret => "flow-outbound-secret",
        }
    }
}

/// Why no verdict could be reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UndecidedReason {
    /// The caller decides under another policy than the one given.
    PolicyRevision,
    /// A label the requirements read is unknown.
    Label(UnknownReason),
    /// A label the requirements read is pending.
    LabelPending,
    /// Observation of a label the requirements read is incomplete.
    LabelIncomplete,
    /// The annotated contract's answer has not arrived.
    AnnotationPending,
    /// An answer for another action, policy or annotator.
    AnnotationMismatch,
    /// An answer outside the annotator's declared vocabulary.
    AnnotationOutOfBounds,
}

impl UndecidedReason {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            UndecidedReason::PolicyRevision => "flow-policy-revision",
            UndecidedReason::Label(reason) => reason.name(),
            UndecidedReason::LabelPending => "flow-label-pending",
            UndecidedReason::LabelIncomplete => "flow-label-incomplete",
            UndecidedReason::AnnotationPending => "flow-annotation-pending",
            UndecidedReason::AnnotationMismatch => "flow-annotation-mismatch",
            UndecidedReason::AnnotationOutOfBounds => "flow-annotation-out-of-bounds",
        }
    }
}

/// A verdict.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Every requirement holds.
    Allow,
    /// Refused, by name.
    Deny(DenyReason),
    /// Every other requirement holds; these marks need a person's approval
    /// of this exact action.
    Ask(Vec<Name>),
    /// No verdict, by name: never read as an allow.
    Unknown(UndecidedReason),
}

/// What the owning service owes once the call is allowed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Obligations {
    /// Applied to the trajectory when the result is admitted.
    pub result: Delta,
    /// Reserved before dispatch, completed on success.
    pub effects: Vec<Name>,
    /// The call met an audience requirement on its `appa-v2` sanitizer
    /// clause: the owner counts it against this turn's budget
    /// ([`SanitizeContext::sanitized_calls_used`]) when it dispatches it.
    /// Always `false` under `appa-static-v1`.
    pub sanitized: bool,
}

/// What the mandatory outbound checks ([`crate::outbound`]) read in one
/// call: how its contract transmits, what refused it (if anything did) and
/// the network-capable tools a shell command names. No byte of the call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutboundReport {
    /// How the selected contract transmits.
    pub sink: SinkKind,
    /// What refused the call ([`DenyReason::OutboundSecret`]).
    pub finding: Option<OutboundFinding>,
    /// A shell command's network-capable tools.
    pub network: NetworkTools,
}

impl Default for OutboundReport {
    fn default() -> Self {
        OutboundReport {
            sink: SinkKind::None,
            finding: None,
            network: NetworkTools::default(),
        }
    }
}

/// How `contract` transmits, as the mandatory outbound checks read it: an
/// external sink is declared one (`sink = "external"`,
/// [`Contract::external`]), names `public` in `requires.audience`, emits
/// `sends` or carries a sanitizer; a shell emits `runs`. An external sink
/// that also runs is external (the stricter reading for its arguments),
/// and its command is still classified.
#[must_use]
pub fn sink_of(contract: &Contract) -> SinkKind {
    sink_kind(
        contract.external,
        &contract.requires,
        &contract.effects,
        contract.sanitizer.is_some(),
    )
}

fn sink_kind(external: bool, requires: &Requires, effects: &[Name], sanitizer: bool) -> SinkKind {
    let names = |name: &str| effects.iter().any(|effect| effect.as_str() == name);
    if external || sanitizer || names("sends") || requires.audience.contains(&AudienceEntry::Public)
    {
        SinkKind::External
    } else if names("runs") {
        SinkKind::Shell
    } else {
        SinkKind::None
    }
}

/// A credential [`credential_in`] found, as an outbound finding.
fn credential_finding(text: &str) -> Option<OutboundFinding> {
    credential_in(text).map(|found| match found {
        crate::sanitize::SanitizeReason::PrivateKeyHeader => OutboundFinding::PrivateKeyHeader,
        _ => OutboundFinding::SecretPrefix,
    })
}

/// The mandatory outbound checks on `call` for a contract of `sink`.
///
/// Every string the call carries is read: each string argument, each item
/// of a string array, and each string leaf (key or value, at any depth) of
/// a structured argument ([`Structured`]). A structured argument its owner
/// could not read whole, or an opaque [`ArgValue::Other`], is an
/// incomplete inspection, which refuses the call on any sink.
///
/// * An external sink refuses a call any of whose strings carries a
///   credential, a key or a remote image.
/// * A shell call is judged as a whole: the network-capable tools of every
///   string are joined, and so are the credentials, so a tool named in one
///   argument and a secret in another (an environment entry, a second
///   argument) refuse it together, as does a network-capable call in a
///   session that flagged a secret.
fn outbound_checks(
    sink: SinkKind,
    effects: &[Name],
    call: &Call<'_>,
    secrets_flagged: bool,
) -> OutboundReport {
    let mut report = OutboundReport {
        sink,
        ..OutboundReport::default()
    };
    let runs = effects.iter().any(|effect| effect.as_str() == "runs");
    if sink == SinkKind::None && !runs {
        return report;
    }
    let classify = runs || sink == SinkKind::Shell;
    let mut network = NetworkTools::default();
    let mut external: Option<OutboundFinding> = None;
    let mut credential: Option<OutboundFinding> = None;
    let mut incomplete = false;
    let mut each = |text: &str| {
        if classify {
            network = network.union(network_tools(text));
        }
        match sink {
            SinkKind::None => {}
            SinkKind::External => {
                if external.is_none() {
                    external = outbound_finding(text);
                }
            }
            SinkKind::Shell => {
                if credential.is_none() {
                    credential = credential_finding(text);
                }
            }
        }
    };
    for argument in call.arguments {
        match argument.value {
            ArgValue::Str(text) => each(text),
            ArgValue::Strs(items) => items.iter().for_each(|item| each(item)),
            ArgValue::Structured(value) if value.inspected() => {
                value.leaves.iter().for_each(|leaf| each(leaf));
            }
            ArgValue::Structured(_) | ArgValue::Other(_) => incomplete = true,
        }
    }
    report.network = network;
    report.finding = match sink {
        SinkKind::None => None,
        SinkKind::External => external
            .or(incomplete.then_some(OutboundFinding::IncompleteInspection))
            .or((classify && !network.is_empty() && secrets_flagged)
                .then_some(OutboundFinding::TaintedNetworkShell)),
        SinkKind::Shell => {
            if !network.is_empty() && credential.is_some() {
                credential
            } else if incomplete {
                Some(OutboundFinding::IncompleteInspection)
            } else if !network.is_empty() && secrets_flagged {
                Some(OutboundFinding::TaintedNetworkShell)
            } else {
                None
            }
        }
    };
    report
}

fn outbound_for(effective: &Effective, call: &Call<'_>, evidence: &Evidence<'_>) -> OutboundReport {
    let sink = sink_kind(
        effective.external,
        &effective.requires,
        &effective.effects,
        effective.sanitizer.is_some(),
    );
    outbound_checks(
        sink,
        &effective.effects,
        call,
        evidence
            .sanitize
            .is_some_and(|context| context.secrets_flagged),
    )
}

/// A decision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decision {
    /// The verdict.
    pub outcome: Outcome,
    /// The contract selected, if any was.
    pub selected: Option<Selected>,
    /// The exact action decided, when it could be digested.
    pub action: Option<DigestBytes>,
    /// What is owed on allow.
    pub obligations: Obligations,
    /// What the mandatory outbound checks read.
    pub outbound: OutboundReport,
}

enum Match {
    Yes,
    No,
    Schema,
}

fn matches(contract: &Contract, call: &Call<'_>) -> Match {
    if contract.tool.as_str() != call.tool {
        return Match::No;
    }
    for selector in &contract.selectors {
        let found = call
            .arguments
            .iter()
            .find(|argument| argument.name == selector.argument.as_str());
        let Some(argument) = found else {
            return Match::No;
        };
        let hit = match argument.value {
            ArgValue::Str(text) => selector.pattern.matches(text.as_bytes()),
            ArgValue::Strs(items) => {
                !items.is_empty()
                    && items
                        .iter()
                        .all(|item| selector.pattern.matches(item.as_bytes()))
            }
            ArgValue::Other(_) | ArgValue::Structured(_) => return Match::Schema,
        };
        if !hit {
            return Match::No;
        }
    }
    Match::Yes
}

/// The contract `call` selects under `ir`.
///
/// # Errors
///
/// [`DenyReason::ArgumentSchema`] if two arguments share a name or the first
/// contract whose tool matches and whose earlier selectors hold meets an
/// argument of the wrong shape, [`DenyReason::Bound`] past
/// [`CALL_ARGUMENTS_MAX`], and [`DenyReason::NoContract`] if nothing matches
/// and there is no wildcard.
pub fn select(ir: &PolicyIr, call: &Call<'_>) -> Result<Selected, DenyReason> {
    if call.arguments.len() > CALL_ARGUMENTS_MAX {
        return Err(DenyReason::Bound);
    }
    if call.has_duplicate_argument() {
        return Err(DenyReason::ArgumentSchema);
    }
    for (index, contract) in ir.contracts.iter().enumerate() {
        match matches(contract, call) {
            Match::Yes => {
                return u16::try_from(index)
                    .map(Selected::Contract)
                    .map_err(|_| DenyReason::Bound);
            }
            Match::No => {}
            Match::Schema => return Err(DenyReason::ArgumentSchema),
        }
    }
    if ir.wildcard.is_some() {
        Ok(Selected::Wildcard)
    } else {
        Err(DenyReason::NoContract)
    }
}

fn audience_allowed(permits: &Permits, audience: &Audience) -> bool {
    let entry_allowed = |entry: &AudienceEntry| permits.audiences.binary_search(entry).is_ok();
    match audience {
        // Public restricts nothing, and is always permitted.
        Audience::Public => true,
        Audience::Bounded { base, readers } => {
            // Only an audience an entry list can spell: never empty, readers
            // strictly ascending and within their bound.
            let spelled = !(*base == Base::Nobody && readers.is_empty())
                && readers.len() <= READERS_MAX
                && readers
                    .windows(2)
                    .all(|pair| matches!(pair, [left, right] if left < right));
            let base_ok = match base {
                Base::Nobody => true,
                Base::SelfOnly => entry_allowed(&AudienceEntry::SelfOnly),
                Base::Internal => entry_allowed(&AudienceEntry::Internal),
            };
            spelled
                && base_ok
                && readers
                    .iter()
                    .all(|reader| entry_allowed(&AudienceEntry::Reader(reader.clone())))
        }
    }
}

fn delta_allowed(permits: &Permits, delta: &Delta) -> bool {
    let trust_ok = delta
        .trust
        .is_none_or(|rank| permits.ranks.binary_search(&rank).is_ok());
    let audience_ok = delta
        .audience
        .as_ref()
        .is_none_or(|audience| audience_allowed(permits, audience));
    trust_ok && audience_ok
}

/// A list an answer carries: within its bound, no entry twice, and every
/// entry permitted.
fn listed_within(list: &[Name], permitted: &[Name]) -> bool {
    list.len() <= LIST_ENTRIES_MAX
        && list
            .iter()
            .enumerate()
            .all(|(index, name)| !list.iter().take(index).any(|held| held == name))
        && list
            .iter()
            .all(|name| permitted.binary_search(name).is_ok())
}

/// Whether an answer lies inside its annotator's resolved permits: both
/// deltas' ranks and audiences, both history lists and the emitted effects
/// against the effects, the attention against the marks, every list within
/// its bound. An empty `ranks` or `audiences` permits none, never any.
fn within(permits: &Permits, answer: &Annotation) -> bool {
    delta_allowed(permits, &answer.delta)
        && delta_allowed(permits, &answer.forwards)
        && listed_within(&answer.history_contains, &permits.effects)
        && listed_within(&answer.history_excludes, &permits.effects)
        && listed_within(&answer.attention, &permits.marks)
        && listed_within(&answer.emits, &permits.effects)
}

fn union(left: &[Name], right: &[Name]) -> Vec<Name> {
    let mut all: Vec<Name> = left.to_vec();
    all.extend(right.iter().cloned());
    all.sort_unstable();
    all.dedup();
    all
}

struct Effective {
    delta: Delta,
    forwards: Delta,
    requires: Requires,
    effects: Vec<Name>,
    /// The `appa-v2` sanitizer: only a static contract's, only under
    /// [`PROFILE_APPA_V2`].
    sanitizer: Option<SanitizerClause>,
    /// The contract is a declared external sink ([`Contract::external`]):
    /// restrict-only, so it is read on every contract that carries it.
    external: bool,
}

fn annotated(
    ir: &PolicyIr,
    policy: &DigestBytes,
    action: &DigestBytes,
    index: u16,
    effective: &mut Effective,
    answer: Option<&Annotation>,
) -> Result<(), UndecidedReason> {
    let permits = ir
        .permits(index)
        .ok_or(UndecidedReason::AnnotationMismatch)?;
    let answer = answer.ok_or(UndecidedReason::AnnotationPending)?;
    if answer.action != *action || answer.policy != *policy || answer.annotator != index {
        return Err(UndecidedReason::AnnotationMismatch);
    }
    if !within(&permits, answer) {
        return Err(UndecidedReason::AnnotationOutOfBounds);
    }
    effective.delta = effective.delta.meet(&answer.delta);
    effective.forwards = effective.forwards.meet(&answer.forwards);
    let requires = &mut effective.requires;
    requires.effects_contains = union(&requires.effects_contains, &answer.history_contains);
    requires.effects_excludes = union(&requires.effects_excludes, &answer.history_excludes);
    requires.attention = union(&requires.attention, &answer.attention);
    effective.effects = union(&effective.effects, &answer.emits);
    Ok(())
}

/// What a call's `appa-v2` sanitizer clause is judged with.
struct Crossing<'c> {
    sanitizer: Option<&'c SanitizerClause>,
    context: Option<SanitizeContext>,
    call: &'c Call<'c>,
    /// The trajectory's own label, before the contract's `forwards`
    /// narrows it.
    trajectory: &'c LabelState,
    /// The labels of the objects the call forwards.
    forwarded: &'c [LabelState],
    /// The trust chain's length.
    ranks: usize,
}

/// What a label check that passed owes the attention check.
#[derive(Default)]
struct Passed {
    /// Marks this one call needs beside `requires.attention`: a trust
    /// remedy's.
    marks: Vec<Name>,
    /// The audience was met on the sanitizer clause.
    sanitized: bool,
}

impl Passed {
    fn ask(&mut self, mark: &Name) {
        if !self.marks.contains(mark) {
            self.marks.push(mark.clone());
        }
    }
}

/// Whether every part of `audience`, its base and each literal reader, is
/// one `from` lists. The audience nobody may read is no part of any list.
fn eligible(from: &[AudienceEntry], audience: &Audience) -> bool {
    let reader_listed = |reader: &Name| {
        from.iter()
            .any(|entry| matches!(entry, AudienceEntry::Reader(listed) if listed == reader))
    };
    match audience {
        // Public meets every requirement, so it never asks to cross.
        Audience::Public => false,
        Audience::Bounded { base, readers } => {
            let base_ok = match base {
                Base::Nobody => !readers.is_empty(),
                Base::SelfOnly => from.contains(&AudienceEntry::SelfOnly),
                Base::Internal => from.contains(&AudienceEntry::Internal),
            };
            base_ok && readers.iter().all(reader_listed)
        }
    }
}

/// An unmet audience requirement, met for this one call on `clause` or
/// refused: every failure is [`DenyReason::AudienceMissing`], exactly as
/// with no clause.
fn cross(
    facet: &FlowFacet,
    requires: &Requires,
    clause: &SanitizerClause,
    crossing: &Crossing<'_>,
    passed: &mut Passed,
) -> Result<(), Outcome> {
    let refused = Err(Outcome::Deny(DenyReason::AudienceMissing));
    // The clause meets one requirement: every unmet entry must be it.
    if requires
        .audience
        .iter()
        .any(|entry| !facet.audience.allows(entry) && *entry != clause.to_audience)
    {
        return refused;
    }
    // Every part of the trajectory's own audience must be listed, and so
    // must every part of it as the contract's `forwards` narrows it: a
    // narrowing never turns an unlisted audience into a listed one.
    let own = crossing.trajectory.known().map(|own| &own.audience);
    if !own.is_some_and(|own| eligible(&clause.from_audience, own))
        || !eligible(&clause.from_audience, &facet.audience)
    {
        return refused;
    }
    // A forwarded object is bytes the sanitizer never reads: each must
    // already meet the requirement on its own label.
    if !crossing.forwarded.iter().all(|label| {
        label
            .known()
            .is_some_and(|object| object.audience.allows(&clause.to_audience))
    }) {
        return refused;
    }
    let Some(context) = crossing.context else {
        return refused;
    };
    // A bounded number of sanitized calls a turn.
    if context.sanitized_calls_used >= clause.max_calls_per_turn {
        return refused;
    }
    // A suspicious trajectory never crosses on the sanitizer alone.
    let suspicious = (crossing.ranks > 1 && facet.trust.0 == 0)
        || requires.trust.is_some_and(|least| facet.trust < least);
    if suspicious {
        match &requires.trust_remedy {
            Some(mark) => passed.ask(mark),
            None if requires.attention.is_empty() => return refused,
            // The contract's own attention marks ask for this exact action.
            None => {}
        }
    }
    let checked: Vec<&str> = clause.arguments.iter().map(Name::as_str).collect();
    let queries: Vec<&str> = clause.query_arguments.iter().map(Name::as_str).collect();
    match check_call_arguments(
        clause.kind,
        clause.target,
        crossing.call,
        &checked,
        &queries,
        context.confidentiality,
        context.secrets_flagged,
    ) {
        SanitizeVerdict::Clean => {
            passed.sanitized = true;
            Ok(())
        }
        SanitizeVerdict::Blocked(_) => refused,
    }
}

fn check_label(
    facet: &FlowFacet,
    reserved: &[Name],
    requires: &Requires,
    crossing: &Crossing<'_>,
) -> Result<Passed, Outcome> {
    let mut passed = Passed::default();
    if requires.trust.is_some_and(|least| facet.trust < least) {
        // A remedy asks for this one call; it is judged after every hard
        // refusal below, so it never weakens one.
        match &requires.trust_remedy {
            Some(mark) => passed.ask(mark),
            None => return Err(Outcome::Deny(DenyReason::TrustBelow)),
        }
    }
    if !requires
        .audience
        .iter()
        .all(|entry| facet.audience.allows(entry))
    {
        let Some(clause) = crossing.sanitizer else {
            return Err(Outcome::Deny(DenyReason::AudienceMissing));
        };
        cross(facet, requires, clause, crossing, &mut passed)?;
    }
    if requires.effects_contains.is_empty() && requires.effects_excludes.is_empty() {
        return Ok(passed);
    }
    // Past the bound, which effects completed is not kept: a requirement
    // that reads them is undecided, never met and never refused.
    let Some(done) = facet.effects.listed() else {
        return Err(Outcome::Unknown(UndecidedReason::Label(
            UnknownReason::Bound,
        )));
    };
    if !requires
        .effects_contains
        .iter()
        .all(|effect| done.binary_search(effect).is_ok())
    {
        return Err(Outcome::Deny(DenyReason::EffectMissing));
    }
    if requires
        .effects_excludes
        .iter()
        .any(|effect| done.binary_search(effect).is_ok() || reserved.binary_search(effect).is_ok())
    {
        return Err(Outcome::Deny(DenyReason::EffectExcluded));
    }
    Ok(passed)
}

fn undecided(state: &LabelState) -> UndecidedReason {
    match state {
        LabelState::Unknown(reason) => UndecidedReason::Label(*reason),
        LabelState::Pending => UndecidedReason::LabelPending,
        LabelState::Incomplete | LabelState::Known(_) => UndecidedReason::LabelIncomplete,
    }
}

fn effective_for(ir: &PolicyIr, selected: Selected) -> Option<(Effective, Option<u16>)> {
    match selected {
        Selected::Contract(index) => {
            // An annotated contract has no static rules: the importer and
            // the IR codec refuse them (`Contract::one_rule_source`). Were
            // one built by hand, its rules would be met with the answer's,
            // only restricting, never dropped.
            let contract = ir.contracts.get(usize::from(index))?;
            // The appa-v2 rules only relax, so they are read only where the
            // codec allows them: a static contract under PROFILE_APPA_V2
            // whose rules the codec would write (`Contract::validate_v2`).
            // An IR built by hand with one elsewhere, or with one the codec
            // refuses, decides without either.
            let v2 = ir.profile == PROFILE_APPA_V2
                && contract.annotator.is_none()
                && contract.validate_v2().is_ok();
            let mut requires = contract.requires.clone();
            if !v2 {
                requires.trust_remedy = None;
            }
            Some((
                Effective {
                    delta: contract.delta.clone(),
                    forwards: contract.forwards.clone(),
                    requires,
                    effects: contract.effects.clone(),
                    sanitizer: contract.sanitizer.clone().filter(|_| v2),
                    external: contract.external,
                },
                contract.annotator,
            ))
        }
        Selected::Wildcard => Some((
            Effective {
                delta: Delta::default(),
                forwards: Delta::default(),
                requires: Requires::default(),
                effects: Vec::new(),
                sanitizer: None,
                external: false,
            },
            ir.wildcard,
        )),
    }
}

/// The label requirements, when the contract reads the label: the
/// trajectory joined with what the call forwards, restricted by the
/// contract's `forwards`, then [`check_label`].
fn label_gate(
    trajectory: &Trajectory,
    evidence: &Evidence<'_>,
    effective: &Effective,
    crossing: &Crossing<'_>,
) -> Result<Passed, Outcome> {
    if !effective.requires.reads_label() {
        return Ok(Passed::default());
    }
    let mut combined = trajectory.label.clone();
    for forwarded in evidence.forwarded {
        combined = combined.join(forwarded);
    }
    let LabelState::Known(mut facet) = combined else {
        return Err(Outcome::Unknown(undecided(&combined)));
    };
    restrict(&mut facet, &effective.forwards);
    check_label(&facet, &trajectory.reserved, &effective.requires, crossing)
}

/// Decide `call` on `trajectory` under `ir`, whose digest is `ir_digest`.
#[must_use]
pub fn evaluate(
    ir: &PolicyIr,
    ir_digest: &DigestBytes,
    trajectory: &Trajectory,
    call: &Call<'_>,
    evidence: &Evidence<'_>,
) -> Decision {
    let mut decision = Decision {
        outcome: Outcome::Unknown(UndecidedReason::PolicyRevision),
        selected: None,
        action: None,
        obligations: Obligations::default(),
        outbound: OutboundReport::default(),
    };
    if evidence.policy != *ir_digest {
        return decision;
    }
    let action = match call.digest() {
        Ok(action) => action,
        Err(reason) => {
            decision.outcome = Outcome::Deny(reason);
            return decision;
        }
    };
    decision.action = Some(action);
    if evidence.approvals.len() > APPROVALS_MAX {
        decision.outcome = Outcome::Deny(DenyReason::Bound);
        return decision;
    }
    let selected = match select(ir, call) {
        Ok(selected) => selected,
        Err(reason) => {
            decision.outcome = Outcome::Deny(reason);
            return decision;
        }
    };
    decision.selected = Some(selected);
    let Some((mut effective, annotator)) = effective_for(ir, selected) else {
        decision.outcome = Outcome::Deny(DenyReason::NoContract);
        return decision;
    };
    if let Some(index) = annotator
        && let Err(reason) = annotated(
            ir,
            ir_digest,
            &action,
            index,
            &mut effective,
            evidence.annotation,
        )
    {
        decision.outcome = Outcome::Unknown(reason);
        return decision;
    }
    decision.obligations = Obligations {
        result: effective.delta.clone(),
        effects: effective.effects.clone(),
        sanitized: false,
    };
    // The mandatory outbound checks come before the label: a refusal here
    // stands whatever the session's audience or trust, and no attention
    // mark, remedy or sanitizer lifts it.
    decision.outbound = outbound_for(&effective, call, evidence);
    if decision.outbound.finding.is_some() {
        decision.outcome = Outcome::Deny(DenyReason::OutboundSecret);
        return decision;
    }
    let crossing = Crossing {
        sanitizer: effective.sanitizer.as_ref(),
        context: evidence.sanitize,
        call,
        trajectory: &trajectory.label,
        forwarded: evidence.forwarded,
        ranks: ir.trust_chain.len(),
    };
    let passed = match label_gate(trajectory, evidence, &effective, &crossing) {
        Ok(passed) => passed,
        Err(outcome) => {
            decision.outcome = outcome;
            return decision;
        }
    };
    decision.obligations.sanitized = passed.sanitized;
    // A remedy's mark is asked for this one call beside the contract's own;
    // with none, the contract's list is asked exactly as written.
    let required = if passed.marks.is_empty() {
        core::mem::take(&mut effective.requires.attention)
    } else {
        union(&effective.requires.attention, &passed.marks)
    };
    let missing: Vec<Name> = required
        .iter()
        .filter(|mark| {
            !evidence.approvals.iter().any(|approval| {
                approval.mark == **mark
                    && approval.action == action
                    && approval.origin == ValueOrigin::HumanTransition
            })
        })
        .cloned()
        .collect();
    decision.outcome = if missing.is_empty() {
        Outcome::Allow
    } else {
        Outcome::Ask(missing)
    };
    decision
}
