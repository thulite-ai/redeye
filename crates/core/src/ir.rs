//! The policy IR: what an import produces and the evaluator reads, and its
//! canonical bytes, the `FlowPolicyIR` encoding.
//!
//! Rule order is kept exactly (the first explicit contract that matches is
//! the one selected); the wildcard is held apart, because an explicit
//! contract precedes it wherever it was written.
//!
//! # Two profiles, one spelling each
//!
//! [`PROFILE_APPA_STATIC_V1`] is written with [`IR_VERSION`] first, exactly
//! the bytes it always had, and no version 1 IR may carry a `trust_remedy`
//! or a `sanitizer`: [`PolicyIr::encode`] refuses one rather than drop it.
//! [`PROFILE_APPA_V2`] is written
//! with [`IR_VERSION_V2`] first and the same fields, and each contract then
//! carries two more: its [`Requires::trust_remedy`] and its
//! [`SanitizerClause`], each a flag byte and the value. A sanitizer clause
//! with `query_arguments` is written with flag byte 2 and that list after
//! every other field; one without is written with flag byte 1, exactly the
//! bytes (and digest) it always had. A contract declared an external sink
//! ([`Contract::external`]) sets [`SINK_EXTERNAL_FLAG`] in that same byte;
//! one that is not writes the byte as it always did, so its bytes and
//! digest are unchanged. A version byte read
//! with the other profile is refused, and a version 2 object is read only if
//! it writes back to the same bytes, so each v2 policy has one spelling and
//! one digest.

use alloc::string::String;
use alloc::vec::Vec;

use crate::bounds::appa_v2::{SANITIZER_CALLS_PER_TURN_MAX, SANITIZER_FROM_AUDIENCE_MAX};
use crate::bounds::sanitize::CHECKED_ARGUMENTS_MAX;
use crate::bounds::{
    ANNOTATORS_MAX, CONTRACTS_MAX, EFFECTS_MAX, HINT_CHARS_MAX, LIST_ENTRIES_MAX, NAME_BYTES_MAX,
    PATTERN_BYTES_MAX, POLICY_IR_BYTES_MAX, POLICY_STRING_BYTES_MAX, SELECTORS_MAX,
    TOOL_ID_BYTES_MAX, TRUST_RANKS_MAX,
};
use crate::hash::DigestBytes;

use crate::appa::RESERVED_MARK;
use crate::flow::{Audience, AudienceEntry, Rank};
use crate::name::{Name, decode_names, encode_names};
use crate::sanitize::{OutboundTarget, SanitizerKind};
use crate::wire::{DigestTag, In, Out, WireError, tagged};

/// The supported profile: `OpenAPPA` policy version 2's static contracts,
/// with annotated contracts bound to Redeye's own `AnnotateV1` adapter.
pub const PROFILE_APPA_STATIC_V1: u16 = 1;
/// The one `OpenAPPA` policy version the profile reads.
pub const APPA_POLICY_VERSION: i64 = 2;
/// This compiler's version: a change to how a construct maps is a new one.
pub const COMPILER_VERSION: u16 = 1;
/// The `FlowPolicyIR` encoding's version.
pub const IR_VERSION: u8 = 1;
/// The `appa-v2` profile: `appa-static-v1`'s contracts, and on a static
/// contract a `requires.trust_remedy` and a built-in `sanitizer` clause.
pub const PROFILE_APPA_V2: u16 = 2;
/// The `FlowPolicyIR` encoding's version for [`PROFILE_APPA_V2`], and only
/// for it: [`IR_VERSION`] stays [`PROFILE_APPA_STATIC_V1`]'s one spelling.
pub const IR_VERSION_V2: u8 = 2;
/// The bit of a version 2 contract's sanitizer flag byte that declares the
/// contract an external sink ([`Contract::external`]). The low bits keep
/// the sanitizer's own flag (0, 1 or 2).
pub const SINK_EXTERNAL_FLAG: u8 = 0x04;

/// One token of a selector pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PatternToken {
    /// One literal byte.
    Byte(u8),
    /// `*`: any run of bytes, the empty run among them.
    Star,
}

/// A selector pattern: `*` matches any run; `\*`, `\)`, `\,` and `\\` are
/// the literal characters.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Pattern(pub Vec<PatternToken>);

impl Pattern {
    /// Parse a pattern as written.
    ///
    /// # Errors
    ///
    /// [`WireError::Bound`] past [`PATTERN_BYTES_MAX`]; [`WireError::Name`]
    /// for any other escape, a trailing backslash, or an unescaped `)` or
    /// `,`.
    pub fn parse(text: &str) -> Result<Pattern, WireError> {
        if text.len() > PATTERN_BYTES_MAX {
            return Err(WireError::Bound);
        }
        let mut tokens = Vec::new();
        let mut bytes = text.bytes();
        while let Some(byte) = bytes.next() {
            match byte {
                b'\\' => match bytes.next() {
                    Some(escaped @ (b'*' | b')' | b',' | b'\\')) => {
                        tokens.push(PatternToken::Byte(escaped));
                    }
                    _ => return Err(WireError::Name),
                },
                b'*' => tokens.push(PatternToken::Star),
                b')' | b',' => return Err(WireError::Name),
                other => tokens.push(PatternToken::Byte(other)),
            }
        }
        Ok(Pattern(tokens))
    }

    /// The pattern's canonical bytes: every literal byte exactly as it was
    /// parsed, `*`, `)`, `,` and `\\` escaped. A multi-byte UTF-8 character
    /// stays the same bytes (widening each byte to a `char` would re-encode
    /// `é` as `Ã©`, and a stored rule would stop matching).
    #[must_use]
    pub fn source_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.0.len());
        for token in &self.0 {
            match token {
                PatternToken::Star => out.push(b'*'),
                PatternToken::Byte(byte @ (b'*' | b')' | b',' | b'\\')) => {
                    out.push(b'\\');
                    out.push(*byte);
                }
                PatternToken::Byte(byte) => out.push(*byte),
            }
        }
        out
    }

    /// The pattern as written, canonically escaped.
    ///
    /// # Errors
    ///
    /// [`WireError::Name`] if the bytes are not UTF-8, which no parsed
    /// pattern can be: only one assembled byte by byte.
    pub fn source_text(&self) -> Result<String, WireError> {
        String::from_utf8(self.source_bytes()).map_err(|_| WireError::Name)
    }

    /// The pattern as written, canonically escaped, for display; a byte no
    /// UTF-8 text can spell shows as U+FFFD (see [`Pattern::source_text`]).
    #[must_use]
    pub fn source(&self) -> String {
        String::from_utf8_lossy(&self.source_bytes()).into_owned()
    }

    /// Whether `value` matches, in time bounded by the two lengths' product.
    #[must_use]
    pub fn matches(&self, value: &[u8]) -> bool {
        let tokens = &self.0;
        let (mut t, mut v) = (0usize, 0usize);
        let mut star: Option<(usize, usize)> = None;
        while v < value.len() {
            match (tokens.get(t), value.get(v)) {
                (Some(PatternToken::Byte(want)), Some(got)) if want == got => {
                    t = t.saturating_add(1);
                    v = v.saturating_add(1);
                }
                (Some(PatternToken::Star), _) => {
                    star = Some((t, v));
                    t = t.saturating_add(1);
                }
                _ => match star {
                    Some((star_t, star_v)) => {
                        let resume = star_v.saturating_add(1);
                        star = Some((star_t, resume));
                        t = star_t.saturating_add(1);
                        v = resume;
                    }
                    None => return false,
                },
            }
        }
        tokens
            .get(t..)
            .is_some_and(|rest| rest.iter().all(|token| *token == PatternToken::Star))
    }
}

/// One argument selector: the argument's name and its pattern.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Selector {
    /// The top-level argument.
    pub argument: Name,
    /// Its pattern.
    pub pattern: Pattern,
}

/// What a contract does to a label: its audience and trust, each optional.
/// It can only restrict.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Delta {
    /// The audience, if restricted.
    pub audience: Option<Audience>,
    /// The trust rank, if restricted.
    pub trust: Option<Rank>,
}

impl Delta {
    /// Whether this delta restricts nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.audience.is_none() && self.trust.is_none()
    }

    /// Both deltas at once: each component's meet.
    #[must_use]
    pub fn meet(&self, other: &Delta) -> Delta {
        Delta {
            audience: match (&self.audience, &other.audience) {
                (Some(left), Some(right)) => Some(left.meet(right)),
                (Some(one), None) | (None, Some(one)) => Some(one.clone()),
                (None, None) => None,
            },
            trust: match (self.trust, other.trust) {
                (Some(left), Some(right)) => Some(left.min(right)),
                (one, None) | (None, one) => one,
            },
        }
    }

    fn encode(&self, out: &mut Out) {
        match &self.audience {
            Some(audience) => {
                out.u8(1);
                audience.encode(out);
            }
            None => {
                out.u8(0);
            }
        }
        match self.trust {
            Some(rank) => out.u8(1).u8(rank.0),
            None => out.u8(0),
        };
    }

    fn decode(input: &mut In<'_>) -> Result<Delta, WireError> {
        let audience = if input.bool()? {
            Some(Audience::decode(input)?)
        } else {
            None
        };
        let trust = if input.bool()? {
            Some(Rank(input.u8()?))
        } else {
            None
        };
        Ok(Delta { audience, trust })
    }
}

/// What a call requires of its trajectory (with what it forwards).
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Requires {
    /// Readers the label's audience must allow.
    pub audience: Vec<AudienceEntry>,
    /// The least trust rank allowed.
    pub trust: Option<Rank>,
    /// [`PROFILE_APPA_V2`] only: an attention mark that remedies a trust
    /// below [`Requires::trust`] for this one exact action. The call then
    /// asks for that mark's approval where it would have been refused
    /// ([`crate::eval::DenyReason::TrustBelow`]), and the trajectory's trust
    /// stays what it was, so the next call asks again. It remedies nothing
    /// else: an audience, an effect or a schema refusal stays a refusal.
    /// `None` in every `appa-static-v1` contract; never on an annotated
    /// contract, never without a `trust`, never the reserved `blocked`.
    pub trust_remedy: Option<Name>,
    /// Effects that must already have completed.
    pub effects_contains: Vec<Name>,
    /// Effects that must not have completed nor be reserved.
    pub effects_excludes: Vec<Name>,
    /// Attention marks: each needs an approval of this exact action.
    pub attention: Vec<Name>,
}

impl Requires {
    /// Whether this requires nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.audience.is_empty()
            && self.trust.is_none()
            && self.trust_remedy.is_none()
            && self.effects_contains.is_empty()
            && self.effects_excludes.is_empty()
            && self.attention.is_empty()
    }

    /// Whether anything here reads the trajectory's label.
    #[must_use]
    pub fn reads_label(&self) -> bool {
        !self.audience.is_empty()
            || self.trust.is_some()
            || !self.effects_contains.is_empty()
            || !self.effects_excludes.is_empty()
    }
}

/// One annotator: a native `AnnotateV1` binding and the limits on what its
/// answers may propose.
///
/// Each permit is `None` where the policy omitted it and `Some` where it
/// listed one, the empty list among them: "an empty list and an omitted
/// field have different meanings". [`PolicyIr::permits`]
/// resolves both under the frozen policy.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Annotator {
    /// Its name, unique in the policy.
    pub name: Name,
    /// The trust ranks an answer may name (`delta`, `forwards`); omitted,
    /// every rank in the chain.
    pub ranks: Option<Vec<Rank>>,
    /// The audience entries an answer may name besides `public`, which is
    /// always allowed; omitted, `self`, `internal` and every reader the
    /// policy declares.
    pub audiences: Option<Vec<AudienceEntry>>,
    /// The attention marks an answer may require; omitted, every mark the
    /// policy declares.
    pub marks: Option<Vec<Name>>,
    /// The effects an answer may emit or name in its history requirements;
    /// omitted, every effect the policy declares.
    pub effects: Option<Vec<Name>>,
    /// The policy's own question text, never a tool's.
    pub hint: String,
}

/// What one annotator's answers may name, resolved under the frozen policy:
/// what an answer is judged against, and what an adapter may offer a model.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Permits {
    /// Trust ranks, each inside the chain, sorted.
    pub ranks: Vec<Rank>,
    /// Audience entries besides `public`, sorted.
    pub audiences: Vec<AudienceEntry>,
    /// Attention marks, sorted.
    pub marks: Vec<Name>,
    /// Effects, sorted.
    pub effects: Vec<Name>,
}

/// [`PROFILE_APPA_V2`] only: a built-in sanitizer that may carry one call
/// across an audience requirement its trajectory does not meet, from one of
/// `from_audience` to `to_audience`, when the sanitizer finds every checked
/// argument clean. The trajectory's own audience never widens: the clause
/// judges one call, and the next is judged again.
///
/// The codec refuses a clause whose lists are empty, unsorted, repeated or
/// past their bounds, whose `from_audience` names `public`, whose
/// `to_audience` is not `public`, whose `max_calls_per_turn` is 0 or past
/// [`SANITIZER_CALLS_PER_TURN_MAX`], or that stands on a contract whose
/// `requires.audience` does not name its `to_audience`
/// ([`SanitizerClause::validate`]).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SanitizerClause {
    /// The built-in sanitizer: the closed set, never a command or a URL.
    pub kind: SanitizerKind,
    /// What the checked strings are: a search query or a fetch URL.
    pub target: OutboundTarget,
    /// The argument names the sanitizer checks as `target`, strictly
    /// ascending, 1 to [`CHECKED_ARGUMENTS_MAX`]. A call argument named
    /// neither here nor in `query_arguments` refuses.
    pub arguments: Vec<Name>,
    /// More argument names, each checked under the `search_query` rules
    /// whatever `target` is (a web fetch's `prompt` beside its `url`),
    /// strictly ascending, 0 to [`CHECKED_ARGUMENTS_MAX`], none also in
    /// `arguments`.
    pub query_arguments: Vec<Name>,
    /// The trajectory audience entries eligible to cross, strictly
    /// ascending, 1 to [`SANITIZER_FROM_AUDIENCE_MAX`], never `public`.
    /// Every part of the trajectory's own audience (its base and each
    /// literal reader) must be listed, and so must every part of it as the
    /// contract's `forwards` narrows it.
    pub from_audience: Vec<AudienceEntry>,
    /// The requirement a clean verdict meets for this one call: `public`.
    pub to_audience: AudienceEntry,
    /// How many sanitized calls this clause allows in one turn, 1 to
    /// [`SANITIZER_CALLS_PER_TURN_MAX`]: the owner counts
    /// each and hands the count back as
    /// [`crate::eval::SanitizeContext::sanitized_calls_used`].
    pub max_calls_per_turn: u16,
}

impl SanitizerClause {
    /// Whether the clause is one the codec writes.
    ///
    /// # Errors
    ///
    /// [`WireError::Bound`] for a list past its bound or a
    /// `max_calls_per_turn` of 0 or past [`SANITIZER_CALLS_PER_TURN_MAX`];
    /// [`WireError::Reserved`] for an empty, unsorted or repeated list, a
    /// `public` in `from_audience`, or a `to_audience` that is not `public`.
    pub fn validate(&self) -> Result<(), WireError> {
        if self.arguments.len() > CHECKED_ARGUMENTS_MAX
            || self.query_arguments.len() > CHECKED_ARGUMENTS_MAX
            || self.from_audience.len() > SANITIZER_FROM_AUDIENCE_MAX
            || self.max_calls_per_turn == 0
            || self.max_calls_per_turn > SANITIZER_CALLS_PER_TURN_MAX
        {
            return Err(WireError::Bound);
        }
        let ascending = |pair: &[Name]| matches!(pair, [left, right] if left < right);
        let entries_ascending =
            |pair: &[AudienceEntry]| matches!(pair, [left, right] if left < right);
        if self.arguments.is_empty()
            || !self.arguments.windows(2).all(ascending)
            || !self.query_arguments.windows(2).all(ascending)
            || self
                .query_arguments
                .iter()
                .any(|name| self.arguments.contains(name))
            || self.from_audience.is_empty()
            || !self.from_audience.windows(2).all(entries_ascending)
            || self.from_audience.contains(&AudienceEntry::Public)
            || self.to_audience != AudienceEntry::Public
        {
            return Err(WireError::Reserved);
        }
        Ok(())
    }
}

/// One explicit tool contract.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Contract {
    /// The canonical tool identity, `<family>/<namespace>/<tool>`.
    pub tool: Name,
    /// Argument selectors, each argument once.
    pub selectors: Vec<Selector>,
    /// What the result does to the trajectory.
    pub delta: Delta,
    /// The label of what the call forwards, checked with the trajectory's.
    pub forwards: Delta,
    /// What the call requires.
    pub requires: Requires,
    /// Effects recorded once the call succeeds.
    pub effects: Vec<Name>,
    /// The annotator, for an annotated contract.
    pub annotator: Option<u16>,
    /// [`PROFILE_APPA_V2`] only: the contract's built-in sanitizer. `None`
    /// in every `appa-static-v1` contract and on every annotated one: a
    /// model's answer never has or grants a sanitizer.
    pub sanitizer: Option<SanitizerClause>,
    /// [`PROFILE_APPA_V2`] only: the contract is declared an external sink
    /// (`sink = "external"`): its arguments reach a host outside the
    /// session, so the mandatory outbound checks read every string it
    /// carries whatever else it requires ([`crate::outbound`]). It only
    /// adds checks, never relaxes one, so it may stand beside any rule.
    pub external: bool,
}

impl Contract {
    /// Whether this contract takes its rules from one source: an annotated
    /// contract carries no static `delta`, `forwards`, `requires` or
    /// `effects`, which `OpenAPPA` documents as mutually exclusive with an
    /// annotator ("Only one source of contract rules is allowed"). Its
    /// answers are its only rules. Nor does it carry a
    /// `sanitizer` or a `trust_remedy` ([`PROFILE_APPA_V2`]): an annotator
    /// can never have or grant one.
    #[must_use]
    pub fn one_rule_source(&self) -> bool {
        self.annotator.is_none()
            || (self.delta.is_empty()
                && self.forwards.is_empty()
                && self.requires.is_empty()
                && self.effects.is_empty()
                && self.sanitizer.is_none())
    }

    /// Whether this contract carries anything only [`PROFILE_APPA_V2`] has.
    #[must_use]
    pub fn has_v2_rules(&self) -> bool {
        self.requires.trust_remedy.is_some() || self.sanitizer.is_some() || self.external
    }

    /// The `appa-v2` rules on one contract: a `trust_remedy` stands beside
    /// a `trust` and is never `blocked`, and a `sanitizer` is well formed
    /// and meets a requirement the contract names. The one-rule-source rule
    /// is judged beside it.
    ///
    /// # Errors
    ///
    /// [`WireError::Reserved`], or what [`SanitizerClause::validate`]
    /// refuses.
    pub fn validate_v2(&self) -> Result<(), WireError> {
        if let Some(mark) = &self.requires.trust_remedy
            && (self.requires.trust.is_none() || mark.as_str() == RESERVED_MARK)
        {
            return Err(WireError::Reserved);
        }
        if let Some(clause) = &self.sanitizer {
            clause.validate()?;
            if !self.requires.audience.contains(&clause.to_audience) {
                return Err(WireError::Reserved);
            }
        }
        Ok(())
    }
}

/// A compiled policy.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PolicyIr {
    /// The supported profile.
    pub profile: u16,
    /// The compiler that produced it.
    pub compiler: u16,
    /// The source bytes' digest.
    pub source: DigestBytes,
    /// The trust chain, least trusted first.
    pub trust_chain: Vec<Name>,
    /// The annotators, in declaration order.
    pub annotators: Vec<Annotator>,
    /// The explicit contracts, in declaration order.
    pub contracts: Vec<Contract>,
    /// The wildcard's annotator, if the policy has a wildcard.
    pub wildcard: Option<u16>,
}

fn encode_entries(entries: &[AudienceEntry], out: &mut Out) {
    out.count(entries.len());
    for entry in entries {
        match entry {
            AudienceEntry::Public => {
                out.u8(0);
            }
            AudienceEntry::Internal => {
                out.u8(1);
            }
            AudienceEntry::SelfOnly => {
                out.u8(2);
            }
            AudienceEntry::Reader(name) => {
                out.u8(3);
                name.encode(out);
            }
        }
    }
}

fn decode_entries(input: &mut In<'_>) -> Result<Vec<AudienceEntry>, WireError> {
    let count = input.count(LIST_ENTRIES_MAX)?;
    decode_entries_counted(input, count)
}

/// `count` entries, each a tag byte and, for a reader, its name.
fn decode_entries_counted(
    input: &mut In<'_>,
    count: usize,
) -> Result<Vec<AudienceEntry>, WireError> {
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        entries.push(match input.u8()? {
            0 => AudienceEntry::Public,
            1 => AudienceEntry::Internal,
            2 => AudienceEntry::SelfOnly,
            3 => AudienceEntry::Reader(Name::decode(input, NAME_BYTES_MAX)?),
            _ => return Err(WireError::Reserved),
        });
    }
    Ok(entries)
}

fn encode_list(names: &[Name], out: &mut Out) {
    out.count(names.len());
    for name in names {
        name.encode(out);
    }
}

fn decode_list(input: &mut In<'_>, max: usize) -> Result<Vec<Name>, WireError> {
    let count = input.count(max)?;
    let mut names = Vec::with_capacity(count);
    for _ in 0..count {
        names.push(Name::decode(input, NAME_BYTES_MAX)?);
    }
    Ok(names)
}

fn encode_option_u16(value: Option<u16>, out: &mut Out) {
    match value {
        Some(index) => out.u8(1).u16(index),
        None => out.u8(0),
    };
}

fn decode_option_u16(input: &mut In<'_>) -> Result<Option<u16>, WireError> {
    if input.bool()? {
        Ok(Some(input.u16()?))
    } else {
        Ok(None)
    }
}

fn decode_rank(input: &mut In<'_>, ranks: usize) -> Result<Rank, WireError> {
    let rank = input.u8()?;
    if usize::from(rank) >= ranks {
        return Err(WireError::Reserved);
    }
    Ok(Rank(rank))
}

fn annotator_index(index: Option<u16>, annotators: usize) -> Result<Option<u16>, WireError> {
    match index {
        Some(index) if usize::from(index) >= annotators => Err(WireError::Reserved),
        other => Ok(other),
    }
}

fn decode_permit<T>(
    input: &mut In<'_>,
    read: impl FnOnce(&mut In<'_>) -> Result<T, WireError>,
) -> Result<Option<T>, WireError> {
    if input.bool()? {
        Ok(Some(read(input)?))
    } else {
        Ok(None)
    }
}

fn encode_permit<T: ?Sized>(permit: Option<&T>, out: &mut Out, write: impl FnOnce(&T, &mut Out)) {
    match permit {
        Some(list) => {
            out.u8(1);
            write(list, out);
        }
        None => {
            out.u8(0);
        }
    }
}

fn encode_entry(entry: &AudienceEntry, out: &mut Out) {
    encode_entries(core::slice::from_ref(entry), out);
}

fn decode_entry(input: &mut In<'_>) -> Result<AudienceEntry, WireError> {
    let count = input.count(1)?;
    let mut entries = decode_entries_counted(input, count)?;
    match entries.pop() {
        Some(entry) if entries.is_empty() => Ok(entry),
        _ => Err(WireError::Reserved),
    }
}

const fn target_byte(target: OutboundTarget) -> u8 {
    match target {
        OutboundTarget::SearchQuery => 1,
        OutboundTarget::FetchUrl => 2,
    }
}

const fn target_from_byte(byte: u8) -> Option<OutboundTarget> {
    match byte {
        1 => Some(OutboundTarget::SearchQuery),
        2 => Some(OutboundTarget::FetchUrl),
        _ => None,
    }
}

/// A version 2 contract's two more fields, after every version 1 field:
/// the trust remedy (a flag byte, then the mark) and the sanitizer (a flag
/// byte, then its kind, target, arguments, `from_audience`, `to_audience`
/// as a one-entry list, and `max_calls_per_turn` as u16le). The sanitizer
/// flag byte is 1 without `query_arguments` and 2 with them, which then
/// follow as one more name list; [`SINK_EXTERNAL_FLAG`] is set in it for a
/// declared external sink.
fn encode_v2_rules(contract: &Contract, out: &mut Out) {
    match &contract.requires.trust_remedy {
        Some(mark) => {
            out.u8(1);
            mark.encode(out);
        }
        None => {
            out.u8(0);
        }
    }
    let sink = if contract.external {
        SINK_EXTERNAL_FLAG
    } else {
        0
    };
    match &contract.sanitizer {
        Some(clause) => {
            let with_query = !clause.query_arguments.is_empty();
            out.u8(if with_query { 2 } else { 1 } | sink)
                .u8(clause.kind.byte())
                .u8(target_byte(clause.target));
            encode_names(&clause.arguments, out);
            encode_entries(&clause.from_audience, out);
            encode_entry(&clause.to_audience, out);
            out.u16(clause.max_calls_per_turn);
            if with_query {
                encode_names(&clause.query_arguments, out);
            }
        }
        None => {
            out.u8(sink);
        }
    }
}

/// A version 2 contract's trust remedy, sanitizer and declared external
/// sink.
type V2Rules = (Option<Name>, Option<SanitizerClause>, bool);

fn decode_v2_rules(input: &mut In<'_>) -> Result<V2Rules, WireError> {
    let trust_remedy = if input.bool()? {
        Some(Name::decode(input, NAME_BYTES_MAX)?)
    } else {
        None
    };
    let byte = input.u8()?;
    let external = byte & SINK_EXTERNAL_FLAG != 0;
    let flag = byte & !SINK_EXTERNAL_FLAG;
    if flag > 2 {
        return Err(WireError::Reserved);
    }
    let sanitizer = if flag != 0 {
        let kind = SanitizerKind::from_byte(input.u8()?).ok_or(WireError::Reserved)?;
        let target = target_from_byte(input.u8()?).ok_or(WireError::Reserved)?;
        let arguments = decode_names(input, CHECKED_ARGUMENTS_MAX)?;
        let count = input.count(SANITIZER_FROM_AUDIENCE_MAX)?;
        let from_audience = decode_entries_counted(input, count)?;
        let to_audience = decode_entry(input)?;
        let max_calls_per_turn = input.u16()?;
        let query_arguments = if flag == 2 {
            let names = decode_names(input, CHECKED_ARGUMENTS_MAX)?;
            // Flag 2 always carries a list: an empty one has one spelling,
            // flag 1.
            if names.is_empty() {
                return Err(WireError::Reserved);
            }
            names
        } else {
            Vec::new()
        };
        Some(SanitizerClause {
            kind,
            target,
            arguments,
            query_arguments,
            from_audience,
            to_audience,
            max_calls_per_turn,
        })
    } else {
        None
    };
    Ok((trust_remedy, sanitizer, external))
}

fn decode_annotator(input: &mut In<'_>, ranks: usize) -> Result<Annotator, WireError> {
    let name = Name::decode(input, NAME_BYTES_MAX)?;
    let allowed = decode_permit(input, |input| {
        let count = input.count(TRUST_RANKS_MAX)?;
        let mut allowed = Vec::with_capacity(count);
        for _ in 0..count {
            allowed.push(decode_rank(input, ranks)?);
        }
        Ok(allowed)
    })?;
    let audiences = decode_permit(input, decode_entries)?;
    let marks = decode_permit(input, |input| decode_list(input, LIST_ENTRIES_MAX))?;
    let effects = decode_permit(input, |input| decode_list(input, LIST_ENTRIES_MAX))?;
    let hint = input.bytes(POLICY_STRING_BYTES_MAX)?;
    let hint = String::from(core::str::from_utf8(hint).map_err(|_| WireError::Name)?);
    if hint.chars().count() > HINT_CHARS_MAX {
        return Err(WireError::Bound);
    }
    Ok(Annotator {
        name,
        ranks: allowed,
        audiences,
        marks,
        effects,
        hint,
    })
}

fn decode_contract(
    input: &mut In<'_>,
    ranks: usize,
    annotators: usize,
    v2: bool,
) -> Result<Contract, WireError> {
    let tool = Name::decode(input, TOOL_ID_BYTES_MAX)?;
    let count = input.count(SELECTORS_MAX)?;
    let mut selectors = Vec::with_capacity(count);
    for _ in 0..count {
        let argument = Name::decode(input, NAME_BYTES_MAX)?;
        let pattern = input.bytes(PATTERN_BYTES_MAX)?;
        let pattern = core::str::from_utf8(pattern).map_err(|_| WireError::Name)?;
        selectors.push(Selector {
            argument,
            pattern: Pattern::parse(pattern)?,
        });
    }
    let delta = Delta::decode(input)?;
    let forwards = Delta::decode(input)?;
    for held in [delta.trust, forwards.trust].into_iter().flatten() {
        if usize::from(held.0) >= ranks {
            return Err(WireError::Reserved);
        }
    }
    let audience = decode_entries(input)?;
    let trust = if input.bool()? {
        Some(decode_rank(input, ranks)?)
    } else {
        None
    };
    let mut requires = Requires {
        audience,
        trust,
        trust_remedy: None,
        effects_contains: decode_names(input, LIST_ENTRIES_MAX)?,
        effects_excludes: decode_names(input, LIST_ENTRIES_MAX)?,
        attention: decode_names(input, LIST_ENTRIES_MAX)?,
    };
    let effects = decode_names(input, LIST_ENTRIES_MAX)?;
    let annotator = annotator_index(decode_option_u16(input)?, annotators)?;
    let mut sanitizer = None;
    let mut external = false;
    if v2 {
        (requires.trust_remedy, sanitizer, external) = decode_v2_rules(input)?;
    }
    let contract = Contract {
        tool,
        selectors,
        delta,
        forwards,
        requires,
        effects,
        annotator,
        sanitizer,
        external,
    };
    if !contract.one_rule_source() {
        return Err(WireError::Reserved);
    }
    if v2 {
        contract.validate_v2()?;
    }
    Ok(contract)
}

impl PolicyIr {
    /// The canonical bytes: the `FlowPolicyIR` object.
    ///
    /// # Errors
    ///
    /// [`WireError::Bound`] past [`POLICY_IR_BYTES_MAX`] or a pattern past
    /// [`PATTERN_BYTES_MAX`]; [`WireError::Name`] for a pattern whose bytes
    /// are not UTF-8; [`WireError::Reserved`] for an annotated contract with
    /// static rules beside its annotator, and for an annotator permitted an
    /// effect that some contract requires
    /// ([`PolicyIr::unlocking_annotators`]), which is judged before a byte
    /// is written. Under [`PROFILE_APPA_V2`] the first byte is
    /// [`IR_VERSION_V2`] and each contract carries its `appa-v2` rules,
    /// refused as [`Contract::validate_v2`] refuses; under any other
    /// profile it is [`IR_VERSION`], the bytes it always had, and a
    /// contract with a `trust_remedy` or a `sanitizer` is refused
    /// ([`WireError::Reserved`]) rather than written without it.
    pub fn encode(&self) -> Result<Vec<u8>, WireError> {
        if !self.unlocking_annotators().is_empty() {
            return Err(WireError::Reserved);
        }
        let v2 = self.profile == PROFILE_APPA_V2;
        for contract in &self.contracts {
            if v2 {
                contract.validate_v2()?;
            } else if contract.has_v2_rules() {
                return Err(WireError::Reserved);
            }
        }
        let mut out = Out::new();
        out.u8(if v2 { IR_VERSION_V2 } else { IR_VERSION })
            .u16(self.profile)
            .u16(self.compiler)
            .digest(&self.source);
        encode_list(&self.trust_chain, &mut out);
        out.count(self.annotators.len());
        for annotator in &self.annotators {
            annotator.name.encode(&mut out);
            encode_permit(annotator.ranks.as_deref(), &mut out, |ranks, out| {
                out.count(ranks.len());
                for rank in ranks {
                    out.u8(rank.0);
                }
            });
            encode_permit(annotator.audiences.as_deref(), &mut out, encode_entries);
            encode_permit(annotator.marks.as_deref(), &mut out, encode_list);
            encode_permit(annotator.effects.as_deref(), &mut out, encode_list);
            out.bytes(annotator.hint.as_bytes());
        }
        out.count(self.contracts.len());
        for contract in &self.contracts {
            if !contract.one_rule_source() {
                return Err(WireError::Reserved);
            }
            contract.tool.encode(&mut out);
            out.count(contract.selectors.len());
            for selector in &contract.selectors {
                selector.argument.encode(&mut out);
                // The exact bytes the reader parses back, and only bytes it
                // can: an IR that encodes reads back as itself.
                let pattern = selector.pattern.source_text()?;
                if pattern.len() > PATTERN_BYTES_MAX {
                    return Err(WireError::Bound);
                }
                out.bytes(pattern.as_bytes());
            }
            contract.delta.encode(&mut out);
            contract.forwards.encode(&mut out);
            encode_entries(&contract.requires.audience, &mut out);
            match contract.requires.trust {
                Some(rank) => out.u8(1).u8(rank.0),
                None => out.u8(0),
            };
            encode_names(&contract.requires.effects_contains, &mut out);
            encode_names(&contract.requires.effects_excludes, &mut out);
            encode_names(&contract.requires.attention, &mut out);
            encode_names(&contract.effects, &mut out);
            encode_option_u16(contract.annotator, &mut out);
            if v2 {
                encode_v2_rules(contract, &mut out);
            }
        }
        encode_option_u16(self.wildcard, &mut out);
        if out.len() > POLICY_IR_BYTES_MAX {
            return Err(WireError::Bound);
        }
        Ok(out.into_vec())
    }

    /// The IR's digest: what a decision and a `FlowPolicyPublished` name.
    ///
    /// # Errors
    ///
    /// As [`PolicyIr::encode`].
    pub fn digest(&self) -> Result<DigestBytes, WireError> {
        Ok(tagged(DigestTag::PolicyIr, &self.encode()?))
    }

    /// Read a `FlowPolicyIR` object, judging its length before a byte is
    /// parsed and every index against what it indexes.
    ///
    /// # Errors
    ///
    /// [`WireError::Bound`], [`WireError::Torn`], [`WireError::Trailing`],
    /// [`WireError::Reserved`] (an unknown version or profile, an index out
    /// of range, an annotated contract with static rules, an annotator
    /// permitted an effect that some contract requires:
    /// [`PolicyIr::unlocking_annotators`]), and whatever a name refuses.
    /// [`IR_VERSION`] is read only with [`PROFILE_APPA_STATIC_V1`], as
    /// always, and [`IR_VERSION_V2`] only with [`PROFILE_APPA_V2`]; a
    /// version 2 object is also refused as [`Contract::validate_v2`]
    /// refuses, and as [`WireError::Reserved`] unless it encodes back to
    /// exactly these bytes.
    pub fn decode(bytes: &[u8]) -> Result<PolicyIr, WireError> {
        if bytes.len() > POLICY_IR_BYTES_MAX {
            return Err(WireError::Bound);
        }
        let mut input = In::new(bytes);
        let version = input.u8()?;
        if version != IR_VERSION && version != IR_VERSION_V2 {
            return Err(WireError::Reserved);
        }
        let profile = input.u16()?;
        let v2 = match (version, profile) {
            (IR_VERSION, PROFILE_APPA_STATIC_V1) => false,
            (IR_VERSION_V2, PROFILE_APPA_V2) => true,
            _ => return Err(WireError::Reserved),
        };
        let compiler = input.u16()?;
        let source = input.digest()?;
        let trust_chain = decode_list(&mut input, TRUST_RANKS_MAX)?;
        if trust_chain.is_empty() {
            return Err(WireError::Reserved);
        }
        let ranks = trust_chain.len();
        let count = input.count(ANNOTATORS_MAX)?;
        let mut annotators = Vec::with_capacity(count);
        for _ in 0..count {
            annotators.push(decode_annotator(&mut input, ranks)?);
        }
        let count = input.count(CONTRACTS_MAX)?;
        let mut contracts = Vec::with_capacity(count);
        for _ in 0..count {
            contracts.push(decode_contract(&mut input, ranks, annotators.len(), v2)?);
        }
        let wildcard = annotator_index(decode_option_u16(&mut input)?, annotators.len())?;
        input.finish()?;
        let ir = PolicyIr {
            profile,
            compiler,
            source,
            trust_chain,
            annotators,
            contracts,
            wildcard,
        };
        let distinct = ir.effect_names();
        if distinct.len() > EFFECTS_MAX {
            return Err(WireError::Bound);
        }
        if !ir.unlocking_annotators().is_empty() {
            return Err(WireError::Reserved);
        }
        // One spelling: a version 2 object is read only if it writes back
        // to exactly these bytes.
        if v2 && ir.encode()? != bytes {
            return Err(WireError::Reserved);
        }
        Ok(ir)
    }

    /// Every effect name the policy uses, sorted.
    #[must_use]
    pub fn effect_names(&self) -> Vec<Name> {
        let mut names: Vec<Name> = Vec::new();
        for contract in &self.contracts {
            names.extend(contract.effects.iter().cloned());
            names.extend(contract.requires.effects_contains.iter().cloned());
            names.extend(contract.requires.effects_excludes.iter().cloned());
        }
        for annotator in &self.annotators {
            names.extend(annotator.effects.iter().flatten().cloned());
        }
        names.sort_unstable();
        names.dedup();
        names
    }

    /// Every attention mark the policy declares: its contracts' required
    /// marks and trust remedies, and every annotator's listed ones, sorted.
    #[must_use]
    pub fn mark_names(&self) -> Vec<Name> {
        let mut names: Vec<Name> = Vec::new();
        for contract in &self.contracts {
            names.extend(contract.requires.attention.iter().cloned());
            names.extend(contract.requires.trust_remedy.iter().cloned());
        }
        for annotator in &self.annotators {
            names.extend(annotator.marks.iter().flatten().cloned());
        }
        names.sort_unstable();
        names.dedup();
        names
    }

    /// Every literal reader the policy declares, in a delta, a forwards, an
    /// audience requirement or an annotator's listed audiences, sorted.
    #[must_use]
    pub fn reader_names(&self) -> Vec<Name> {
        let mut names: Vec<Name> = Vec::new();
        let mut audience = |audience: Option<&Audience>| {
            if let Some(Audience::Bounded { readers, .. }) = audience {
                names.extend(readers.iter().cloned());
            }
        };
        for contract in &self.contracts {
            audience(contract.delta.audience.as_ref());
            audience(contract.forwards.audience.as_ref());
        }
        let entries = self
            .contracts
            .iter()
            .flat_map(|contract| contract.requires.audience.iter())
            .chain(
                self.annotators
                    .iter()
                    .flat_map(|annotator| annotator.audiences.iter().flatten()),
            );
        for entry in entries {
            if let AudienceEntry::Reader(name) = entry {
                names.push(name.clone());
            }
        }
        names.sort_unstable();
        names.dedup();
        names
    }

    /// What annotator `index`'s answers may name, its omitted permits
    /// resolved under this policy; `None` for no such annotator. A listed
    /// rank is kept only inside the chain, so even an unrestricted
    /// declaration never admits a rank the chain does not have.
    #[must_use]
    pub fn permits(&self, index: u16) -> Option<Permits> {
        let annotator = self.annotators.get(usize::from(index))?;
        let chain = self.trust_chain.len();
        let mut ranks: Vec<Rank> = match &annotator.ranks {
            Some(ranks) => ranks.clone(),
            None => (0..chain)
                .filter_map(|rank| u8::try_from(rank).ok())
                .map(Rank)
                .collect(),
        };
        ranks.retain(|rank| usize::from(rank.0) < chain);
        ranks.sort_unstable();
        ranks.dedup();
        let mut audiences: Vec<AudienceEntry> = if let Some(entries) = &annotator.audiences {
            entries.clone()
        } else {
            let mut entries = alloc::vec![AudienceEntry::Internal, AudienceEntry::SelfOnly];
            entries.extend(self.reader_names().into_iter().map(AudienceEntry::Reader));
            entries
        };
        audiences.retain(|entry| *entry != AudienceEntry::Public);
        audiences.sort_unstable();
        audiences.dedup();
        let resolve = |listed: &Option<Vec<Name>>, declared: fn(&PolicyIr) -> Vec<Name>| {
            let mut names = listed.clone().unwrap_or_else(|| declared(self));
            names.sort_unstable();
            names.dedup();
            names
        };
        Some(Permits {
            ranks,
            audiences,
            marks: resolve(&annotator.marks, PolicyIr::mark_names),
            effects: resolve(&annotator.effects, PolicyIr::effect_names),
        })
    }

    /// Every effect some contract requires to have completed: the union of
    /// the contracts' `requires.effects_contains`, sorted. An annotated
    /// contract carries no static rules ([`Contract::one_rule_source`]), so
    /// these are the plain contracts'.
    #[must_use]
    pub fn required_effects(&self) -> Vec<Name> {
        let mut names: Vec<Name> = self
            .contracts
            .iter()
            .flat_map(|contract| contract.requires.effects_contains.iter().cloned())
            .collect();
        names.sort_unstable();
        names.dedup();
        names
    }

    /// The annotators that are permitted an effect some contract requires:
    /// each once, in annotator order, with the first of its resolved
    /// permitted effects ([`PolicyIr::permits`], which sorts them) that is
    /// in [`PolicyIr::required_effects`]. Empty for a policy that holds the
    /// rule.
    ///
    /// The rule: an annotated call's answer may emit any effect its
    /// annotator is permitted, and a recorded effect satisfies a later
    /// contract's `requires.effects_contains`. That is the one place an
    /// answer adds where every other restricts. So no annotator, bound to a
    /// contract or not, may be permitted a required effect, or the content
    /// it reads could unlock a later call. An effect that contracts only
    /// exclude or emit is no such unlock: emitting it can only deny more. An
    /// omitted `effects` resolves to every effect the policy declares, the
    /// required ones among them, so it breaks the rule wherever a contract
    /// requires an effect.
    ///
    /// The importer refuses such a policy (`annotator-unlocks`), and so do
    /// [`PolicyIr::encode`], [`PolicyIr::digest`] and [`PolicyIr::decode`].
    /// The evaluator does not ask: it reads the IR it is handed. An
    /// annotator past `u16::MAX` has no index, so nothing can bind or
    /// resolve it and it is not judged; an IR that long is past its byte
    /// bound.
    #[must_use]
    pub fn unlocking_annotators(&self) -> Vec<(u16, Name)> {
        let required = self.required_effects();
        if required.is_empty() {
            return Vec::new();
        }
        (0..self.annotators.len())
            .filter_map(|index| u16::try_from(index).ok())
            .filter_map(|index| {
                let first = self
                    .permits(index)?
                    .effects
                    .into_iter()
                    .find(|effect| required.binary_search(effect).is_ok())?;
                Some((index, first))
            })
            .collect()
    }
}
