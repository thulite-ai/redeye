//! The flow algebra: `OpenAPPA`'s audience, trust and effects as a facet
//! beside the data label, and the states a label can be in.
//!
//! # One label system, one projection
//!
//! [`Label`] already unions influence tags, raises the
//! confidentiality class and intersects the allowed disclosures. Redeye
//! keeps those rules exactly ([`FlowLabel::join`] calls [`Label::join`]) and
//! adds a [`FlowFacet`] for what that vocabulary cannot say: an `OpenAPPA`
//! trust rank, an audience, and the effects a trajectory has had.
//!
//! The facet's join is a meet of permissions, so it only ever restricts:
//!
//! * trust takes the **less** trusted rank;
//! * the audience is intersected, and where an intersection needs a
//!   membership fact this crate does not have (is this literal reader
//!   internal?) it
//!   under-approximates: the result never allows a reader either parent did
//!   not provably allow;
//! * effects are unioned, and a union past [`EFFECTS_MAX`] is
//!   [`Effects::Overflow`]: absorbing, never truncated, and it keeps the
//!   trust and audience it was joined with.
//!
//! A public `OpenAPPA` audience means "no additional audience restriction".
//! It is not a wildcard destination in the label's finite disclosure set,
//! which keeps deciding: the effective allowance is the intersection of the
//! two.
//!
//! # Absent is unknown, never public
//!
//! [`LabelState`] is known, pending, unknown or incomplete, and the join
//! absorbs toward the worse state: a value derived from anything unknown is
//! unknown. Nothing here turns a missing, torn, foreign or unsupported label
//! into the public one.
//!
//! # Total, so every grouping agrees
//!
//! The facet join is total: an effects overflow stays inside the facet
//! instead of turning the state unknown. The state join is then the known
//! facets' join below the chain pending, incomplete, unknown (the lesser
//! reason the worse), so it is commutative, associative and idempotent in
//! every grouping. (Were an overflow `Unknown(Bound)` instead,
//! `(A join B) join Pending` would be unknown but `A join (B join Pending)`
//! pending, because pending would already have discarded B's effects.)

use alloc::vec::Vec;

use crate::bounds::{EFFECTS_MAX, READERS_MAX};
use crate::label::{Label, LabelResult, TransformationId};

use crate::name::{Name, decode_names, encode_names, name_set};
use crate::wire::{DigestTag, In, Out, WireError, tagged};

/// A trust rank: an index into a policy's trust chain, 0 the least trusted.
///
/// A rank means something only under the chain it was resolved against;
/// stored labels carry the rank's name (see [`FacetWire`]), never its index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Rank(pub u8);

/// The built-in audience scopes `OpenAPPA` orders `self` within `internal`
/// within `public`, as the allowed readers a bounded audience starts from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Base {
    /// No built-in scope: only the literal readers.
    Nobody = 0,
    /// The trajectory's own principal.
    SelfOnly = 1,
    /// The principal's organisation.
    Internal = 2,
}

impl Base {
    /// The wire byte.
    #[must_use]
    pub const fn byte(self) -> u8 {
        self as u8
    }

    /// The scope a wire byte names.
    #[must_use]
    pub const fn from_byte(byte: u8) -> Option<Base> {
        match byte {
            0 => Some(Base::Nobody),
            1 => Some(Base::SelfOnly),
            2 => Some(Base::Internal),
            _ => None,
        }
    }
}

/// Who may read: everyone, or a built-in scope plus literal readers.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Audience {
    /// No audience restriction.
    Public,
    /// The base scope's members and these readers, sorted and deduplicated.
    Bounded {
        /// The built-in scope.
        base: Base,
        /// Literal readers, sorted.
        readers: Vec<Name>,
    },
}

/// One entry of an audience list or an audience requirement.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AudienceEntry {
    /// `public`.
    Public,
    /// `internal`.
    Internal,
    /// `self`.
    SelfOnly,
    /// A literal reader.
    Reader(Name),
}

impl Audience {
    /// The audience nobody may read.
    #[must_use]
    pub fn nobody() -> Audience {
        Audience::Bounded {
            base: Base::Nobody,
            readers: Vec::new(),
        }
    }

    /// The audience a list of entries declares: `public` alone, or at most
    /// one of `self` and `internal` beside literal readers.
    ///
    /// # Errors
    ///
    /// [`AudienceError::Mixed`] for `public` beside anything or `self`
    /// beside `internal`, [`AudienceError::Empty`] for no entries, and
    /// [`AudienceError::Bound`] past [`READERS_MAX`] readers.
    pub fn from_entries(entries: &[AudienceEntry]) -> Result<Audience, AudienceError> {
        if entries.is_empty() {
            return Err(AudienceError::Empty);
        }
        let mut base = None;
        let mut readers = Vec::new();
        let mut public = false;
        for entry in entries {
            match entry {
                AudienceEntry::Public => public = true,
                AudienceEntry::Internal | AudienceEntry::SelfOnly => {
                    let this = if *entry == AudienceEntry::Internal {
                        Base::Internal
                    } else {
                        Base::SelfOnly
                    };
                    if base.is_some_and(|held| held != this) {
                        return Err(AudienceError::Mixed);
                    }
                    base = Some(this);
                }
                AudienceEntry::Reader(name) => readers.push(name.clone()),
            }
        }
        if public {
            return if entries.len() == 1 {
                Ok(Audience::Public)
            } else {
                Err(AudienceError::Mixed)
            };
        }
        let readers = name_set(readers, READERS_MAX).map_err(|_| AudienceError::Bound)?;
        Ok(Audience::Bounded {
            base: base.unwrap_or(Base::Nobody),
            readers,
        })
    }

    /// The meet: readers both allow, provably.
    #[must_use]
    pub fn meet(&self, other: &Audience) -> Audience {
        match (self, other) {
            (Audience::Public, held) | (held, Audience::Public) => held.clone(),
            (
                Audience::Bounded {
                    base: left,
                    readers: ours,
                },
                Audience::Bounded {
                    base: right,
                    readers: theirs,
                },
            ) => Audience::Bounded {
                base: (*left).min(*right),
                readers: ours
                    .iter()
                    .filter(|reader| theirs.binary_search(reader).is_ok())
                    .cloned()
                    .collect(),
            },
        }
    }

    /// Whether this audience provably allows `entry`.
    #[must_use]
    pub fn allows(&self, entry: &AudienceEntry) -> bool {
        match (self, entry) {
            (Audience::Public, _) => true,
            (Audience::Bounded { .. }, AudienceEntry::Public) => false,
            (Audience::Bounded { base, .. }, AudienceEntry::Internal) => *base >= Base::Internal,
            (Audience::Bounded { base, .. }, AudienceEntry::SelfOnly) => *base >= Base::SelfOnly,
            (Audience::Bounded { readers, .. }, AudienceEntry::Reader(name)) => {
                readers.binary_search(name).is_ok()
            }
        }
    }

    /// Whether every reader `self` allows, `other` provably allows too:
    /// `self` is no wider.
    #[must_use]
    pub fn no_wider_than(&self, other: &Audience) -> bool {
        self.meet(other) == *self
    }

    /// Write this audience.
    pub fn encode(&self, out: &mut Out) {
        match self {
            Audience::Public => {
                out.u8(0xff);
            }
            Audience::Bounded { base, readers } => {
                out.u8(base.byte());
                encode_names(readers, out);
            }
        }
    }

    /// Read an audience.
    ///
    /// # Errors
    ///
    /// [`WireError::Reserved`] for an unknown base, and whatever the name
    /// list refuses.
    pub fn decode(input: &mut In<'_>) -> Result<Audience, WireError> {
        let byte = input.u8()?;
        if byte == 0xff {
            return Ok(Audience::Public);
        }
        let base = Base::from_byte(byte).ok_or(WireError::Reserved)?;
        let readers = decode_names(input, READERS_MAX)?;
        Ok(Audience::Bounded { base, readers })
    }
}

/// Why an audience list was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AudienceError {
    /// `public` beside another entry, or `self` beside `internal`.
    Mixed,
    /// No entries.
    Empty,
    /// More readers than the bound.
    Bound,
}

/// The effects a trajectory has had: listed, or more distinct ones than
/// [`EFFECTS_MAX`], past which which ones is not kept.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Effects {
    /// These, sorted and deduplicated, at most [`EFFECTS_MAX`].
    Listed(Vec<Name>),
    /// More than [`EFFECTS_MAX`]: it absorbs every union, and any requirement
    /// that reads effects is undecided on it (never met, never refused).
    Overflow,
}

impl Effects {
    /// No effects.
    #[must_use]
    pub const fn none() -> Effects {
        Effects::Listed(Vec::new())
    }

    /// The set `names` makes: sorted and deduplicated, or the overflow past
    /// [`EFFECTS_MAX`], never truncated.
    #[must_use]
    pub fn from_names(names: Vec<Name>) -> Effects {
        name_set(names, EFFECTS_MAX).map_or(Effects::Overflow, Effects::Listed)
    }

    /// The union: the overflow if either side is one or the union is past
    /// [`EFFECTS_MAX`]. Set union with every set past the bound collapsed to
    /// one absorbing value, so it is commutative, associative and idempotent.
    #[must_use]
    pub fn union(&self, other: &Effects) -> Effects {
        match (self, other) {
            (Effects::Listed(left), Effects::Listed(right)) => {
                let mut all = left.clone();
                all.extend(right.iter().cloned());
                Effects::from_names(all)
            }
            _ => Effects::Overflow,
        }
    }

    /// The listed effects, or `None` for the overflow.
    #[must_use]
    pub fn listed(&self) -> Option<&[Name]> {
        match self {
            Effects::Listed(names) => Some(names),
            Effects::Overflow => None,
        }
    }

    /// Whether `effect` has completed: `None` for the overflow, where it is
    /// not known.
    #[must_use]
    pub fn contains(&self, effect: &Name) -> Option<bool> {
        self.listed()
            .map(|names| names.binary_search(effect).is_ok())
    }

    /// Whether every effect `other` holds, this holds too.
    #[must_use]
    pub fn covers(&self, other: &Effects) -> bool {
        match (self, other) {
            (Effects::Overflow, _) => true,
            (Effects::Listed(_), Effects::Overflow) => false,
            (Effects::Listed(ours), Effects::Listed(theirs)) => theirs
                .iter()
                .all(|effect| ours.binary_search(effect).is_ok()),
        }
    }

    /// Write these effects: 0 and the list, or 1 for the overflow.
    pub fn encode(&self, out: &mut Out) {
        match self {
            Effects::Listed(names) => {
                out.u8(0);
                encode_names(names, out);
            }
            Effects::Overflow => {
                out.u8(1);
            }
        }
    }

    /// Read effects.
    ///
    /// # Errors
    ///
    /// [`WireError::Reserved`] for an unknown tag, and whatever the name
    /// list refuses.
    pub fn decode(input: &mut In<'_>) -> Result<Effects, WireError> {
        match input.u8()? {
            0 => Ok(Effects::Listed(decode_names(input, EFFECTS_MAX)?)),
            1 => Ok(Effects::Overflow),
            _ => Err(WireError::Reserved),
        }
    }
}

/// What `OpenAPPA` tracks for a trajectory, beside the existing label.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FlowFacet {
    /// The trust rank, under the policy it was resolved against.
    pub trust: Rank,
    /// Who may read.
    pub audience: Audience,
    /// The effects that have completed.
    pub effects: Effects,
}

impl FlowFacet {
    /// A new root's baseline under a chain of `ranks` ranks: the most
    /// trusted rank, no audience restriction, no effects. Only a genuine
    /// new root starts here; everything it reads joins its label in.
    #[must_use]
    pub fn root(ranks: usize) -> FlowFacet {
        FlowFacet {
            trust: Rank(u8::try_from(ranks.saturating_sub(1)).unwrap_or(u8::MAX)),
            audience: Audience::Public,
            effects: Effects::none(),
        }
    }

    /// The facet of a value derived from both: the less trusted rank, the
    /// audiences' meet, the effects' union. Total: past [`EFFECTS_MAX`] the
    /// union is [`Effects::Overflow`], never truncated, and the trust and
    /// audience are kept exactly.
    #[must_use]
    pub fn join(&self, other: &FlowFacet) -> FlowFacet {
        FlowFacet {
            trust: self.trust.min(other.trust),
            audience: self.audience.meet(&other.audience),
            effects: self.effects.union(&other.effects),
        }
    }

    /// Whether this facet is no less restrictive than `other` in every
    /// component.
    #[must_use]
    pub fn restricts(&self, other: &FlowFacet) -> bool {
        self.trust <= other.trust
            && self.audience.no_wider_than(&other.audience)
            && self.effects.covers(&other.effects)
    }
}

/// Why a label is unknown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UnknownReason {
    /// No label was found for an input.
    Missing,
    /// A label descriptor's bytes are torn.
    DescriptorTorn,
    /// A descriptor or encoding version this reader does not read.
    Version,
    /// A descriptor that is not the one its binding commits to.
    DescriptorMismatch,
    /// A descriptor for another object or another object version.
    ObjectMismatch,
    /// A descriptor whose label is not its object's label.
    LabelMismatch,
    /// A descriptor resolved under another policy than its binding names.
    PolicyMismatch,
    /// A label from another account or scope.
    ForeignScope,
    /// A binding the owning store's authenticated manifest does not carry.
    StoreUnauthenticated,
    /// A trust rank the current policy's chain does not name.
    RankUnresolved,
    /// A union past its bound: an effect requirement read on an
    /// [`Effects::Overflow`].
    Bound,
    /// A coverage gap: what was watched is incomplete.
    Incomplete,
    /// A result no rule accounts for entered the run. No earlier variant
    /// moves for it.
    Unaccounted,
    /// An earlier answer this turn cites has no label on hand.
    PriorUnrecorded,
}

impl UnknownReason {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            UnknownReason::Missing => "label-missing",
            UnknownReason::DescriptorTorn => "label-descriptor-torn",
            UnknownReason::Version => "label-version-unsupported",
            UnknownReason::DescriptorMismatch => "label-descriptor-mismatch",
            UnknownReason::ObjectMismatch => "label-object-mismatch",
            UnknownReason::LabelMismatch => "label-data-label-mismatch",
            UnknownReason::PolicyMismatch => "label-policy-mismatch",
            UnknownReason::ForeignScope => "label-foreign-scope",
            UnknownReason::StoreUnauthenticated => "label-store-unauthenticated",
            UnknownReason::RankUnresolved => "label-rank-unresolved",
            UnknownReason::Bound => "label-bound",
            UnknownReason::Incomplete => "label-incomplete",
            UnknownReason::Unaccounted => "label-unaccounted",
            UnknownReason::PriorUnrecorded => "label-prior-unrecorded",
        }
    }
}

/// The state of a flow label: never a reassuring boolean.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LabelState {
    /// Known from authenticated facts.
    Known(FlowFacet),
    /// Awaiting an asynchronous fact (an annotation, a binding).
    Pending,
    /// Observation of the interval is incomplete.
    Incomplete,
    /// Unknown, by name.
    Unknown(UnknownReason),
}

impl LabelState {
    /// The state's wire tag.
    #[must_use]
    pub const fn tag(&self) -> u8 {
        match self {
            LabelState::Known(_) => 1,
            LabelState::Pending => 2,
            LabelState::Incomplete => 3,
            LabelState::Unknown(_) => 4,
        }
    }

    /// The state of a value derived from both. It absorbs toward the worse
    /// state (unknown, then incomplete, then pending), two unknowns keep the
    /// lesser reason, and two known facets join totally (see the module's
    /// "Total" note), so the join is commutative, associative and idempotent.
    #[must_use]
    pub fn join(&self, other: &LabelState) -> LabelState {
        match (self, other) {
            (LabelState::Unknown(left), LabelState::Unknown(right)) => {
                LabelState::Unknown((*left).min(*right))
            }
            (LabelState::Unknown(reason), _) | (_, LabelState::Unknown(reason)) => {
                LabelState::Unknown(*reason)
            }
            (LabelState::Incomplete, _) | (_, LabelState::Incomplete) => LabelState::Incomplete,
            (LabelState::Pending, _) | (_, LabelState::Pending) => LabelState::Pending,
            (LabelState::Known(left), LabelState::Known(right)) => {
                LabelState::Known(left.join(right))
            }
        }
    }

    /// The facet, if known.
    #[must_use]
    pub fn known(&self) -> Option<&FlowFacet> {
        match self {
            LabelState::Known(facet) => Some(facet),
            _ => None,
        }
    }
}

/// A value's whole label: the existing one, and the flow facet's state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlowLabel {
    /// The existing label, under its own rules.
    pub data: Label,
    /// The flow facet.
    pub flow: LabelState,
}

impl FlowLabel {
    /// The label of a value derived from both: [`Label::join`] for the
    /// existing label, unchanged, and [`LabelState::join`] for the facet.
    ///
    /// # Errors
    ///
    /// Whatever [`Label::join`] refuses.
    pub fn join(
        &self,
        other: &FlowLabel,
        transformation: TransformationId,
    ) -> LabelResult<FlowLabel> {
        Ok(FlowLabel {
            data: self.data.join(&other.data, transformation)?,
            flow: self.flow.join(&other.flow),
        })
    }
}

/// A facet as it is stored: its trust rank by name, so a later policy whose
/// chain is ordered differently resolves it by name, never by index.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FacetWire {
    /// The trust rank's name.
    pub trust: Name,
    /// Who may read.
    pub audience: Audience,
    /// The completed effects.
    pub effects: Effects,
}

impl FacetWire {
    /// Store `facet`, naming its rank from `chain`.
    ///
    /// # Errors
    ///
    /// [`UnknownReason::RankUnresolved`] if `chain` has no such rank.
    pub fn from_facet(facet: &FlowFacet, chain: &[Name]) -> Result<FacetWire, UnknownReason> {
        let trust = chain
            .get(usize::from(facet.trust.0))
            .cloned()
            .ok_or(UnknownReason::RankUnresolved)?;
        Ok(FacetWire {
            trust,
            audience: facet.audience.clone(),
            effects: facet.effects.clone(),
        })
    }

    /// The facet under `chain`.
    ///
    /// # Errors
    ///
    /// [`UnknownReason::RankUnresolved`] if `chain` does not name the rank.
    pub fn resolve(&self, chain: &[Name]) -> Result<FlowFacet, UnknownReason> {
        let index = chain
            .iter()
            .position(|rank| *rank == self.trust)
            .ok_or(UnknownReason::RankUnresolved)?;
        Ok(FlowFacet {
            trust: Rank(u8::try_from(index).map_err(|_| UnknownReason::RankUnresolved)?),
            audience: self.audience.clone(),
            effects: self.effects.clone(),
        })
    }

    /// Write this facet.
    pub fn encode(&self, out: &mut Out) {
        self.trust.encode(out);
        self.audience.encode(out);
        self.effects.encode(out);
    }

    /// Read a facet.
    ///
    /// # Errors
    ///
    /// Whatever its fields refuse.
    pub fn decode(input: &mut In<'_>) -> Result<FacetWire, WireError> {
        let trust = Name::decode(input, crate::bounds::NAME_BYTES_MAX)?;
        let audience = Audience::decode(input)?;
        let effects = Effects::decode(input)?;
        Ok(FacetWire {
            trust,
            audience,
            effects,
        })
    }

    /// This facet's digest.
    #[must_use]
    pub fn digest(&self) -> crate::hash::DigestBytes {
        let mut out = Out::new();
        self.encode(&mut out);
        tagged(DigestTag::Facet, out.as_slice())
    }
}
