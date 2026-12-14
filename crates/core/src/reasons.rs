//! The register of Redeye verdict reasons: u16 codes in their own space,
//! carried with a proposed verdict (an audit line's `reason`).
//!
//! Code 0 is "none". A code is stable and never reused: a new reason takes
//! the next free code of its band, and a retired one keeps its code unlisted
//! forever.
//!
//! The bands: `0x01xx` a label's [`UnknownReason`], `0x02xx` the evaluator's
//! other [`UndecidedReason`]s, `0x03xx` the owner's own causes for a verdict
//! it could not compute, `0x04xx` the evaluator's [`DenyReason`]s. Each
//! evaluator reason keeps its own name; the mappings below are exhaustive,
//! so a new evaluator reason does not compile until it is registered here.
//!
//! This is the one source of truth. A reader a release behind a later
//! register reads a code it does not know as unknown, with no cause, never as
//! a refusal.

use crate::eval::{DenyReason, UndecidedReason};
use crate::flow::UnknownReason;

/// No reason: the code a Proposed fact carries when it names none.
pub const NONE: u16 = 0;

/// One registered verdict reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u16)]
pub enum VerdictReason {
    /// [`UnknownReason::Missing`].
    LabelMissing = 0x0101,
    /// [`UnknownReason::DescriptorTorn`].
    LabelDescriptorTorn = 0x0102,
    /// [`UnknownReason::Version`].
    LabelVersion = 0x0103,
    /// [`UnknownReason::DescriptorMismatch`].
    LabelDescriptorMismatch = 0x0104,
    /// [`UnknownReason::ObjectMismatch`].
    LabelObjectMismatch = 0x0105,
    /// [`UnknownReason::LabelMismatch`].
    LabelDataLabelMismatch = 0x0106,
    /// [`UnknownReason::PolicyMismatch`].
    LabelPolicyMismatch = 0x0107,
    /// [`UnknownReason::ForeignScope`].
    LabelForeignScope = 0x0108,
    /// [`UnknownReason::StoreUnauthenticated`].
    LabelStoreUnauthenticated = 0x0109,
    /// [`UnknownReason::RankUnresolved`].
    LabelRankUnresolved = 0x010A,
    /// [`UnknownReason::Bound`].
    LabelBound = 0x010B,
    /// [`UnknownReason::Incomplete`].
    LabelIncomplete = 0x010C,
    /// [`UnknownReason::Unaccounted`].
    LabelUnaccounted = 0x010D,
    /// [`UnknownReason::PriorUnrecorded`].
    LabelPriorUnrecorded = 0x010E,
    /// [`UndecidedReason::PolicyRevision`].
    PolicyRevision = 0x0201,
    /// [`UndecidedReason::LabelPending`].
    LabelPending = 0x0202,
    /// [`UndecidedReason::LabelIncomplete`].
    LabelObservationIncomplete = 0x0203,
    /// [`UndecidedReason::AnnotationPending`].
    AnnotationPending = 0x0204,
    /// [`UndecidedReason::AnnotationMismatch`].
    AnnotationMismatch = 0x0205,
    /// [`UndecidedReason::AnnotationOutOfBounds`].
    AnnotationOutOfBounds = 0x0206,
    /// The tool the model named was not offered this turn (D5): given to no
    /// evaluator.
    ToolNotOffered = 0x0301,
    /// Not covered: the turn cites an earlier answer.
    NotCoveredCitesEarlier = 0x0302,
    /// Not covered: the turn is offered a provider-hosted tool.
    NotCoveredHostedOffered = 0x0303,
    /// Not covered: a run whose policy scope the feed cannot resolve (a
    /// granted run, a scheduled run, a delegate's child: D4).
    NotCoveredRun = 0x0304,
    /// [`DenyReason::NoContract`].
    DenyNoContract = 0x0401,
    /// [`DenyReason::ArgumentSchema`].
    DenyArgumentSchema = 0x0402,
    /// [`DenyReason::Bound`].
    DenyCallBound = 0x0403,
    /// [`DenyReason::TrustBelow`].
    DenyTrustBelow = 0x0404,
    /// [`DenyReason::AudienceMissing`].
    DenyAudienceMissing = 0x0405,
    /// [`DenyReason::EffectMissing`].
    DenyEffectMissing = 0x0406,
    /// [`DenyReason::EffectExcluded`].
    DenyEffectExcluded = 0x0407,
    /// [`DenyReason::OutboundSecret`].
    DenyOutboundSecret = 0x0408,
}

impl VerdictReason {
    /// Every registered reason, in code order.
    pub const ALL: [VerdictReason; 32] = [
        VerdictReason::LabelMissing,
        VerdictReason::LabelDescriptorTorn,
        VerdictReason::LabelVersion,
        VerdictReason::LabelDescriptorMismatch,
        VerdictReason::LabelObjectMismatch,
        VerdictReason::LabelDataLabelMismatch,
        VerdictReason::LabelPolicyMismatch,
        VerdictReason::LabelForeignScope,
        VerdictReason::LabelStoreUnauthenticated,
        VerdictReason::LabelRankUnresolved,
        VerdictReason::LabelBound,
        VerdictReason::LabelIncomplete,
        VerdictReason::LabelUnaccounted,
        VerdictReason::LabelPriorUnrecorded,
        VerdictReason::PolicyRevision,
        VerdictReason::LabelPending,
        VerdictReason::LabelObservationIncomplete,
        VerdictReason::AnnotationPending,
        VerdictReason::AnnotationMismatch,
        VerdictReason::AnnotationOutOfBounds,
        VerdictReason::ToolNotOffered,
        VerdictReason::NotCoveredCitesEarlier,
        VerdictReason::NotCoveredHostedOffered,
        VerdictReason::NotCoveredRun,
        VerdictReason::DenyNoContract,
        VerdictReason::DenyArgumentSchema,
        VerdictReason::DenyCallBound,
        VerdictReason::DenyTrustBelow,
        VerdictReason::DenyAudienceMissing,
        VerdictReason::DenyEffectMissing,
        VerdictReason::DenyEffectExcluded,
        VerdictReason::DenyOutboundSecret,
    ];

    /// The reason's code on the wire.
    #[must_use]
    pub const fn code(self) -> u16 {
        self as u16
    }

    /// The registered reason for `code`, or `None` for 0 and for a code
    /// this register does not list.
    #[must_use]
    pub fn from_code(code: u16) -> Option<VerdictReason> {
        VerdictReason::ALL
            .into_iter()
            .find(|reason| reason.code() == code)
    }

    /// A label's unknown reason.
    #[must_use]
    pub const fn from_unknown(reason: UnknownReason) -> VerdictReason {
        match reason {
            UnknownReason::Missing => VerdictReason::LabelMissing,
            UnknownReason::DescriptorTorn => VerdictReason::LabelDescriptorTorn,
            UnknownReason::Version => VerdictReason::LabelVersion,
            UnknownReason::DescriptorMismatch => VerdictReason::LabelDescriptorMismatch,
            UnknownReason::ObjectMismatch => VerdictReason::LabelObjectMismatch,
            UnknownReason::LabelMismatch => VerdictReason::LabelDataLabelMismatch,
            UnknownReason::PolicyMismatch => VerdictReason::LabelPolicyMismatch,
            UnknownReason::ForeignScope => VerdictReason::LabelForeignScope,
            UnknownReason::StoreUnauthenticated => VerdictReason::LabelStoreUnauthenticated,
            UnknownReason::RankUnresolved => VerdictReason::LabelRankUnresolved,
            UnknownReason::Bound => VerdictReason::LabelBound,
            UnknownReason::Incomplete => VerdictReason::LabelIncomplete,
            UnknownReason::Unaccounted => VerdictReason::LabelUnaccounted,
            UnknownReason::PriorUnrecorded => VerdictReason::LabelPriorUnrecorded,
        }
    }

    /// The evaluator's reason for reaching no verdict.
    #[must_use]
    pub const fn from_undecided(reason: UndecidedReason) -> VerdictReason {
        match reason {
            UndecidedReason::PolicyRevision => VerdictReason::PolicyRevision,
            UndecidedReason::Label(label) => VerdictReason::from_unknown(label),
            UndecidedReason::LabelPending => VerdictReason::LabelPending,
            UndecidedReason::LabelIncomplete => VerdictReason::LabelObservationIncomplete,
            UndecidedReason::AnnotationPending => VerdictReason::AnnotationPending,
            UndecidedReason::AnnotationMismatch => VerdictReason::AnnotationMismatch,
            UndecidedReason::AnnotationOutOfBounds => VerdictReason::AnnotationOutOfBounds,
        }
    }

    /// The evaluator's reason for a deny.
    #[must_use]
    pub const fn from_deny(reason: DenyReason) -> VerdictReason {
        match reason {
            DenyReason::NoContract => VerdictReason::DenyNoContract,
            DenyReason::ArgumentSchema => VerdictReason::DenyArgumentSchema,
            DenyReason::Bound => VerdictReason::DenyCallBound,
            DenyReason::TrustBelow => VerdictReason::DenyTrustBelow,
            DenyReason::AudienceMissing => VerdictReason::DenyAudienceMissing,
            DenyReason::EffectMissing => VerdictReason::DenyEffectMissing,
            DenyReason::EffectExcluded => VerdictReason::DenyEffectExcluded,
            DenyReason::OutboundSecret => VerdictReason::DenyOutboundSecret,
        }
    }

    /// The reason's stable register name: an evaluator reason's own name.
    /// A register name, not console words.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            VerdictReason::LabelMissing => UnknownReason::Missing.name(),
            VerdictReason::LabelDescriptorTorn => UnknownReason::DescriptorTorn.name(),
            VerdictReason::LabelVersion => UnknownReason::Version.name(),
            VerdictReason::LabelDescriptorMismatch => UnknownReason::DescriptorMismatch.name(),
            VerdictReason::LabelObjectMismatch => UnknownReason::ObjectMismatch.name(),
            VerdictReason::LabelDataLabelMismatch => UnknownReason::LabelMismatch.name(),
            VerdictReason::LabelPolicyMismatch => UnknownReason::PolicyMismatch.name(),
            VerdictReason::LabelForeignScope => UnknownReason::ForeignScope.name(),
            VerdictReason::LabelStoreUnauthenticated => UnknownReason::StoreUnauthenticated.name(),
            VerdictReason::LabelRankUnresolved => UnknownReason::RankUnresolved.name(),
            VerdictReason::LabelBound => UnknownReason::Bound.name(),
            VerdictReason::LabelIncomplete => UnknownReason::Incomplete.name(),
            VerdictReason::LabelUnaccounted => UnknownReason::Unaccounted.name(),
            VerdictReason::LabelPriorUnrecorded => UnknownReason::PriorUnrecorded.name(),
            VerdictReason::PolicyRevision => UndecidedReason::PolicyRevision.name(),
            VerdictReason::LabelPending => UndecidedReason::LabelPending.name(),
            VerdictReason::LabelObservationIncomplete => UndecidedReason::LabelIncomplete.name(),
            VerdictReason::AnnotationPending => UndecidedReason::AnnotationPending.name(),
            VerdictReason::AnnotationMismatch => UndecidedReason::AnnotationMismatch.name(),
            VerdictReason::AnnotationOutOfBounds => UndecidedReason::AnnotationOutOfBounds.name(),
            VerdictReason::ToolNotOffered => "tool-not-offered",
            VerdictReason::NotCoveredCitesEarlier => "not-covered-cites-earlier",
            VerdictReason::NotCoveredHostedOffered => "not-covered-hosted-offered",
            VerdictReason::NotCoveredRun => "not-covered-run",
            VerdictReason::DenyNoContract => DenyReason::NoContract.name(),
            VerdictReason::DenyArgumentSchema => DenyReason::ArgumentSchema.name(),
            VerdictReason::DenyCallBound => DenyReason::Bound.name(),
            VerdictReason::DenyTrustBelow => DenyReason::TrustBelow.name(),
            VerdictReason::DenyAudienceMissing => DenyReason::AudienceMissing.name(),
            VerdictReason::DenyEffectMissing => DenyReason::EffectMissing.name(),
            VerdictReason::DenyEffectExcluded => DenyReason::EffectExcluded.name(),
            VerdictReason::DenyOutboundSecret => DenyReason::OutboundSecret.name(),
        }
    }
}

/// What a fact's `reason` says about Redeye's verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasonRead {
    /// Not a Proposed fact: `reason` is the owner's code, never a Redeye
    /// reason.
    Owner(u16),
    /// A Proposed fact that names no reason (code 0).
    None,
    /// A Proposed fact naming a registered reason.
    Named(VerdictReason),
    /// A Proposed fact naming a code this reader's register does not list:
    /// the row reads unknown, with no cause; the batch is not refused.
    Unregistered(u16),
}
