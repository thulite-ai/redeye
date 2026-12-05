//! Admissible facts, and how a value reached a parameter.
//!
//! A value may influence the clean control plane only if its schema is
//! constrained and its linguistic content cannot act as an instruction.
//! Admissible values are booleans, bounded integers, enums, fixed digests,
//! object ids, schema ids, and opaque handles. **Filenames, paths, Git refs,
//! package names, identifiers, and arbitrary tokens are not clean merely
//! because their characters are restricted**: the danger is not what
//! characters are in a value, it is that the value *names something*, and a
//! name carries meaning a planner can act on. So [`FactKind`] is a closed
//! list of seven, and there is deliberately no variant for "a short string
//! that matched a regex".
//!
//! # Origin is not the same question as influence
//!
//! [`InfluenceTags`](super::InfluenceTags) says where a value's *content*
//! came from. [`ValueOrigin`] says how it reached this parameter: as a
//! constant fixed in the accepted plan, as the output of a human transition,
//! as an admissible fact, or as ordinary data. A plan constant is a plan
//! constant even if a human typed it from a README, and a tool result that a
//! person approved is a human transition.

/// A value shape admitted into the clean control plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum FactKind {
    /// True or false.
    Boolean = 1,
    /// An integer inside a schema-declared range.
    BoundedInteger = 2,
    /// One of a schema-declared set.
    Enum = 3,
    /// A fixed-width digest.
    Digest = 4,
    /// An object identity.
    ObjectId = 5,
    /// A schema identity.
    SchemaId = 6,
    /// A handle whose bits mean nothing outside the holder.
    OpaqueHandle = 7,
}

impl FactKind {
    /// Every admitted kind.
    pub const ALL: [FactKind; 7] = [
        FactKind::Boolean,
        FactKind::BoundedInteger,
        FactKind::Enum,
        FactKind::Digest,
        FactKind::ObjectId,
        FactKind::SchemaId,
        FactKind::OpaqueHandle,
    ];

    /// The kind's number. Zero is reserved.
    #[must_use]
    pub const fn number(self) -> u8 {
        self as u8
    }

    /// The kind for a number, or `None` if this build does not know it: a
    /// value whose kind this build does not recognise is not admissible.
    #[must_use]
    pub const fn from_number(number: u8) -> Option<FactKind> {
        match number {
            1 => Some(FactKind::Boolean),
            2 => Some(FactKind::BoundedInteger),
            3 => Some(FactKind::Enum),
            4 => Some(FactKind::Digest),
            5 => Some(FactKind::ObjectId),
            6 => Some(FactKind::SchemaId),
            7 => Some(FactKind::OpaqueHandle),
            _ => None,
        }
    }

    /// Its name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            FactKind::Boolean => "Boolean",
            FactKind::BoundedInteger => "BoundedInteger",
            FactKind::Enum => "Enum",
            FactKind::Digest => "Digest",
            FactKind::ObjectId => "ObjectId",
            FactKind::SchemaId => "SchemaId",
            FactKind::OpaqueHandle => "OpaqueHandle",
        }
    }
}

impl core::fmt::Display for FactKind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}

/// How a value reached this parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ValueOrigin {
    /// Fixed in the accepted plan. The plan was validated before anything
    /// ran, so a constant in it has already crossed every gate.
    PlanConstant,
    /// The output of an explicit human transition: an approval, an
    /// endorsement, a decision the user made in a UI.
    HumanTransition,
    /// An admissible fact, and whether it selects within a frozen set. An
    /// admissible fact may choose among resources already frozen only for a
    /// destination whose full set was validated; it never fills an
    /// authority or control parameter.
    AdmissibleFact {
        /// The admitted shape.
        kind: FactKind,
        /// Whether the value selects inside a set the plan already validated.
        within_frozen_set: bool,
    },
    /// Everything else: repository prose, a path, a test log, a model output.
    Data,
}

impl ValueOrigin {
    /// Whether this origin is accepted for an authority or control
    /// parameter: a plan constant or a human transition, and an admissible
    /// fact is not one of them.
    #[must_use]
    pub const fn is_privileged_source(self) -> bool {
        matches!(
            self,
            ValueOrigin::PlanConstant | ValueOrigin::HumanTransition
        )
    }

    /// Whether this origin fixes the value before anything ran.
    #[must_use]
    pub const fn is_fixed_in_plan(self) -> bool {
        matches!(self, ValueOrigin::PlanConstant)
    }
}
