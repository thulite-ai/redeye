//! Confidentiality: how restricted a value is, and where it may go.
//!
//! Join takes the more restrictive class and **intersects** the allowed
//! destination sets; an empty intersection means no external disclosure.
//!
//! Two halves that move in opposite directions and mean the same thing. The
//! class only ever rises under join; the set only ever shrinks. Both are the
//! monotone direction, and nothing in this crate reverses either.
//!
//! # Why an empty set is a value and not an error
//!
//! A value joined from two sources with nothing in common is not malformed;
//! it is a value that may stay inside. Making that an error would push
//! callers into avoiding the join.

use alloc::vec::Vec;

use super::codec::{Preimage, StructTag, Tagged};
use super::error::{LabelError, LabelResult};
use crate::bounds::labels;
use crate::hash::DigestBytes;

/// How restricted a value is.
///
/// Ordered, with `Public` least restrictive. The order is what makes join a
/// maximum, and `PartialOrd` is derived from the declaration order rather than
/// written by hand so the two cannot disagree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Confidentiality {
    /// May leave the machine.
    Public = 1,
    /// Stays inside one workspace.
    Workspace = 2,
    /// Named holders only.
    Restricted = 3,
    /// Key material and equivalents: a reusable credential never leaves.
    Secret = 4,
}

impl Confidentiality {
    /// Every class, least restrictive first.
    pub const ALL: [Confidentiality; 4] = [
        Confidentiality::Public,
        Confidentiality::Workspace,
        Confidentiality::Restricted,
        Confidentiality::Secret,
    ];

    /// The class number. Zero is reserved.
    #[must_use]
    pub const fn number(self) -> u8 {
        self as u8
    }

    /// The class for a number, or `None` if this build does not know it.
    #[must_use]
    pub const fn from_number(number: u8) -> Option<Confidentiality> {
        match number {
            1 => Some(Confidentiality::Public),
            2 => Some(Confidentiality::Workspace),
            3 => Some(Confidentiality::Restricted),
            4 => Some(Confidentiality::Secret),
            _ => None,
        }
    }

    /// The more restrictive of the two.
    #[must_use]
    pub const fn join(self, other: Confidentiality) -> Confidentiality {
        if (self as u8) >= (other as u8) {
            self
        } else {
            other
        }
    }

    /// Whether `self` is no less restrictive than `other`.
    #[must_use]
    pub const fn at_least(self, other: Confidentiality) -> bool {
        (self as u8) >= (other as u8)
    }

    /// Its name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Confidentiality::Public => "Public",
            Confidentiality::Workspace => "Workspace",
            Confidentiality::Restricted => "Restricted",
            Confidentiality::Secret => "Secret",
        }
    }
}

impl core::fmt::Display for Confidentiality {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}

/// A backend or destination a value may be disclosed to.
///
/// A digest, and opaque here on purpose: what an exact origin *is* belongs to
/// whoever names destinations; the lattice only compares them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DisclosureTarget(pub DigestBytes);

/// The set of destinations a value may reach.
///
/// Sorted and deduplicated, so two callers who listed the same destinations in
/// different orders produce the same set and the same root. A set whose root
/// depended on insertion order would make the order part of the label.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DisclosureSet(Vec<DisclosureTarget>);

impl DisclosureSet {
    /// The empty set: no external disclosure.
    #[must_use]
    pub fn none() -> DisclosureSet {
        DisclosureSet(Vec::new())
    }

    /// Take `targets` as a set.
    ///
    /// # Errors
    ///
    /// [`LabelError::Bound`] past
    /// [`DISCLOSURE_TARGETS`](labels::DISCLOSURE_TARGETS).
    pub fn new(targets: &[DisclosureTarget]) -> LabelResult<DisclosureSet> {
        let mut sorted = targets.to_vec();
        // Targets already strictly ascending are already a set: sorting and
        // deduplicating them would change nothing.
        if !sorted.is_sorted_by(|below, above| below < above) {
            sorted.sort_unstable();
            sorted.dedup();
        }
        if sorted.len() > labels::DISCLOSURE_TARGETS as usize {
            return Err(LabelError::Bound);
        }
        Ok(DisclosureSet(sorted))
    }

    /// The targets, sorted.
    #[must_use]
    pub fn as_slice(&self) -> &[DisclosureTarget] {
        &self.0
    }

    /// How many targets.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether no disclosure is allowed at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether `target` is allowed.
    #[must_use]
    pub fn allows(&self, target: DisclosureTarget) -> bool {
        self.0.iter().any(|held| held.0 == target.0)
    }

    /// The intersection: where a value joined from both may go.
    ///
    /// `self`'s targets that `other` allows, in `self`'s order.
    #[must_use]
    pub fn join(&self, other: &DisclosureSet) -> DisclosureSet {
        DisclosureSet(
            self.0
                .iter()
                .copied()
                .filter(|target| other.allows(*target))
                .collect(),
        )
    }

    /// Whether every target in `self` is in `other`.
    #[must_use]
    pub fn subset_of(&self, other: &DisclosureSet) -> bool {
        self.0.iter().all(|target| other.allows(*target))
    }

    /// The set's root digest.
    #[must_use]
    pub fn root(&self) -> DigestBytes {
        // The count, then each target: 4 bytes and 32 a target, the targets
        // handed over a run at a time rather than one write each.
        const RUN: usize = 16;
        let count = u32::try_from(self.0.len()).unwrap_or(u32::MAX);
        let body = self.0.len().saturating_mul(32).saturating_add(4);
        let mut out = Tagged::new(StructTag::DisclosureSet, body);
        out.put(&count.to_le_bytes());
        for run in self.0.chunks(RUN) {
            let mut bytes = [[0_u8; 32]; RUN];
            for (slot, target) in bytes.iter_mut().zip(run) {
                *slot = target.0;
            }
            out.put(bytes.get(..run.len()).unwrap_or(&[]).as_flattened());
        }
        out.finish()
    }
}

/// The confidentiality half of a label: a class and the destinations it may
/// reach.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfidentialityPolicy {
    /// How restricted.
    pub class: Confidentiality,
    /// Where it may go.
    pub disclosures: DisclosureSet,
}

impl ConfidentialityPolicy {
    /// The policy's root digest: its class and its set's root.
    #[must_use]
    pub fn root(&self) -> DigestBytes {
        let mut out = Preimage::<{ 1 + 1 + 32 }>::new(StructTag::ConfidentialityPolicy);
        out.u8(self.class.number()).fixed(&self.disclosures.root());
        out.digest()
    }

    /// Whether `self` discloses no more than `parent`: a ceiling no less
    /// restrictive, over a subset of destinations.
    #[must_use]
    pub fn no_wider_than(&self, parent: &ConfidentialityPolicy) -> bool {
        self.class.at_least(parent.class) && self.disclosures.subset_of(&parent.disclosures)
    }

    /// The join: more restrictive class, intersected destinations.
    #[must_use]
    pub fn join(&self, other: &ConfidentialityPolicy) -> ConfidentialityPolicy {
        ConfidentialityPolicy {
            class: self.class.join(other.class),
            disclosures: self.disclosures.join(&other.disclosures),
        }
    }
}
