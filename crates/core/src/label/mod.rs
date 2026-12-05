//! Data labels: where a value's content came from, how restricted it is,
//! where it may go, and how it was derived.
//!
//! A [`Label`] has four parts, and [`Label::join`] (the label of a value
//! derived from others) moves every part in the restrictive direction:
//!
//! | part | join |
//! |---|---|
//! | [`InfluenceTags`] | union |
//! | [`Confidentiality`] class | maximum |
//! | [`DisclosureSet`] | intersection |
//! | [`Provenance`] | a new DAG node over the sorted parent roots |
//!
//! So **join never widens anything**: it raises the class, shrinks the
//! disclosure set and unions the tags. Join also cannot add
//! [`InfluenceTags::SUPERVISOR`]: a union produces only tags a parent already
//! had. The first three parts form a lattice (commutative, associative,
//! idempotent, monotone), which `tests/algebra.rs` checks exhaustively over
//! the whole tag and class space; provenance is deliberately not associative
//! (see [`provenance`]).
//!
//! ```
//! use redeye_core::label::{
//!     Confidentiality, DisclosureSet, InfluenceTags, Label, TransformationId,
//! };
//!
//! let task = Label::source(
//!     InfluenceTags(InfluenceTags::SUPERVISOR),
//!     TransformationId([1; 32]),
//!     Confidentiality::Workspace,
//!     DisclosureSet::none(),
//! )?;
//! let page = Label::source(
//!     InfluenceTags(InfluenceTags::REMOTE_DATA),
//!     TransformationId([2; 32]),
//!     Confidentiality::Public,
//!     DisclosureSet::none(),
//! )?;
//! let joined = task.join(&page, TransformationId([3; 32]))?;
//! assert!(joined.is_untrusted());
//! assert_eq!(joined.confidentiality.class, Confidentiality::Workspace);
//! # Ok::<(), redeye_core::label::LabelError>(())
//! ```

pub mod codec;
pub mod confidentiality;
pub mod error;
pub mod influence;
pub mod origin;
pub mod provenance;

pub use confidentiality::{
    Confidentiality, ConfidentialityPolicy, DisclosureSet, DisclosureTarget,
};
pub use error::{LabelError, LabelResult};
pub use influence::InfluenceTags;
pub use origin::{FactKind, ValueOrigin};
pub use provenance::{ProvenanceNode, TransformationId};

use alloc::vec::Vec;

use crate::hash::DigestBytes;

/// A label's provenance, either as the node that built it or as a root it
/// was handed as.
///
/// Both answer [`Provenance::root`], which is all a gate or another join
/// needs; the node is kept when it is there so that a caller can walk what it
/// just made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Provenance {
    /// The node, held because this label was just constructed.
    Node(ProvenanceNode),
    /// The root, because this label came from elsewhere.
    Root(DigestBytes),
}

impl Provenance {
    /// The provenance root either way.
    #[must_use]
    pub fn root(&self) -> DigestBytes {
        match self {
            Provenance::Node(node) => node.root(),
            Provenance::Root(root) => *root,
        }
    }
}

/// A value's label: what join and the gates work on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Label {
    /// Where the content came from.
    pub influence_tags: InfluenceTags,
    /// How it was derived.
    pub provenance: Provenance,
    /// How restricted it is, and where it may go.
    pub confidentiality: ConfidentialityPolicy,
}

impl Label {
    /// A label for a value that came from `transformation` and nothing else.
    ///
    /// # Errors
    ///
    /// Whatever [`ProvenanceNode::source`] and [`InfluenceTags::validate`]
    /// reject.
    pub fn source(
        influence_tags: InfluenceTags,
        transformation: TransformationId,
        class: Confidentiality,
        disclosures: DisclosureSet,
    ) -> LabelResult<Label> {
        influence_tags.validate()?;
        Ok(Label {
            influence_tags,
            provenance: Provenance::Node(ProvenanceNode::source(transformation)?),
            confidentiality: ConfidentialityPolicy { class, disclosures },
        })
    }

    /// The label of a value derived from `self` and `other`.
    ///
    /// Tags union, class takes the maximum, disclosures intersect, and the
    /// provenance node is over both sorted parent roots. Every component
    /// moves in the restrictive direction; nothing here can widen anything.
    ///
    /// # Errors
    ///
    /// Whatever [`ProvenanceNode::join_all`] rejects.
    pub fn join(&self, other: &Label, transformation: TransformationId) -> LabelResult<Label> {
        Label::join_all(&[self, other], transformation)
    }

    /// The label of a value derived from all of `parents` in one step.
    ///
    /// One provenance node over all of them, rather than a chain of binary
    /// joins: a value computed from five inputs at once was derived once, and
    /// the DAG should say so. At any width: tags, class and disclosures over
    /// every parent, and a node's root in stages past one node's bound.
    ///
    /// # Errors
    ///
    /// [`LabelError::Empty`] for no parents, and whatever
    /// [`ProvenanceNode::join_all`] rejects.
    pub fn join_all(parents: &[&Label], transformation: TransformationId) -> LabelResult<Label> {
        let Some((first, rest)) = parents.split_first() else {
            return Err(LabelError::Empty);
        };
        let (influence_tags, confidentiality) = join_lattice(first, rest);
        let roots: Vec<DigestBytes> = parents
            .iter()
            .map(|parent| parent.provenance.root())
            .collect();
        Ok(Label {
            influence_tags,
            provenance: Provenance::Node(ProvenanceNode::join_owned(roots, transformation)?),
            confidentiality,
        })
    }

    /// Whether this value carries influence from outside the clean plane.
    #[must_use]
    pub const fn is_untrusted(&self) -> bool {
        self.influence_tags.is_untrusted()
    }

    /// Whether `target` is in this value's allowed disclosure set.
    #[must_use]
    pub fn discloses_to(&self, target: DisclosureTarget) -> bool {
        self.confidentiality.disclosures.allows(target)
    }
}

/// The tags and confidentiality of a value derived from `first` and each of
/// `rest`, in that order: the tags unioned, the class raised and the
/// destinations intersected, one parent at a time.
fn join_lattice(first: &Label, rest: &[&Label]) -> (InfluenceTags, ConfidentialityPolicy) {
    let mut influence_tags = first.influence_tags;
    let mut confidentiality = first.confidentiality.clone();
    for parent in rest {
        influence_tags = influence_tags.join(parent.influence_tags);
        confidentiality = confidentiality.join(&parent.confidentiality);
    }
    (influence_tags, confidentiality)
}
