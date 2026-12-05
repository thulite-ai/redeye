//! Provenance: the DAG that records how a value was derived.
//!
//! A particular executor, tool image, provider or document is a provenance
//! node, not an unbounded tag. Join unions the tags and constructs a
//! canonical DAG node over sorted parent roots plus the transformation's
//! identity. The root never truncates.
//!
//! # This is the one part of a label that is not a lattice
//!
//! Tags union, the class takes a maximum, the disclosure set intersects:
//! three commutative, associative, idempotent operations. The provenance root
//! is none of those, and **deliberately**:
//!
//! ```text
//! join(join(a, b), c)   node over { root(join(a,b)), root(c) }
//! join(a, join(b, c))   node over { root(a), root(join(b,c)) }
//! ```
//!
//! Different values, because they are different derivations. A root that came
//! out the same would be a root that had forgotten how the value was actually
//! made.
//!
//! So the join laws (commutative, associative, idempotent, monotone) are laws
//! of the **lattice**, and `tests/algebra.rs` checks them there. The
//! non-associativity of provenance is pinned by a test of its own, so that
//! nobody later "fixes" it.
//!
//! Commutativity *is* required and *is* provided: the parents are sorted
//! before the node is built, so joining two labels in either order gives one
//! node.
//!
//! # A join wider than one node is hashed in stages
//!
//! A join's width is how many things went into a value, and for a turn that
//! grows with every tool call, so refusing at the width of a node would limit
//! a turn's length. Past [`PROVENANCE_PARENTS`](labels::PROVENANCE_PARENTS)
//! the same one join keeps every parent and its root is taken in stages,
//! each hashed node still within the bound:
//!
//! ```text
//! the parents, sorted and deduplicated        p0 .. pN-1
//! level 1: a node over each run of 64         stage(T, 1, N)
//! level 2, while more than 64 roots remain    stage(T, 2, N)
//! the top: a node over what is left           stage(T, 0, N)
//! ```
//!
//! - **Nothing drops out.** Every parent is in exactly one node of level 1
//!   and every node's root in exactly one of the next, so the root still
//!   commits to each parent.
//! - **No order is claimed.** The runs are cut from sorted roots, so the
//!   shape is a function of the set alone and the join stays commutative.
//! - **It cannot be mistaken for another join.** A stage's transformation
//!   names the join's own, the level and the join's whole width.
//! - **Up to the bound nothing moves.** A join that fits one node is that
//!   node, byte for byte.

use alloc::vec::Vec;

use super::codec::{Preimage, StructTag, Tagged};
use super::error::{LabelError, LabelResult};
use crate::bounds::labels;
use crate::hash::DigestBytes;

/// What a transformation was: an executor, a tool image, a provider, a
/// document. A digest, opaque here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TransformationId(pub DigestBytes);

/// A node in the provenance DAG.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProvenanceNode {
    parents: Vec<DigestBytes>,
    transformation: TransformationId,
}

impl ProvenanceNode {
    /// A root node: no parents, and the identity of whatever produced the
    /// value.
    ///
    /// # Errors
    ///
    /// [`LabelError::Empty`] for an all-zero transformation. A root with no
    /// parents and no identity would say nothing at all, and every value with
    /// one would share a provenance root.
    pub fn source(transformation: TransformationId) -> LabelResult<ProvenanceNode> {
        if transformation.0 == [0; 32] {
            return Err(LabelError::Empty);
        }
        Ok(ProvenanceNode {
            parents: Vec::new(),
            transformation,
        })
    }

    /// A node over `parents`, sorted: one node, which is to say one that
    /// fits. For a value derived from any number of inputs at once, use
    /// [`ProvenanceNode::join_all`].
    ///
    /// # Errors
    ///
    /// [`LabelError::Bound`] past
    /// [`PROVENANCE_PARENTS`](labels::PROVENANCE_PARENTS);
    /// [`LabelError::Empty`] for no parents (use [`ProvenanceNode::source`])
    /// or an all-zero transformation.
    pub fn derived(
        parents: &[DigestBytes],
        transformation: TransformationId,
    ) -> LabelResult<ProvenanceNode> {
        let node = ProvenanceNode::join_all(parents, transformation)?;
        if node.parents.len() > labels::PROVENANCE_PARENTS as usize {
            return Err(LabelError::Bound);
        }
        Ok(node)
    }

    /// The parent roots, sorted: every one, at any width.
    #[must_use]
    pub fn parents(&self) -> &[DigestBytes] {
        &self.parents
    }

    /// What transformed them.
    #[must_use]
    pub const fn transformation(&self) -> TransformationId {
        self.transformation
    }

    /// This node's root. Past
    /// [`PROVENANCE_PARENTS`](labels::PROVENANCE_PARENTS) parents, the root
    /// of the last of its [stages](ProvenanceNode::stages).
    #[must_use]
    pub fn root(&self) -> DigestBytes {
        self.climb(&mut |_, _| ())
    }

    /// Every node this one's root is hashed through, level by level and each
    /// within the bound. The last is the top, whose root is this node's; a
    /// node that fits is its own only stage.
    #[must_use]
    pub fn stages(&self) -> Vec<ProvenanceNode> {
        let mut stages = Vec::new();
        self.climb(&mut |parents, transformation| {
            stages.push(ProvenanceNode {
                parents: parents.to_vec(),
                transformation,
            });
        });
        stages
    }

    /// Hash this node up to its root, handing `each` every node on the way.
    fn climb(&self, each: &mut dyn FnMut(&[DigestBytes], TransformationId)) -> DigestBytes {
        let bound = labels::PROVENANCE_PARENTS as usize;
        if self.parents.len() <= bound {
            each(&self.parents, self.transformation);
            return node_root(&self.parents, &self.transformation);
        }
        let width = u64::try_from(self.parents.len()).unwrap_or(u64::MAX);
        // Level 1 reads the parents where they are; each level above reads
        // the roots of the one below.
        let mut roots = stage_level(&self.parents, &self.transformation, 1, width, each);
        let mut level: u32 = 2;
        while roots.len() > bound {
            roots = stage_level(&roots, &self.transformation, level, width, each);
            level = level.saturating_add(1);
        }
        let top = stage_transformation(&self.transformation, 0, width);
        each(&roots, top);
        node_root(&roots, &top)
    }

    /// The node for a value derived from all of `parents` in one step, at any
    /// width: one node that holds them all, its root in stages past
    /// [`PROVENANCE_PARENTS`](labels::PROVENANCE_PARENTS).
    ///
    /// # Errors
    ///
    /// [`LabelError::Empty`] for no parents, or an all-zero transformation.
    pub fn join_all(
        parents: &[DigestBytes],
        transformation: TransformationId,
    ) -> LabelResult<ProvenanceNode> {
        ProvenanceNode::join_owned(parents.to_vec(), transformation)
    }

    /// [`ProvenanceNode::join_all`] over parents the caller already owns, so
    /// that they are sorted where they are rather than copied first.
    pub(crate) fn join_owned(
        parents: Vec<DigestBytes>,
        transformation: TransformationId,
    ) -> LabelResult<ProvenanceNode> {
        if parents.is_empty() || transformation.0 == [0; 32] {
            return Err(LabelError::Empty);
        }
        Ok(ProvenanceNode::over(parents, transformation))
    }

    /// The node over `parents`, sorted and deduplicated.
    fn over(mut parents: Vec<DigestBytes>, transformation: TransformationId) -> ProvenanceNode {
        // Parents already strictly ascending are already a sorted set.
        if !parents.is_sorted_by(|below, above| below < above) {
            parents.sort_unstable();
            parents.dedup();
        }
        ProvenanceNode {
            parents,
            transformation,
        }
    }
}

/// One level of a wide join's stages: a node over each run of
/// [`PROVENANCE_PARENTS`](labels::PROVENANCE_PARENTS) of `below`, handed to
/// `each`, and their roots, sorted.
fn stage_level(
    below: &[DigestBytes],
    joined: &TransformationId,
    level: u32,
    width: u64,
    each: &mut dyn FnMut(&[DigestBytes], TransformationId),
) -> Vec<DigestBytes> {
    let bound = labels::PROVENANCE_PARENTS as usize;
    let transformation = stage_transformation(joined, level, width);
    let mut next = Vec::with_capacity(below.len().div_ceil(bound));
    for run in below.chunks(bound) {
        each(run, transformation);
        next.push(node_root(run, &transformation));
    }
    // A node's parents are sorted, a stage's as any other's.
    next.sort_unstable();
    next
}

/// The root of one node over `parents`, already sorted.
fn node_root(parents: &[DigestBytes], transformation: &TransformationId) -> DigestBytes {
    // The count, 32 bytes a parent, and the transformation's 32.
    let count = u32::try_from(parents.len()).unwrap_or(u32::MAX);
    let body = parents.as_flattened().len().saturating_add(4 + 32);
    let mut out = Tagged::new(StructTag::ProvenanceNode, body);
    out.put(&count.to_le_bytes())
        .put(parents.as_flattened())
        .put(&transformation.0);
    out.finish()
}

// Each level of a join is shorter than the one below only if a node takes two.
const _: () = assert!(labels::PROVENANCE_PARENTS >= 2);

/// What opens a stage's transformation.
const STAGE_DOMAIN: &[u8; 16] = b"provenance-stage";
/// A stage's transformation's preimage: the domain, its level, the join's
/// width and the join's own transformation.
const STAGE_PREIMAGE_BYTES: usize = STAGE_DOMAIN.len() + 4 + 8 + 32;
// It is digested under the node's own tag, so it must never be a node's
// preimage: a count, 32 bytes a parent and a transformation.
const _: () = assert!(!(STAGE_PREIMAGE_BYTES - 36).is_multiple_of(32));

/// The transformation of the stages of a join of `width` parents under
/// `joined`, at `level`: from 1 going up, and 0 for the top.
fn stage_transformation(joined: &TransformationId, level: u32, width: u64) -> TransformationId {
    let mut out = Preimage::<{ 1 + STAGE_PREIMAGE_BYTES }>::new(StructTag::ProvenanceNode);
    out.fixed(STAGE_DOMAIN)
        .u32(level)
        .u64(width)
        .fixed(&joined.0);
    TransformationId(out.digest())
}
