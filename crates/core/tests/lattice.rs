//! The label join laws, and the one component that deliberately breaks them.
//!
//! A label has four components and only three of them form a lattice:
//!
//! | component | operation | commutative | associative | idempotent |
//! | --- | --- | --- | --- | --- |
//! | influence tags | union | yes | yes | yes |
//! | confidentiality class | maximum | yes | yes | yes |
//! | disclosure set | intersection | yes | yes | yes |
//! | provenance root | DAG node | **yes** | **no** | **no** |
//!
//! The last row is not a defect. A provenance node records *this*
//! derivation: `join(join(a,b),c)` really did happen in two steps and
//! `join(a,join(b,c))` really did happen in two different ones. A root that
//! came out the same would be a root that had forgotten. Commutativity
//! survives because the parents are sorted.
//!
//! So the lattice laws are checked per component, exhaustively (the domains
//! are small enough that "exhaustively" is the whole domain), and the
//! non-associativity of provenance is pinned by a test of its own, so that
//! nobody later mistakes it for a bug and flattens the DAG.

// A test reports by panicking - that is what the harness is for.
#![allow(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unwrap_used
)]

mod common;

use common::{label, root, set_of, target};
use redeye_core::label::{
    Confidentiality, ConfidentialityPolicy, DisclosureSet, DisclosureTarget, InfluenceTags, Label,
    LabelError, Provenance, ProvenanceNode, TransformationId,
};

/// Every legal influence tag set: seven bits, and never empty.
fn all_tag_sets() -> Vec<InfluenceTags> {
    (1_u8..128).map(InfluenceTags).collect()
}

/// Every subset of the four-destination universe.
fn all_disclosure_sets() -> Vec<DisclosureSet> {
    (0_u8..16).map(set_of).collect()
}

// --------------------------------------------------------------- tags

/// Union is a semilattice: commutative, associative, idempotent — exhaustively.
#[test]
fn influence_union_is_a_semilattice() {
    let sets = all_tag_sets();
    for a in &sets {
        assert_eq!(a.join(*a), *a, "idempotent at {a}");
        for b in &sets {
            assert_eq!(a.join(*b), b.join(*a), "commutative at {a} and {b}");
            for c in &sets {
                assert_eq!(
                    a.join(*b).join(*c),
                    a.join(b.join(*c)),
                    "associative at {a} {b} {c}"
                );
            }
        }
    }
}

/// Union only ever adds: a joined value carries every tag both parents had.
#[test]
fn influence_union_is_monotone() {
    for a in all_tag_sets() {
        for b in all_tag_sets() {
            let joined = a.join(b);
            assert!(a.subset_of(joined), "{a} lost tags joining {b}");
            assert!(b.subset_of(joined), "{b} lost tags joining {a}");
        }
    }
}

/// Join cannot manufacture supervisor influence.
///
/// It is a consequence of union (a union produces only tags a parent had),
/// but it is the consequence everything else rests on, so it is checked rather
/// than argued.
#[test]
fn join_never_introduces_supervisor_influence() {
    for a in all_tag_sets() {
        for b in all_tag_sets() {
            let joined = a.join(b);
            if !a.has(InfluenceTags::SUPERVISOR) && !b.has(InfluenceTags::SUPERVISOR) {
                assert!(
                    !joined.has(InfluenceTags::SUPERVISOR),
                    "{a} joined {b} became supervisor influence"
                );
            }
        }
    }
}

/// Untrusted influence is absorbing: joining anything to an untrusted value
/// leaves it untrusted.
#[test]
fn untrusted_influence_never_washes_out() {
    for a in all_tag_sets() {
        for b in all_tag_sets() {
            if a.is_untrusted() || b.is_untrusted() {
                assert!(a.join(b).is_untrusted(), "{a} joined {b} became clean");
            }
        }
    }
}

/// `Derived` carries no trust of its own.
///
/// A value derived from clean inputs stays clean; the untrusted tag its parents
/// carried is what makes a derivation untrusted, and the union already carries
/// that.
#[test]
fn derived_is_neither_clean_nor_untrusted() {
    let clean = InfluenceTags(InfluenceTags::SUPERVISOR | InfluenceTags::DERIVED);
    assert!(!clean.is_untrusted());

    let dirty = InfluenceTags(
        InfluenceTags::SUPERVISOR | InfluenceTags::DERIVED | InfluenceTags::LOCAL_DATA,
    );
    assert!(dirty.is_untrusted());

    assert!(!InfluenceTags(InfluenceTags::DERIVED).is_untrusted());
    // And every tag is accounted for: clean, untrusted, or Derived.
    assert_eq!(
        InfluenceTags::CLEAN | InfluenceTags::UNTRUSTED | InfluenceTags::DERIVED,
        InfluenceTags::ALL
    );
    assert_eq!(InfluenceTags::CLEAN & InfluenceTags::UNTRUSTED, 0);
}

/// An empty or unknown tag set is not a label.
#[test]
fn tag_sets_are_validated() {
    assert_eq!(InfluenceTags::NONE.validate(), Err(LabelError::Empty));
    assert_eq!(InfluenceTags(1 << 7).validate(), Err(LabelError::Reserved));
    assert!(InfluenceTags(InfluenceTags::ALL).validate().is_ok());
}

// --------------------------------------------------------------- class

/// The class join is a maximum: a semilattice, exhaustively over all four.
#[test]
fn confidentiality_join_is_a_semilattice() {
    for a in Confidentiality::ALL {
        assert_eq!(a.join(a), a);
        for b in Confidentiality::ALL {
            assert_eq!(a.join(b), b.join(a));
            assert!(a.join(b).at_least(a));
            assert!(a.join(b).at_least(b));
            for c in Confidentiality::ALL {
                assert_eq!(a.join(b).join(c), a.join(b.join(c)));
            }
        }
    }
}

/// The order is the declaration order, and `Public` is the bottom.
#[test]
fn the_class_order_is_public_to_secret() {
    assert!(Confidentiality::Secret.at_least(Confidentiality::Restricted));
    assert!(Confidentiality::Restricted.at_least(Confidentiality::Workspace));
    assert!(Confidentiality::Workspace.at_least(Confidentiality::Public));
    assert!(!Confidentiality::Public.at_least(Confidentiality::Workspace));
    for class in Confidentiality::ALL {
        assert_eq!(Confidentiality::from_number(class.number()), Some(class));
    }
    assert_eq!(Confidentiality::from_number(0), None);
    assert_eq!(Confidentiality::from_number(5), None);
}

// --------------------------------------------------------------- disclosures

/// Intersection is a semilattice, exhaustively over every subset of four.
#[test]
fn disclosure_intersection_is_a_semilattice() {
    let sets = all_disclosure_sets();
    for a in &sets {
        assert_eq!(a.join(a), *a, "idempotent");
        for b in &sets {
            assert_eq!(a.join(b), b.join(a), "commutative");
            for c in &sets {
                assert_eq!(a.join(b).join(c), a.join(&b.join(c)), "associative");
            }
        }
    }
}

/// Intersection only ever removes: a joined value reaches no destination that
/// either parent forbade.
#[test]
fn disclosure_intersection_is_monotone() {
    let sets = all_disclosure_sets();
    for a in &sets {
        for b in &sets {
            let joined = a.join(b);
            assert!(joined.subset_of(a), "the join reached past a parent");
            assert!(joined.subset_of(b), "the join reached past a parent");
        }
    }
}

/// An empty intersection means no external disclosure: a value, not an
/// error.
#[test]
fn an_empty_intersection_is_a_value() {
    let only_a = set_of(0b0001);
    let only_b = set_of(0b0010);
    let joined = only_a.join(&only_b);
    assert!(joined.is_empty());
    assert!(!joined.allows(target(common::UNIVERSE[0])));
    // And its root is a real root, distinct from every non-empty set's.
    assert_ne!(joined.root(), only_a.root());
}

/// A set is sorted and deduplicated, so its root is the set's and not the list's.
#[test]
fn a_disclosure_set_root_is_order_independent() {
    let forward = DisclosureSet::new(&[target(0xD0), target(0xD1), target(0xD2)]).expect("a set");
    let backward = DisclosureSet::new(&[target(0xD2), target(0xD0), target(0xD1)]).expect("a set");
    let with_repeat = DisclosureSet::new(&[target(0xD0), target(0xD0), target(0xD1), target(0xD2)])
        .expect("a set");
    assert_eq!(forward.root(), backward.root());
    assert_eq!(forward.root(), with_repeat.root());
    assert_eq!(forward.len(), 3);
}

/// Every order a list of targets can come in gives the one sorted set: already
/// a set, reversed, and each with repeats, at every length up to the bound.
#[test]
fn a_disclosure_set_is_sorted_from_any_order() {
    let bound = redeye_core::bounds::labels::DISCLOSURE_TARGETS as usize;
    for n in 1..=bound {
        let ascending: Vec<DisclosureTarget> = (0..n)
            .map(|i| target(u8::try_from(i).expect("a seed")))
            .collect();
        let want = DisclosureSet::new(&ascending).expect("a set");
        assert_eq!(want.as_slice(), &ascending[..], "{n} already a set");
        let descending: Vec<DisclosureTarget> = ascending.iter().rev().copied().collect();
        let doubled: Vec<DisclosureTarget> = ascending.iter().flat_map(|t| [*t, *t]).collect();
        let doubled_down: Vec<DisclosureTarget> = doubled.iter().rev().copied().collect();
        for list in [descending, doubled, doubled_down] {
            let got = DisclosureSet::new(&list).expect("a set");
            assert_eq!(got.as_slice(), &ascending[..], "{n} from {list:?}");
            assert_eq!(got.root(), want.root());
        }
    }
}

/// The bound is on the set, not the list: one past it is refused in any order,
/// and a list past it that repeats down to the bound is a set.
#[test]
fn a_disclosure_set_is_bounded_after_deduplication() {
    let bound = redeye_core::bounds::labels::DISCLOSURE_TARGETS as usize;
    let over: Vec<DisclosureTarget> = (0..=bound)
        .map(|i| target(u8::try_from(i).expect("a seed")))
        .collect();
    let reversed: Vec<DisclosureTarget> = over.iter().rev().copied().collect();
    assert_eq!(DisclosureSet::new(&over), Err(LabelError::Bound));
    assert_eq!(DisclosureSet::new(&reversed), Err(LabelError::Bound));
    let mut repeats = over[..bound].to_vec();
    repeats.push(over[bound - 1]);
    assert_eq!(DisclosureSet::new(&repeats).expect("a set").len(), bound);
    let one = vec![target(7); 4 * bound];
    assert_eq!(DisclosureSet::new(&one).expect("a set").len(), 1);
}

// --------------------------------------------------------------- provenance

/// Provenance is commutative: the parents are sorted before the node is built.
#[test]
fn a_provenance_node_is_order_independent() {
    let transformation = TransformationId(root(0x99));
    let forward =
        ProvenanceNode::derived(&[root(1), root(2), root(3)], transformation).expect("a node");
    let backward =
        ProvenanceNode::derived(&[root(3), root(1), root(2)], transformation).expect("a node");
    assert_eq!(forward.root(), backward.root());
    assert_eq!(forward.parents(), backward.parents());
}

/// Every order the parents of a join can come in gives the one sorted node:
/// already sorted, reversed, and each with repeats, one node and wider.
#[test]
fn a_provenance_node_is_sorted_from_any_order() {
    let transformation = TransformationId(root(0x99));
    for n in [1, 2, 3, 64, 65, 130] {
        let ascending: Vec<[u8; 32]> = (0..n)
            .map(|i: usize| {
                let mut digest = [0_u8; 32];
                digest[..8].copy_from_slice(&(i as u64).to_be_bytes());
                digest
            })
            .collect();
        let want = ProvenanceNode::join_all(&ascending, transformation).expect("a node");
        assert_eq!(want.parents(), &ascending[..], "{n} already sorted");
        let descending: Vec<[u8; 32]> = ascending.iter().rev().copied().collect();
        let doubled: Vec<[u8; 32]> = ascending.iter().flat_map(|d| [*d, *d]).collect();
        let doubled_down: Vec<[u8; 32]> = doubled.iter().rev().copied().collect();
        for list in [descending, doubled, doubled_down] {
            let got = ProvenanceNode::join_all(&list, transformation).expect("a node");
            assert_eq!(got.parents(), &ascending[..], "{n} parents");
            assert_eq!(got.root(), want.root(), "{n} parents");
        }
    }
}

/// Provenance is **not** associative, and that is the design.
///
/// If this test ever fails because somebody made it associative, the DAG has
/// stopped recording how the value was derived, which is the one thing it
/// must not do: the root never truncates.
#[test]
fn provenance_is_deliberately_not_associative() {
    let t = TransformationId(root(0x99));
    let (a, b, c) = (
        label(InfluenceTags::SYSTEM, Confidentiality::Public, 0b1111, 0x11),
        label(InfluenceTags::SYSTEM, Confidentiality::Public, 0b1111, 0x22),
        label(InfluenceTags::SYSTEM, Confidentiality::Public, 0b1111, 0x33),
    );

    let left = a.join(&b, t).expect("a join").join(&c, t).expect("a join");
    let right = a.join(&b.join(&c, t).expect("a join"), t).expect("a join");

    // The lattice components agree, because they are a lattice.
    assert_eq!(left.influence_tags, right.influence_tags);
    assert_eq!(left.confidentiality, right.confidentiality);
    // The derivation does not, because they are different derivations.
    assert_ne!(left.provenance.root(), right.provenance.root());

    // And the one-step join over all three is a third value again: it records a
    // derivation that happened once.
    let flat = Label::join_all(&[&a, &b, &c], t).expect("a join");
    assert_ne!(flat.provenance.root(), left.provenance.root());
    assert_ne!(flat.provenance.root(), right.provenance.root());
    assert_eq!(flat.influence_tags, left.influence_tags);
}

/// Joining a value with itself is a derivation too.
#[test]
fn provenance_is_not_idempotent_either() {
    let t = TransformationId(root(0x99));
    let a = label(InfluenceTags::SYSTEM, Confidentiality::Public, 0b1111, 0x11);
    let twice = a.join(&a, t).expect("a join");
    assert_eq!(twice.influence_tags, a.influence_tags);
    assert_ne!(twice.provenance.root(), a.provenance.root());
    // The parents deduplicate, so the node is over one root rather than two.
    match &twice.provenance {
        Provenance::Node(node) => assert_eq!(node.parents().len(), 1),
        Provenance::Root(_) => panic!("a fresh join holds its node"),
    }
}

/// A node needs an identity, and a derived node needs parents.
#[test]
fn provenance_nodes_are_validated() {
    let zero = TransformationId([0; 32]);
    assert_eq!(ProvenanceNode::source(zero), Err(LabelError::Empty));
    assert_eq!(
        ProvenanceNode::derived(&[], TransformationId(root(1))),
        Err(LabelError::Empty)
    );
    let many: Vec<[u8; 32]> = (0..65).map(root).collect();
    assert_eq!(
        ProvenanceNode::derived(&many, TransformationId(root(1))),
        Err(LabelError::Bound)
    );
}

// --------------------------------------------------------------- the label

/// Join never widens anything, over the whole product.
#[test]
fn joining_labels_never_widens() {
    let t = TransformationId(root(0x99));
    for tags in [InfluenceTags::SYSTEM, InfluenceTags::REMOTE_DATA] {
        for class_a in Confidentiality::ALL {
            for class_b in Confidentiality::ALL {
                for mask_a in 0_u8..16 {
                    for mask_b in 0_u8..16 {
                        let a = label(tags, class_a, mask_a, 0x11);
                        let b = label(tags, class_b, mask_b, 0x22);
                        let joined = a.join(&b, t).expect("a join");
                        assert!(
                            joined.confidentiality.no_wider_than(&a.confidentiality),
                            "the join widened past a parent"
                        );
                        assert!(
                            joined.confidentiality.no_wider_than(&b.confidentiality),
                            "the join widened past a parent"
                        );
                    }
                }
            }
        }
    }
}

/// `no_wider_than` is the partial order a holder of two policy roots needs:
/// narrower in class and set, in either, or in neither, and distinct roots.
#[test]
fn a_confidentiality_policy_is_a_partial_order_with_distinct_roots() {
    let parent = ConfidentialityPolicy {
        class: Confidentiality::Workspace,
        disclosures: set_of(0b0111),
    };

    // Narrower in both components, in either, or in neither.
    let narrower = ConfidentialityPolicy {
        class: Confidentiality::Restricted,
        disclosures: set_of(0b0011),
    };
    let same = parent.clone();
    let wider_class = ConfidentialityPolicy {
        class: Confidentiality::Public,
        disclosures: set_of(0b0011),
    };
    let wider_set = ConfidentialityPolicy {
        class: Confidentiality::Restricted,
        disclosures: set_of(0b1111),
    };

    assert!(narrower.no_wider_than(&parent));
    assert!(same.no_wider_than(&parent));
    assert!(!wider_class.no_wider_than(&parent));
    assert!(!wider_set.no_wider_than(&parent));

    // The roots are distinct.
    let roots = [
        parent.root(),
        narrower.root(),
        wider_class.root(),
        wider_set.root(),
    ];
    assert_eq!(roots[0], same.root());
    for (index, root) in roots.iter().enumerate() {
        for (other, elsewhere) in roots.iter().enumerate() {
            if index != other {
                assert_ne!(root, elsewhere, "two policies share a root");
            }
        }
    }

    // And the relation is a partial order: reflexive, antisymmetric, transitive
    // over the whole product.
    let policies: Vec<ConfidentialityPolicy> = Confidentiality::ALL
        .into_iter()
        .flat_map(|class| {
            (0_u8..16).map(move |mask| ConfidentialityPolicy {
                class,
                disclosures: set_of(mask),
            })
        })
        .collect();
    for a in &policies {
        assert!(a.no_wider_than(a));
        for b in &policies {
            if a.no_wider_than(b) && b.no_wider_than(a) {
                assert_eq!(a, b);
            }
            if !a.no_wider_than(b) {
                continue;
            }
            for c in &policies {
                if b.no_wider_than(c) {
                    assert!(a.no_wider_than(c), "transitivity");
                }
            }
        }
    }
}

/// The join of two policies is no wider than either — the dimension and the
/// lattice agree.
#[test]
fn the_policy_join_agrees_with_the_dimension() {
    for class_a in Confidentiality::ALL {
        for class_b in Confidentiality::ALL {
            for mask_a in 0_u8..16 {
                for mask_b in 0_u8..16 {
                    let a = ConfidentialityPolicy {
                        class: class_a,
                        disclosures: set_of(mask_a),
                    };
                    let b = ConfidentialityPolicy {
                        class: class_b,
                        disclosures: set_of(mask_b),
                    };
                    let joined = a.join(&b);
                    assert!(joined.no_wider_than(&a));
                    assert!(joined.no_wider_than(&b));
                }
            }
        }
    }
}
