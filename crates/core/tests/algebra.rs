//! The flow algebra's laws, exhaustively over a finite space: the facet's
//! join is commutative, associative and idempotent and restricts both
//! parents; the state join absorbs toward the worse state; an absent label
//! is unknown, never public; the existing label's rules are kept exactly.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    reason = "a test reports by panicking - that is what the harness is for"
)]

use std::fmt::Write as _;

use redeye_core::appa::import;
use redeye_core::bounds::{EFFECTS_MAX, LIST_ENTRIES_MAX};
use redeye_core::eval::Trajectory;
use redeye_core::flow::{
    Audience, AudienceEntry, AudienceError, Base, Effects, FacetWire, FlowFacet, FlowLabel,
    LabelState, Rank, UnknownReason,
};
use redeye_core::label::{
    Confidentiality, DisclosureSet, DisclosureTarget, InfluenceTags, Label, TransformationId,
};
use redeye_core::name::Name;

fn name(text: &str) -> Name {
    Name::new(text).unwrap()
}

fn audiences() -> Vec<Audience> {
    let mut out = vec![Audience::Public];
    let readers = [
        vec![],
        vec![name("a")],
        vec![name("b")],
        vec![name("a"), name("b")],
    ];
    for base in [Base::Nobody, Base::SelfOnly, Base::Internal] {
        for set in &readers {
            out.push(Audience::Bounded {
                base,
                readers: set.clone(),
            });
        }
    }
    out
}

fn effect_sets() -> Vec<Effects> {
    vec![
        Effects::none(),
        Effects::Listed(vec![name("e1")]),
        Effects::Listed(vec![name("e2")]),
        Effects::Listed(vec![name("e1"), name("e2")]),
    ]
}

fn facets(ranks: u8, audiences: &[Audience], effects: &[Effects]) -> Vec<FlowFacet> {
    let mut out = Vec::new();
    for trust in 0..ranks {
        for audience in audiences {
            for set in effects {
                out.push(FlowFacet {
                    trust: Rank(trust),
                    audience: audience.clone(),
                    effects: set.clone(),
                });
            }
        }
    }
    out
}

#[test]
fn facet_join_is_commutative_idempotent_and_restricts_both_parents() {
    let all = facets(3, &audiences(), &effect_sets());
    assert_eq!(all.len(), 156);
    for left in &all {
        assert_eq!(left.join(left), *left, "idempotent");
        for right in &all {
            let joined = left.join(right);
            assert_eq!(joined, right.join(left), "commutative");
            assert!(joined.restricts(left), "{joined:?} restricts {left:?}");
            assert!(joined.restricts(right), "{joined:?} restricts {right:?}");
        }
    }
}

#[test]
fn facet_join_is_associative() {
    let audiences = audiences();
    let some = [
        audiences[0].clone(),
        audiences[1].clone(),
        audiences[4].clone(),
        audiences[7].clone(),
        audiences[12].clone(),
    ];
    let all = facets(2, &some, &effect_sets()[..3]);
    for a in &all {
        for b in &all {
            for c in &all {
                let left = a.join(b).join(c);
                let right = a.join(&b.join(c));
                assert_eq!(left, right);
            }
        }
    }
}

#[test]
fn trust_takes_the_less_trusted_rank_and_audiences_intersect() {
    let trusted = FlowFacet::root(2);
    assert_eq!(trusted.trust, Rank(1));
    let suspicious = FlowFacet {
        trust: Rank(0),
        audience: Audience::Bounded {
            base: Base::Internal,
            readers: vec![name("alice@example.com")],
        },
        effects: Effects::Listed(vec![name("read_mail")]),
    };
    let joined = trusted.join(&suspicious);
    assert_eq!(joined.trust, Rank(0));
    assert_eq!(joined.audience, suspicious.audience);
    assert_eq!(joined.effects, Effects::Listed(vec![name("read_mail")]));
    // A literal reader survives a meet only where both sides name it: W1
    // holds no membership facts, so it never guesses that alice is internal.
    let internal = Audience::Bounded {
        base: Base::Internal,
        readers: vec![],
    };
    let alice = Audience::Bounded {
        base: Base::Nobody,
        readers: vec![name("alice@example.com")],
    };
    assert_eq!(internal.meet(&alice), Audience::nobody());
    assert!(
        !internal
            .meet(&alice)
            .allows(&AudienceEntry::Reader(name("alice@example.com")))
    );
}

#[test]
fn audience_allows_by_the_built_in_chain_and_literal_readers() {
    let internal = Audience::from_entries(&[AudienceEntry::Internal]).unwrap();
    assert!(internal.allows(&AudienceEntry::Internal));
    assert!(internal.allows(&AudienceEntry::SelfOnly));
    assert!(!internal.allows(&AudienceEntry::Public));
    assert!(!internal.allows(&AudienceEntry::Reader(name("bob"))));
    let own = Audience::from_entries(&[AudienceEntry::SelfOnly]).unwrap();
    assert!(own.allows(&AudienceEntry::SelfOnly));
    assert!(!own.allows(&AudienceEntry::Internal));
    let public = Audience::from_entries(&[AudienceEntry::Public]).unwrap();
    assert!(public.allows(&AudienceEntry::Reader(name("anyone"))));
    let bob = Audience::from_entries(&[AudienceEntry::Reader(name("bob"))]).unwrap();
    assert!(bob.allows(&AudienceEntry::Reader(name("bob"))));
    assert!(!bob.allows(&AudienceEntry::SelfOnly));
}

#[test]
fn audience_lists_follow_openappa_rules() {
    assert_eq!(
        Audience::from_entries(&[AudienceEntry::Public, AudienceEntry::Internal]),
        Err(AudienceError::Mixed)
    );
    assert_eq!(
        Audience::from_entries(&[AudienceEntry::SelfOnly, AudienceEntry::Internal]),
        Err(AudienceError::Mixed)
    );
    assert_eq!(Audience::from_entries(&[]), Err(AudienceError::Empty));
    let readers: Vec<AudienceEntry> = (0..=redeye_core::bounds::READERS_MAX)
        .map(|index| AudienceEntry::Reader(name(&format!("r{index}"))))
        .collect();
    assert_eq!(Audience::from_entries(&readers), Err(AudienceError::Bound));
    assert!(Audience::from_entries(&readers[1..]).is_ok());
}

fn states() -> Vec<LabelState> {
    let mut out = vec![
        LabelState::Pending,
        LabelState::Incomplete,
        LabelState::Unknown(UnknownReason::Missing),
        LabelState::Unknown(UnknownReason::StoreUnauthenticated),
    ];
    for facet in facets(2, &audiences()[..3], &effect_sets()[..2]) {
        out.push(LabelState::Known(facet));
    }
    out
}

#[test]
fn state_join_absorbs_toward_the_worse_state_and_is_associative() {
    let all = states();
    for a in &all {
        for b in &all {
            let ab = a.join(b);
            assert_eq!(ab, b.join(a), "commutative");
            if matches!(a, LabelState::Unknown(_)) || matches!(b, LabelState::Unknown(_)) {
                assert!(matches!(ab, LabelState::Unknown(_)), "unknown absorbs");
            } else if *a == LabelState::Incomplete || *b == LabelState::Incomplete {
                assert_eq!(ab, LabelState::Incomplete);
            } else if *a == LabelState::Pending || *b == LabelState::Pending {
                assert_eq!(ab, LabelState::Pending);
            }
            for c in &all {
                assert_eq!(ab.join(c), a.join(&b.join(c)), "associative");
            }
        }
    }
}

#[test]
fn an_absent_label_is_unknown_never_public() {
    let public = LabelState::Known(FlowFacet::root(2));
    let missing = LabelState::Unknown(UnknownReason::Missing);
    let joined = public.join(&missing);
    assert_eq!(joined, LabelState::Unknown(UnknownReason::Missing));
    assert!(joined.known().is_none());
}

#[test]
fn an_effects_union_past_its_bound_overflows_and_is_never_truncated() {
    let many = |prefix: &str| FlowFacet {
        trust: Rank(0),
        audience: Audience::Bounded {
            base: Base::SelfOnly,
            readers: vec![],
        },
        effects: Effects::Listed(
            (0..=EFFECTS_MAX / 2)
                .map(|index| name(&format!("{prefix}{index:03}")))
                .collect(),
        ),
    };
    let left = many("a");
    let right = many("b");
    // The overflow keeps the trust and audience exactly; only which effects
    // completed is no longer kept, and nothing is dropped to fit.
    let joined = left.join(&right);
    assert_eq!(joined.effects, Effects::Overflow);
    assert_eq!(joined.trust, Rank(0));
    assert_eq!(joined.audience, left.audience);
    assert!(joined.restricts(&left) && joined.restricts(&right));
    assert_eq!(
        LabelState::Known(left.clone()).join(&LabelState::Known(right)),
        LabelState::Known(joined.clone())
    );
    // It absorbs: nothing joined to it lists effects again.
    assert_eq!(joined.join(&FlowFacet::root(2)).effects, Effects::Overflow);
    assert_eq!(Effects::Overflow.union(&Effects::none()), Effects::Overflow);
    assert_eq!(Effects::Overflow.contains(&name("a000")), None);
    assert!(!left.restricts(&joined));
    // At the bound exactly, the set is listed.
    let at: Vec<Name> = (0..EFFECTS_MAX)
        .map(|i| name(&format!("x{i:03}")))
        .collect();
    assert_eq!(Effects::from_names(at.clone()), Effects::Listed(at.clone()));
    let mut past = at;
    past.push(name("y"));
    assert_eq!(Effects::from_names(past), Effects::Overflow);
}

fn known(trust: u8, effects: Effects) -> LabelState {
    LabelState::Known(FlowFacet {
        trust: Rank(trust),
        audience: Audience::Public,
        effects,
    })
}

fn uncertain() -> [LabelState; 5] {
    [
        LabelState::Pending,
        LabelState::Incomplete,
        LabelState::Unknown(UnknownReason::Incomplete),
        LabelState::Unknown(UnknownReason::Bound),
        LabelState::Unknown(UnknownReason::Missing),
    ]
}

/// Counterexample C01 at the actual bound and across
/// policies: A is a trajectory that completed every one of policy one's
/// 64 effects, B an object labelled under policy two with one more. Each
/// is valid under its own policy; their union is past the bound. Every
/// grouping with a pending, incomplete or unknown third must agree (it
/// did not: `(A join B) join Pending` was `Unknown(Bound)` while
/// `A join (B join Pending)` was `Pending`).
#[test]
fn the_state_join_is_associative_across_an_effects_overflow() {
    let mut tools = String::new();
    for tool in 0..EFFECTS_MAX / LIST_ENTRIES_MAX {
        let effects: Vec<String> = (0..LIST_ENTRIES_MAX)
            .map(|i| format!("\"one_{:02}\"", tool * LIST_ENTRIES_MAX + i))
            .collect();
        writeln!(
            tools,
            "[[policy.tool]]\nname = \"mcp/one/t{tool}\"\neffects = [{}]",
            effects.join(", ")
        )
        .unwrap();
    }
    let one = import(format!("[policy]\nversion = 2\n{tools}").as_bytes())
        .unwrap()
        .ir;
    assert_eq!(one.effect_names().len(), EFFECTS_MAX);
    let mut trajectory = Trajectory::root(&one);
    for contract in &one.contracts {
        trajectory.complete(&contract.effects);
    }
    let a = trajectory.label.clone();
    assert_eq!(
        a.known().unwrap().effects,
        Effects::Listed(one.effect_names())
    );
    let two = import(
        b"[policy]\nversion = 2\n[[policy.tool]]\nname = \"mcp/two/t\"\neffects = [\"two\"]\n",
    )
    .unwrap()
    .ir;
    let mut other = Trajectory::root(&two);
    other.complete(&two.contracts[0].effects);
    let b = other.label.clone();
    // A trajectory past the bound by its own completions overflows too.
    let mut past = trajectory.clone();
    past.complete(&two.contracts[0].effects);
    assert_eq!(past.label.known().unwrap().effects, Effects::Overflow);
    assert_eq!(a.join(&b), past.label);
    for c in uncertain() {
        let orders = [
            a.join(&b).join(&c),
            a.join(&b.join(&c)),
            b.join(&a).join(&c),
            c.join(&a).join(&b),
            a.join(&c).join(&b),
            b.join(&c.join(&a)),
        ];
        for (index, order) in orders.iter().enumerate() {
            assert_eq!(*order, c, "grouping {index} with {c:?}");
        }
    }
}

/// The state join's laws over a domain built around the bound: listed sets
/// empty, small, at the bound and one short of it, from two policies'
/// vocabularies, the overflow, two ranks, and every uncertain state.
/// Commutative, associative and idempotent on every pair and triple;
/// absorbing toward the worse state; a known join restricts both parents
/// and is listed only when the union fits.
#[test]
fn the_state_join_obeys_its_laws_around_the_bound() {
    let full: Vec<Name> = (0..EFFECTS_MAX)
        .map(|i| name(&format!("a{i:03}")))
        .collect();
    let short = full[1..].to_vec();
    let sets = [
        Effects::none(),
        Effects::Listed(vec![name("a000")]),
        Effects::Listed(vec![name("b")]),
        Effects::Listed(vec![name("b"), name("c")]),
        Effects::Listed(short),
        Effects::Listed(full),
        Effects::Overflow,
    ];
    let mut all: Vec<LabelState> = Vec::new();
    for trust in 0..2 {
        for set in &sets {
            all.push(known(trust, set.clone()));
        }
    }
    all.extend(uncertain());
    let mut triples = 0usize;
    for a in &all {
        assert_eq!(a.join(a), *a, "idempotent");
        for b in &all {
            let ab = a.join(b);
            assert_eq!(ab, b.join(a), "commutative");
            if let (LabelState::Known(left), LabelState::Known(right)) = (a, b) {
                let joined = ab.known().unwrap();
                assert!(joined.restricts(left) && joined.restricts(right));
                let fits = match (&left.effects, &right.effects) {
                    (Effects::Listed(x), Effects::Listed(y)) => {
                        let mut union = x.clone();
                        union.extend(y.iter().cloned());
                        union.sort_unstable();
                        union.dedup();
                        union.len() <= EFFECTS_MAX
                    }
                    _ => false,
                };
                assert_eq!(joined.effects != Effects::Overflow, fits);
            } else {
                assert!(ab.known().is_none(), "an uncertain state absorbs");
            }
            for c in &all {
                assert_eq!(ab.join(c), a.join(&b.join(c)), "associative");
                triples += 1;
            }
        }
    }
    assert_eq!(triples, all.len().pow(3));
}

fn label(tags: u8, class: Confidentiality, targets: &[DisclosureTarget], seed: u8) -> Label {
    Label::source(
        InfluenceTags(tags),
        TransformationId([seed; 32]),
        class,
        DisclosureSet::new(targets).unwrap(),
    )
    .unwrap()
}

#[test]
fn the_existing_label_is_joined_by_its_own_rules() {
    let one = DisclosureTarget([1; 32]);
    let two = DisclosureTarget([2; 32]);
    let left = label(
        InfluenceTags::LOCAL_DATA,
        Confidentiality::Workspace,
        &[one, two],
        1,
    );
    let right = label(InfluenceTags::MODEL, Confidentiality::Restricted, &[two], 2);
    let transformation = TransformationId([9; 32]);
    let ours = FlowLabel {
        data: left.clone(),
        flow: LabelState::Known(FlowFacet::root(2)),
    }
    .join(
        &FlowLabel {
            data: right.clone(),
            flow: LabelState::Pending,
        },
        transformation,
    )
    .unwrap();
    assert_eq!(ours.data, left.join(&right, transformation).unwrap());
    assert_eq!(
        ours.data.influence_tags,
        InfluenceTags(InfluenceTags::LOCAL_DATA | InfluenceTags::MODEL)
    );
    assert_eq!(ours.flow, LabelState::Pending);
}

#[test]
fn a_stored_rank_resolves_by_name_under_any_later_chain() {
    let chain = vec![name("suspicious"), name("trusted")];
    let facet = FlowFacet {
        trust: Rank(1),
        audience: Audience::Public,
        effects: Effects::none(),
    };
    let wire = FacetWire::from_facet(&facet, &chain).unwrap();
    assert_eq!(wire.trust, name("trusted"));
    let longer = vec![
        name("hostile"),
        name("suspicious"),
        name("reviewed"),
        name("trusted"),
    ];
    assert_eq!(wire.resolve(&longer).unwrap().trust, Rank(3));
    let renamed = vec![name("low"), name("high")];
    assert_eq!(wire.resolve(&renamed), Err(UnknownReason::RankUnresolved));
    assert_eq!(
        FacetWire::from_facet(
            &FlowFacet {
                trust: Rank(2),
                ..facet
            },
            &chain
        ),
        Err(UnknownReason::RankUnresolved)
    );
}
