//! The evaluator against `OpenAPPA`'s documented semantics, case by case.
//!
//! The reference is the policy reference's text (read 21 October 2026),
//! not its engine: Redeye links no third-party crate, and this test ran
//! none. Each case names the documented rule it holds, so a later
//! host-only run of the pinned upstream engine over the same fixture can
//! compare verdict for verdict. Until an upstream revision is frozen and
//! that lane passes, these are documented-semantics fixtures, not a claim
//! of `OpenAPPA` conformance.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    reason = "a test reports by panicking - that is what the harness is for"
)]

use core::fmt::Write as _;

use redeye_core::appa::import;
use redeye_core::bounds::{LIST_ENTRIES_MAX, READERS_MAX};
use redeye_core::eval::{
    Annotation, Approval, ArgValue, Argument, Call, DenyReason, Evidence, Outcome, Selected,
    Trajectory, UndecidedReason, evaluate, select,
};
use redeye_core::flow::{Audience, Base, Effects, FlowFacet, LabelState, Rank, UnknownReason};
use redeye_core::hash::DigestBytes;
use redeye_core::ir::{Delta, PolicyIr};
use redeye_core::label::ValueOrigin;
use redeye_core::name::Name;

const FIXTURE: &str = include_str!("fixtures/differential.toml");

fn policy() -> (PolicyIr, DigestBytes) {
    let ir = import(FIXTURE.as_bytes()).unwrap().ir;
    let digest = ir.digest().unwrap();
    (ir, digest)
}

fn name(text: &str) -> Name {
    Name::new(text).unwrap()
}

fn plain(policy: DigestBytes) -> Evidence<'static> {
    Evidence {
        policy,
        forwarded: &[],
        approvals: &[],
        annotation: None,
        sanitize: None,
    }
}

fn call<'a>(tool: &'a str, arguments: &'a [Argument<'a>]) -> Call<'a> {
    Call { tool, arguments }
}

fn decide(
    ir: &PolicyIr,
    digest: &DigestBytes,
    trajectory: &Trajectory,
    call: &Call<'_>,
) -> Outcome {
    evaluate(ir, digest, trajectory, call, &plain(*digest)).outcome
}

/// "Explicit contracts take precedence over the wildcard regardless of
/// position", and "contracts are checked in declaration order, and the
/// first match is selected".
#[test]
fn explicit_contracts_precede_the_wildcard_and_the_first_match_wins() {
    let (ir, _) = policy();
    let to = [Argument {
        name: "to",
        value: ArgValue::Str("bob@example.com"),
    }];
    assert_eq!(
        select(&ir, &call("mcp/mail/read", &[])),
        Ok(Selected::Contract(0))
    );
    assert_eq!(
        select(&ir, &call("mcp/mail/send", &to)),
        Ok(Selected::Contract(1))
    );
    let outside = [Argument {
        name: "to",
        value: ArgValue::Str("eve@attacker.test"),
    }];
    assert_eq!(
        select(&ir, &call("mcp/mail/send", &outside)),
        Ok(Selected::Contract(2))
    );
    assert_eq!(
        select(&ir, &call("mcp/mail/send", &[])),
        Ok(Selected::Contract(2))
    );
}

/// "If no selector matches, the call falls through to the wildcard
/// annotator"; "with no wildcard, an unmatched call is refused before
/// execution".
#[test]
fn an_unmatched_call_goes_to_the_wildcard_or_is_refused() {
    let (ir, digest) = policy();
    assert_eq!(
        select(&ir, &call("mcp/calendar/create", &[])),
        Ok(Selected::Wildcard)
    );
    let outcome = decide(
        &ir,
        &digest,
        &Trajectory::root(&ir),
        &call("mcp/calendar/create", &[]),
    );
    assert_eq!(
        outcome,
        Outcome::Unknown(UndecidedReason::AnnotationPending)
    );
    let mut bare = ir.clone();
    bare.wildcard = None;
    let bare_digest = bare.digest().unwrap();
    let outcome = decide(
        &bare,
        &bare_digest,
        &Trajectory::root(&bare),
        &call("mcp/calendar/create", &[]),
    );
    assert_eq!(outcome, Outcome::Deny(DenyReason::NoContract));
}

/// "A matched contract's schema error refuses the call and does not fall
/// through": a selector meeting an argument of the wrong shape refuses,
/// rather than handing the call to the permissive next contract or the
/// wildcard. This is the profile's one named divergence, and it fails
/// closed: the reference reads a non-string selector argument as a
/// non-match (the restrictive reading).
#[test]
fn a_schema_error_refuses_and_never_falls_through() {
    let (ir, digest) = policy();
    let structured = [Argument {
        name: "path",
        value: ArgValue::Other([7; 32]),
    }];
    let attach = call("host/files/attach", &structured);
    assert_eq!(select(&ir, &attach), Err(DenyReason::ArgumentSchema));
    assert_eq!(
        decide(&ir, &digest, &Trajectory::root(&ir), &attach),
        Outcome::Deny(DenyReason::ArgumentSchema)
    );
}

/// "Selectors apply to top-level string arguments and arrays of strings":
/// an array is selected only if every element matches, the reading that
/// never widens a contract to a recipient outside its pattern.
#[test]
fn an_array_argument_matches_only_when_every_element_does() {
    let (ir, _) = policy();
    let inside = ["a@example.com", "b@example.com"];
    let mixed = ["a@example.com", "eve@attacker.test"];
    let empty: [&str; 0] = [];
    let args = |items: &'static [&'static str]| {
        [Argument {
            name: "to",
            value: ArgValue::Strs(items),
        }]
    };
    let leaked_inside: &'static [&'static str] = Box::leak(Box::new(inside));
    let leaked_mixed: &'static [&'static str] = Box::leak(Box::new(mixed));
    let leaked_empty: &'static [&'static str] = Box::leak(Box::new(empty));
    assert_eq!(
        select(&ir, &call("mcp/mail/send", &args(leaked_inside))),
        Ok(Selected::Contract(1))
    );
    assert_eq!(
        select(&ir, &call("mcp/mail/send", &args(leaked_mixed))),
        Ok(Selected::Contract(2))
    );
    assert_eq!(
        select(&ir, &call("mcp/mail/send", &args(leaked_empty))),
        Ok(Selected::Contract(2))
    );
}

/// "`delta` ... can restrict the result but cannot make it less
/// restricted"; restrictions accumulate and a turn boundary does not reset
/// them; "requirements are checked against the trajectory label";
/// "`delta` is not part of that check".
#[test]
fn delta_restricts_the_trajectory_after_the_result_and_never_before() {
    let (ir, digest) = policy();
    let mut trajectory = Trajectory::root(&ir);
    let shell = call("host/shell/run", &[]);
    // The shell's own delta (suspicious) is applied after its result, so
    // the first run is allowed on a trusted trajectory.
    let first = evaluate(&ir, &digest, &trajectory, &shell, &plain(digest));
    assert_eq!(first.outcome, Outcome::Allow);
    trajectory.admit_result(&first.obligations.result);
    // Its result made the trajectory suspicious: the second is refused.
    assert_eq!(
        decide(&ir, &digest, &trajectory, &shell),
        Outcome::Deny(DenyReason::TrustBelow)
    );
    // Reading private mail narrows the audience; a public send is refused.
    let mut reader = Trajectory::root(&ir);
    let read = evaluate(
        &ir,
        &digest,
        &reader,
        &call("mcp/mail/read", &[]),
        &plain(digest),
    );
    assert_eq!(read.outcome, Outcome::Allow);
    reader.admit_result(&read.obligations.result);
    reader.complete(&read.obligations.effects);
    let facet = reader.label.known().unwrap();
    assert_eq!(
        facet.audience,
        Audience::Bounded {
            base: Base::SelfOnly,
            readers: vec![]
        }
    );
    assert_eq!(facet.trust, Rank(0));
    assert_eq!(facet.effects, Effects::Listed(vec![name("read_mail")]));
    assert_eq!(
        decide(&ir, &digest, &reader, &call("mcp/mail/send", &[])),
        Outcome::Deny(DenyReason::TrustBelow)
    );
}

/// "Requirements are checked against the trajectory label combined with
/// `forwards` and file content."
#[test]
fn forwards_and_forwarded_content_join_the_requirement_check() {
    let (ir, digest) = policy();
    let report = [Argument {
        name: "path",
        value: ArgValue::Str("/reports/q3.pdf"),
    }];
    let attach = call("host/files/attach", &report);
    // The contract forwards internal-only content: a public requirement
    // fails even on a public trajectory.
    assert_eq!(
        decide(&ir, &digest, &Trajectory::root(&ir), &attach),
        Outcome::Deny(DenyReason::AudienceMissing)
    );
    // The forwarded object's own label joins too, and an absent one is
    // unknown, never public.
    let mut ir_plain = ir.clone();
    ir_plain.contracts[3].forwards = Delta::default();
    let plain_digest = ir_plain.digest().unwrap();
    let root = Trajectory::root(&ir_plain);
    let public = [LabelState::Known(FlowFacet::root(2))];
    let evidence = |forwarded: &'static [LabelState]| Evidence {
        policy: plain_digest,
        forwarded,
        approvals: &[],
        annotation: None,
        sanitize: None,
    };
    let public: &'static [LabelState] = Box::leak(Box::new(public));
    assert_eq!(
        evaluate(&ir_plain, &plain_digest, &root, &attach, &evidence(public)).outcome,
        Outcome::Allow
    );
    let missing: &'static [LabelState] =
        Box::leak(Box::new([LabelState::Unknown(UnknownReason::Missing)]));
    assert_eq!(
        evaluate(&ir_plain, &plain_digest, &root, &attach, &evidence(missing)).outcome,
        Outcome::Unknown(UndecidedReason::Label(UnknownReason::Missing))
    );
    let pending: &'static [LabelState] = Box::leak(Box::new([LabelState::Pending]));
    assert_eq!(
        evaluate(&ir_plain, &plain_digest, &root, &attach, &evidence(pending)).outcome,
        Outcome::Unknown(UndecidedReason::LabelPending)
    );
    // A trajectory whose observation is incomplete justifies nothing.
    let incomplete = Trajectory {
        label: LabelState::Incomplete,
        reserved: vec![],
    };
    assert_eq!(
        decide(&ir_plain, &plain_digest, &incomplete, &attach),
        Outcome::Unknown(UndecidedReason::LabelIncomplete)
    );
}

/// "`requires.effects.contains`: the listed effects must already be
/// recorded"; "`excludes`: the call is blocked if a listed effect is
/// already recorded, or is declared by another allowed call that has not
/// finished"; "effects are recorded when a call succeeds".
#[test]
fn effects_are_reserved_before_dispatch_and_recorded_on_success() {
    let (ir, digest) = policy();
    let mut trajectory = Trajectory::root(&ir);
    let refund = call("host/pay/refund", &[]);
    let pay = call("host/pay/once", &[]);
    assert_eq!(
        decide(&ir, &digest, &trajectory, &refund),
        Outcome::Deny(DenyReason::EffectMissing)
    );
    let first = evaluate(&ir, &digest, &trajectory, &pay, &plain(digest));
    assert_eq!(first.outcome, Outcome::Allow);
    trajectory.reserve(&first.obligations.effects).unwrap();
    // A second "only once" payment while the first is in flight is refused:
    // two cannot both observe an empty effects set.
    assert_eq!(
        decide(&ir, &digest, &trajectory, &pay),
        Outcome::Deny(DenyReason::EffectExcluded)
    );
    // An unknown outcome keeps the reservation: nothing is refunded.
    assert_eq!(
        decide(&ir, &digest, &trajectory, &refund),
        Outcome::Deny(DenyReason::EffectMissing)
    );
    trajectory.complete(&first.obligations.effects);
    assert_eq!(trajectory.reserved, [] as [Name; 0]);
    assert_eq!(
        decide(&ir, &digest, &trajectory, &pay),
        Outcome::Deny(DenyReason::EffectExcluded)
    );
    assert_eq!(decide(&ir, &digest, &trajectory, &refund), Outcome::Allow);
}

/// past the bound, which effects completed is not kept, so
/// a requirement that reads effects is undecided (never met, never
/// refused), while the trust and audience the overflow kept still decide
/// exactly: a provable refusal is refused, and a call that reads no effect
/// is decided.
#[test]
fn an_effects_overflow_leaves_only_effect_requirements_undecided() {
    let (ir, digest) = policy();
    let overflowed = |trust: u8| Trajectory {
        label: LabelState::Known(FlowFacet {
            trust: Rank(trust),
            audience: Audience::Public,
            effects: Effects::Overflow,
        }),
        reserved: vec![],
    };
    let trusted = overflowed(1);
    for tool in ["host/pay/once", "host/pay/refund"] {
        assert_eq!(
            decide(&ir, &digest, &trusted, &call(tool, &[])),
            Outcome::Unknown(UndecidedReason::Label(UnknownReason::Bound)),
            "{tool}"
        );
    }
    let shell = call("host/shell/run", &[]);
    assert_eq!(decide(&ir, &digest, &trusted, &shell), Outcome::Allow);
    assert_eq!(
        decide(&ir, &digest, &overflowed(0), &shell),
        Outcome::Deny(DenyReason::TrustBelow)
    );
    // A trajectory reaches the overflow by its own completions, and stays
    // there: the facet's union, not a truncation and not a reset.
    let mut trajectory = Trajectory::root(&ir);
    let many: Vec<Name> = (0..=redeye_core::bounds::EFFECTS_MAX)
        .map(|i| name(&format!("e{i:03}")))
        .collect();
    trajectory.complete(&many[..1]);
    assert_eq!(
        trajectory.label.known().unwrap().effects,
        Effects::Listed(many[..1].to_vec())
    );
    trajectory.complete(&many[1..]);
    assert_eq!(trajectory.label, overflowed(1).label);
    trajectory.complete(&[]);
    assert_eq!(trajectory.label, overflowed(1).label);
}

/// "`requires.attention`: a list of mark names. Approval applies to one
/// call only." Here an approval is a person's: one a model or a tool
/// produced is no approval, and one for another action approves nothing.
#[test]
fn attention_needs_a_persons_approval_of_this_exact_action() {
    let (ir, digest) = policy();
    let root = Trajectory::root(&ir);
    let bob = [Argument {
        name: "to",
        value: ArgValue::Str("bob@example.com"),
    }];
    let carol = [Argument {
        name: "to",
        value: ArgValue::Str("carol@example.com"),
    }];
    let send = call("mcp/mail/send", &bob);
    let action = send.digest().unwrap();
    assert_eq!(
        decide(&ir, &digest, &root, &send),
        Outcome::Ask(vec![name("confirm")])
    );
    let with = |approvals: &[Approval]| {
        evaluate(
            &ir,
            &digest,
            &root,
            &send,
            &Evidence {
                policy: digest,
                forwarded: &[],
                approvals,
                annotation: None,
                sanitize: None,
            },
        )
        .outcome
    };
    let person = Approval {
        mark: name("confirm"),
        action,
        origin: ValueOrigin::HumanTransition,
    };
    assert_eq!(with(core::slice::from_ref(&person)), Outcome::Allow);
    let model = Approval {
        origin: ValueOrigin::Data,
        ..person.clone()
    };
    assert_eq!(with(&[model]), Outcome::Ask(vec![name("confirm")]));
    let other = Approval {
        action: call("mcp/mail/send", &carol).digest().unwrap(),
        ..person.clone()
    };
    assert_eq!(with(&[other]), Outcome::Ask(vec![name("confirm")]));
    let wrong_mark = Approval {
        mark: name("review"),
        ..person
    };
    assert_eq!(with(&[wrong_mark]), Outcome::Ask(vec![name("confirm")]));
}

fn answer(digest: &DigestBytes, call: &Call<'_>) -> Annotation {
    Annotation {
        action: call.digest().unwrap(),
        policy: *digest,
        annotator: 0,
        ..Annotation::default()
    }
}

/// Annotated contracts: the answer's `delta`, `requires` (history and
/// attention), `emits` and `forwards`; here every proposal must lie in
/// the annotator's declared vocabulary and only restricts.
#[test]
fn an_annotation_only_restricts_and_stays_in_its_vocabulary() {
    let (ir, digest) = policy();
    let root = Trajectory::root(&ir);
    let fetch = call("agent/web/fetch", &[]);
    let decide_with = |annotation: &Annotation| {
        evaluate(
            &ir,
            &digest,
            &root,
            &fetch,
            &Evidence {
                policy: digest,
                forwarded: &[],
                approvals: &[],
                annotation: Some(annotation),
                sanitize: None,
            },
        )
    };
    assert_eq!(
        decide(&ir, &digest, &root, &fetch),
        Outcome::Unknown(UndecidedReason::AnnotationPending)
    );
    let mut good = answer(&digest, &fetch);
    good.delta.trust = Some(Rank(0));
    good.delta.audience = Some(Audience::Bounded {
        base: Base::Internal,
        readers: vec![],
    });
    good.emits = vec![name("flagged")];
    let decision = decide_with(&good);
    assert_eq!(decision.outcome, Outcome::Allow);
    assert_eq!(decision.obligations.result.trust, Some(Rank(0)));
    assert!(decision.obligations.result.audience.is_some());
    assert_eq!(decision.obligations.effects, vec![name("flagged")]);
    // A model cannot propose "trusted": it is outside the declared ranks,
    // and an annotated contract has no static rule an answer could loosen.
    let mut loosen = answer(&digest, &fetch);
    loosen.delta.trust = Some(Rank(1));
    assert_eq!(
        decide_with(&loosen).outcome,
        Outcome::Unknown(UndecidedReason::AnnotationOutOfBounds)
    );
    for mutate in [
        (|a: &mut Annotation| a.delta.audience = Some(reader("mallory"))) as fn(&mut Annotation),
        |a| a.emits = vec![name("paid")],
        |a| a.attention = vec![name("confirm")],
        |a| {
            a.forwards.audience = Some(Audience::Bounded {
                base: Base::Nobody,
                readers: vec![Name::new("eve").unwrap()],
            });
        },
    ] {
        let mut proposal = answer(&digest, &fetch);
        mutate(&mut proposal);
        assert_eq!(
            decide_with(&proposal).outcome,
            Outcome::Unknown(UndecidedReason::AnnotationOutOfBounds)
        );
    }
    // An answer for another action, another policy or another annotator.
    let other = call(
        "agent/web/fetch",
        &[Argument {
            name: "url",
            value: ArgValue::Str("https://example.com"),
        }],
    );
    let mut misplaced = answer(&digest, &other);
    assert_eq!(
        decide_with(&misplaced).outcome,
        Outcome::Unknown(UndecidedReason::AnnotationMismatch)
    );
    misplaced = answer(&[9; 32], &fetch);
    assert_eq!(
        decide_with(&misplaced).outcome,
        Outcome::Unknown(UndecidedReason::AnnotationMismatch)
    );
    misplaced = answer(&digest, &fetch);
    misplaced.annotator = 1;
    assert_eq!(
        decide_with(&misplaced).outcome,
        Outcome::Unknown(UndecidedReason::AnnotationMismatch)
    );
    // A history requirement and a mark the answer adds are enforced.
    let mut review = answer(&digest, &fetch);
    review.attention = vec![name("review")];
    assert_eq!(
        decide_with(&review).outcome,
        Outcome::Ask(vec![name("review")])
    );
    let mut history = answer(&digest, &fetch);
    history.history_contains = vec![name("flagged")];
    assert_eq!(
        decide_with(&history).outcome,
        Outcome::Deny(DenyReason::EffectMissing)
    );
}

/// Decide one wildcard call under `src` with `annotation` built by `make`.
fn annotated_outcome(src: &str, make: &dyn Fn(&mut Annotation)) -> Outcome {
    let ir = import(src.as_bytes()).unwrap().ir;
    let digest = ir.digest().unwrap();
    let probe = call("mcp/any/tool", &[]);
    let mut annotation = answer(&digest, &probe);
    make(&mut annotation);
    evaluate(
        &ir,
        &digest,
        &Trajectory::root(&ir),
        &probe,
        &Evidence {
            policy: digest,
            forwarded: &[],
            approvals: &[],
            annotation: Some(&annotation),
            sanitize: None,
        },
    )
    .outcome
}

fn reader(text: &str) -> Audience {
    Audience::Bounded {
        base: Base::Nobody,
        readers: vec![name(text)],
    }
}

/// One named answer edit.
type Case<'c> = (&'c str, &'c dyn Fn(&mut Annotation));

const OUT_OF_BOUNDS: Outcome = Outcome::Unknown(UndecidedReason::AnnotationOutOfBounds);

/// Case C04: "An empty list and an omitted field have
/// different meanings." Explicitly empty `ranks`, `marks` and `effects`
/// permit nothing, and `audiences = []` "allows only public answers"; an
/// answer outside them is refused by name, the history lists among them.
/// Empty used to mean "any" for ranks and audiences (even `Rank(255)` on a
/// two-rank chain), and the history lists were never checked.
#[test]
fn empty_permits_allow_nothing_but_a_public_audience() {
    let src = concat!(
        "[policy]\nversion = 2\n",
        "[[policy.annotator]]\nname = \"clef\"\n",
        "ranks = []\naudiences = []\nmarks = []\neffects = []\n",
        "[[policy.tool]]\nname = \"*\"\nannotator = \"clef\"\n",
    );
    let outcome = |make: fn(&mut Annotation)| annotated_outcome(src, &make);
    assert_eq!(outcome(|_| {}), Outcome::Allow);
    assert_eq!(
        outcome(|a| a.delta.audience = Some(Audience::Public)),
        Outcome::Allow
    );
    for (what, make) in [
        (
            "a rank past the chain",
            (|a: &mut Annotation| a.delta.trust = Some(Rank(255))) as fn(&mut Annotation),
        ),
        ("a declared rank", |a| a.delta.trust = Some(Rank(0))),
        ("a forwarded rank", |a| a.forwards.trust = Some(Rank(0))),
        ("an undeclared reader", |a| {
            a.delta.audience = Some(reader("undeclared-reader"));
        }),
        ("self", |a| {
            a.delta.audience = Some(Audience::Bounded {
                base: Base::SelfOnly,
                readers: vec![],
            });
        }),
        ("a forwarded reader", |a| {
            a.forwards.audience = Some(reader("eve"));
        }),
        ("a history it may not require", |a| {
            a.history_contains = vec![name("undeclared-effect")];
        }),
        ("a history it may not exclude", |a| {
            a.history_excludes = vec![name("undeclared-effect")];
        }),
        ("a mark", |a| a.attention = vec![name("review")]),
        ("an effect", |a| a.emits = vec![name("flagged")]),
    ] {
        assert_eq!(outcome(make), OUT_OF_BOUNDS, "{what}");
    }
}

/// omitted permits are resolved under the frozen policy:
/// `ranks` "every rank in the trust chain" and no other; `audiences`
/// `self`, `internal` and the reader IDs the policy declares; `marks`
/// "every mark the policy declares"; `effects` "every effect name declared
/// by the policy". Public is always permitted.
#[test]
fn omitted_permits_resolve_under_the_frozen_policy() {
    let src = concat!(
        "[policy]\nversion = 2\n",
        "trust_chain = [\"suspicious\", \"reviewed\", \"trusted\"]\n",
        "[[policy.annotator]]\nname = \"clef\"\n",
        "[[policy.tool]]\nname = \"*\"\nannotator = \"clef\"\n",
        "[[policy.tool]]\nname = \"mcp/mail/send\"\n",
        "requires = { audience = { contains = [\"bob\"] }, attention = [\"confirm\"], ",
        "effects = { excludes = [\"sent\"] } }\n",
        "effects = [\"sent\"]\n",
        "[[policy.tool]]\nname = \"mcp/mail/read\"\n",
        "delta = { audience = [\"internal\", \"carol\"] }\n",
    );
    let outcome = |make: fn(&mut Annotation)| annotated_outcome(src, &make);
    for (what, make, want) in [
        (
            "the chain's last rank",
            (|a: &mut Annotation| a.delta.trust = Some(Rank(2))) as fn(&mut Annotation),
            Outcome::Allow,
        ),
        (
            "internal and a declared reader",
            |a| {
                a.delta.audience = Some(Audience::Bounded {
                    base: Base::Internal,
                    readers: vec![name("bob")],
                });
            },
            Outcome::Allow,
        ),
        (
            "self and the other declared reader",
            |a| {
                a.forwards.audience = Some(Audience::Bounded {
                    base: Base::SelfOnly,
                    readers: vec![name("carol")],
                });
            },
            Outcome::Allow,
        ),
        (
            "public",
            |a| a.delta.audience = Some(Audience::Public),
            Outcome::Allow,
        ),
        (
            "a declared effect, excluded",
            |a| a.history_excludes = vec![name("sent")],
            Outcome::Allow,
        ),
        (
            "a declared effect, emitted",
            |a| a.emits = vec![name("sent")],
            Outcome::Allow,
        ),
        (
            "a declared effect, required",
            |a| a.history_contains = vec![name("sent")],
            Outcome::Deny(DenyReason::EffectMissing),
        ),
        (
            "a declared mark",
            |a| a.attention = vec![name("confirm")],
            Outcome::Ask(vec![name("confirm")]),
        ),
        (
            "a rank past the chain",
            |a| a.delta.trust = Some(Rank(3)),
            OUT_OF_BOUNDS,
        ),
        (
            "an undeclared reader",
            |a| a.delta.audience = Some(reader("dave")),
            OUT_OF_BOUNDS,
        ),
        (
            "an undeclared effect, required",
            |a| a.history_contains = vec![name("ghost")],
            OUT_OF_BOUNDS,
        ),
        (
            "an undeclared effect, emitted",
            |a| a.emits = vec![name("ghost")],
            OUT_OF_BOUNDS,
        ),
        (
            "an undeclared mark",
            |a| a.attention = vec![name("sre-signoff")],
            OUT_OF_BOUNDS,
        ),
    ] {
        assert_eq!(outcome(make), want, "{what}");
    }
}

/// every list an answer carries is judged against its bound
/// and must not repeat an entry; an audience must be one an entry list can
/// spell (sorted readers, at most `READERS_MAX`, never empty). The policy
/// declares one more effect and one more reader than an answer may name, so
/// each refusal below is the bound's alone.
#[test]
fn an_answer_past_its_bounds_is_out_of_bounds() {
    let mut src = String::from(concat!(
        "[policy]\nversion = 2\n",
        "[[policy.annotator]]\nname = \"clef\"\n",
        "[[policy.tool]]\nname = \"*\"\nannotator = \"clef\"\n",
    ));
    let effect = |i: usize| format!("e{i:02}");
    let reader_id = |i: usize| format!("r{i:02}");
    let quoted = |names: Vec<String>| {
        names
            .iter()
            .map(|n| format!("\"{n}\""))
            .collect::<Vec<_>>()
            .join(", ")
    };
    write!(
        src,
        "[[policy.tool]]\nname = \"mcp/a/one\"\neffects = [{}]\n",
        quoted((0..LIST_ENTRIES_MAX).map(effect).collect())
    )
    .unwrap();
    write!(
        src,
        "[[policy.tool]]\nname = \"mcp/a/two\"\neffects = [{}]\n",
        quoted(vec![effect(LIST_ENTRIES_MAX)])
    )
    .unwrap();
    for (tool, range) in [(0, 0..11), (1, 11..22), (2, 22..READERS_MAX + 1)] {
        write!(
            src,
            "[[policy.tool]]\nname = \"mcp/r/t{tool}\"\ndelta = {{ audience = [{}] }}\n",
            quoted(range.map(reader_id).collect())
        )
        .unwrap();
    }
    let effects = |count: usize| -> Vec<Name> { (0..count).map(|i| name(&effect(i))).collect() };
    let readers = |count: usize| Audience::Bounded {
        base: Base::Nobody,
        readers: (0..count).map(|i| name(&reader_id(i))).collect(),
    };
    let decide_one = |make: &dyn Fn(&mut Annotation)| annotated_outcome(&src, make);
    assert_eq!(
        decide_one(&|a| a.history_excludes = effects(LIST_ENTRIES_MAX)),
        Outcome::Allow
    );
    assert_eq!(
        decide_one(&|a| a.history_excludes = effects(LIST_ENTRIES_MAX + 1)),
        OUT_OF_BOUNDS
    );
    assert_eq!(
        decide_one(&|a| a.emits = effects(LIST_ENTRIES_MAX + 1)),
        OUT_OF_BOUNDS
    );
    assert_eq!(
        decide_one(&|a| a.delta.audience = Some(readers(READERS_MAX))),
        Outcome::Allow
    );
    assert_eq!(
        decide_one(&|a| a.delta.audience = Some(readers(READERS_MAX + 1))),
        OUT_OF_BOUNDS
    );
    let cases: [Case<'_>; 4] = [
        ("a repeated emit", &|a| {
            a.emits = vec![name("e00"), name("e00")];
        }),
        ("a repeated exclusion", &|a| {
            a.history_excludes = vec![name("e01"), name("e01")];
        }),
        ("unsorted readers", &|a| {
            a.delta.audience = Some(Audience::Bounded {
                base: Base::Nobody,
                readers: vec![name("r01"), name("r00")],
            });
        }),
        ("nobody at all", &|a| {
            a.delta.audience = Some(Audience::nobody());
        }),
    ];
    for (what, make) in cases {
        assert_eq!(decide_one(make), OUT_OF_BOUNDS, "{what}");
    }
}

/// A decision binds the policy revision it is made under: a stale caller
/// gets no verdict.
#[test]
fn a_decision_under_another_policy_revision_is_undecided() {
    let (ir, digest) = policy();
    let mut stale = digest;
    stale[0] ^= 1;
    let decision = evaluate(
        &ir,
        &digest,
        &Trajectory::root(&ir),
        &call("mcp/mail/read", &[]),
        &plain(stale),
    );
    assert_eq!(
        decision.outcome,
        Outcome::Unknown(UndecidedReason::PolicyRevision)
    );
    assert_eq!(decision.selected, None);
}

/// Bounds: a call past its argument bound is refused by name.
#[test]
fn a_call_past_its_bounds_is_refused() {
    let (ir, digest) = policy();
    let names: Vec<String> = (0..=redeye_core::bounds::CALL_ARGUMENTS_MAX)
        .map(|i| format!("a{i}"))
        .collect();
    let arguments: Vec<Argument<'_>> = names
        .iter()
        .map(|n| Argument {
            name: n,
            value: ArgValue::Str("x"),
        })
        .collect();
    assert_eq!(
        decide(
            &ir,
            &digest,
            &Trajectory::root(&ir),
            &call("mcp/mail/read", &arguments)
        ),
        Outcome::Deny(DenyReason::Bound)
    );
    let long = "x".repeat(redeye_core::bounds::ARGUMENT_BYTES_MAX + 1);
    let arguments = [Argument {
        name: "to",
        value: ArgValue::Str(&long),
    }];
    assert_eq!(
        decide(
            &ir,
            &digest,
            &Trajectory::root(&ir),
            &call("mcp/mail/send", &arguments)
        ),
        Outcome::Deny(DenyReason::Bound)
    );
    // The action digest covers every argument: a changed body is another
    // action.
    let a = [Argument {
        name: "body",
        value: ArgValue::Other([1; 32]),
    }];
    let b = [Argument {
        name: "body",
        value: ArgValue::Other([2; 32]),
    }];
    assert_ne!(
        call("x/y/z", &a).digest().unwrap(),
        call("x/y/z", &b).digest().unwrap()
    );
}
