//! The occurrence contract's falsifiers:
//! an approval binds one occurrence and is consumed once. Same content in
//! another operation, two dispatchers, the same decision across account,
//! machine, policy or payer, expiry and revocation before and after the
//! durable claim, a lost spend acknowledgement, a crash after the spend
//! and after the send, a reboot, a duplicate cosigner, and a witness copied
//! to a foreign channel.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    reason = "a test reports by panicking - that is what the harness is for"
)]

use redeye_core::label::ValueOrigin;
use redeye_core::name::Name;
use redeye_core::occurrence::{
    ApprovalSubjectV1, Approver, Decision, LiveAuthority, Occurrence, Outcome, Quorum, Refusal,
    Spend, SubjectRefusal,
};
use redeye_core::wire::WireError;

const ALICE: [u8; 32] = [21; 32];
const BOB: [u8; 32] = [22; 32];
const CHANNEL: [u8; 32] = [30; 32];
const ELIGIBLE: [[u8; 32]; 2] = [ALICE, BOB];

fn subject(operation: u128) -> ApprovalSubjectV1 {
    ApprovalSubjectV1 {
        fleet: [0; 32],
        machine: [1; 32],
        account: ALICE,
        run: [3; 32],
        root_work: [4; 32],
        boot: 9,
        owner_incarnation: 1,
        operation,
        effect_slot: 0,
        request: [5; 32],
        subject_revision: 1,
        action_class: 3,
        marks: vec![Name::new("send-external").unwrap()],
        tool: [6; 32],
        tool_version: 1,
        body: [7; 32],
        objects: [8; 32],
        forwarded: [9; 32],
        disclosure_class: 1,
        destination: [10; 32],
        bytes_max: 4000,
        effects_max: 1,
        payer: [11; 32],
        budget_ceiling: 100,
        policy_revision: 4,
        membership_revision: 2,
        grant_revision: 6,
        reader_semantic: 1,
        deadline: 1_000,
        nonce: [12; 32],
        replay_domain: 1,
        quorum: Quorum::One,
    }
}

fn approver(account: [u8; 32], subject: [u8; 32]) -> Approver {
    Approver {
        account,
        device: [40; 32],
        subject,
        origin: ValueOrigin::HumanTransition,
    }
}

fn decision(occurrence: &Occurrence, approvers: Vec<Approver>) -> Decision {
    Decision {
        id: [50; 32],
        subject: occurrence.digest(),
        approvers,
    }
}

fn live() -> LiveAuthority<'static> {
    LiveAuthority {
        now: 10,
        boot: 9,
        policy_revision: 4,
        membership_revision: 2,
        grant_revision: 6,
        revoked: false,
        payer_live: true,
        eligible: &ELIGIBLE,
    }
}

fn spend(operation: u128) -> Spend {
    Spend {
        id: [60; 32],
        decision: [50; 32],
        operation,
        effect_slot: 0,
    }
}

/// An occurrence brought to Approved by Alice.
fn approved(operation: u128) -> (Occurrence, Decision) {
    let mut occurrence = Occurrence::prepare(subject(operation)).unwrap();
    occurrence.request().unwrap();
    let decision = decision(&occurrence, vec![approver(ALICE, occurrence.digest())]);
    occurrence.approve(&decision).unwrap();
    (occurrence, decision)
}

#[test]
fn the_subject_round_trips_and_refuses_torn_trailing_and_unbound_bytes() {
    let base = subject(77);
    let bytes = base.encode().unwrap();
    assert_eq!(ApprovalSubjectV1::decode(&bytes), Ok(base.clone()));
    for cut in 0..bytes.len() {
        assert_eq!(
            ApprovalSubjectV1::decode(&bytes[..cut]),
            Err(SubjectRefusal::Wire(WireError::Torn)),
            "a {cut}-byte prefix"
        );
    }
    let mut longer = bytes.clone();
    longer.push(0);
    assert_eq!(
        ApprovalSubjectV1::decode(&longer),
        Err(SubjectRefusal::Wire(WireError::Trailing))
    );
    let mut unsorted = base.clone();
    unsorted.marks = vec![Name::new("b").unwrap(), Name::new("a").unwrap()];
    assert_eq!(unsorted.encode(), Err(WireError::Reserved));
    let unbound = ApprovalSubjectV1 {
        destination: [0; 32],
        ..base.clone()
    };
    assert_eq!(
        ApprovalSubjectV1::decode(&unbound.encode().unwrap()),
        Err(SubjectRefusal::Unbound("approval-subject-destination"))
    );
    let no_operation = ApprovalSubjectV1 {
        operation: 0,
        ..base
    };
    assert_eq!(
        ApprovalSubjectV1::decode(&no_operation.encode().unwrap()),
        Err(SubjectRefusal::Unbound("approval-subject-operation"))
    );
}

#[test]
fn c03_identical_content_in_another_operation_is_another_subject() {
    let (mut first, first_decision) = approved(1);
    first.claim(&subject(1), &first_decision, &live()).unwrap();
    first.spend(Some(spend(1))).unwrap();
    let reference = first.attention().unwrap();
    let mark = Name::new("send-external").unwrap();
    assert!(reference.meets(&mark, &first.digest(), 1, 0, 4));
    // The same body and destination in operation 2: another digest, and the
    // spent reference does not meet it.
    let second = Occurrence::prepare(subject(2)).unwrap();
    assert_ne!(second.digest(), first.digest());
    assert!(!reference.meets(&mark, &second.digest(), 2, 0, 4));
    assert!(!reference.meets(&mark, &first.digest(), 2, 0, 4));
    assert!(!reference.meets(&mark, &first.digest(), 1, 1, 4));
    assert!(!reference.meets(&mark, &first.digest(), 1, 0, 5));
    assert!(!reference.meets(&Name::new("other").unwrap(), &first.digest(), 1, 0, 4));
    // Operation 1's decision presented for operation 2's subject.
    let (mut other, _) = approved(2);
    assert_eq!(
        other.claim(&subject(2), &first_decision, &live()),
        Err(Refusal::SubjectMismatch)
    );
}

#[test]
fn a_second_dispatcher_and_a_second_use_are_refused() {
    let (mut occurrence, decision) = approved(1);
    occurrence.claim(&subject(1), &decision, &live()).unwrap();
    assert_eq!(
        occurrence.claim(&subject(1), &decision, &live()),
        Err(Refusal::AlreadyUsed)
    );
    occurrence.spend(Some(spend(1))).unwrap();
    let witness = occurrence.dispatch(CHANNEL, &live()).unwrap();
    assert_eq!(
        occurrence.dispatch(CHANNEL, &live()),
        Err(Refusal::OutOfOrder)
    );
    occurrence.settle(Outcome::Refused).unwrap();
    // A refusal settled does not make the decision spendable again.
    assert_eq!(
        occurrence.claim(&subject(1), &decision, &live()),
        Err(Refusal::AlreadyUsed)
    );
    assert!(occurrence.consumed());
    assert_eq!(occurrence.outcome(), Some(Outcome::Refused));
    witness.check(&CHANNEL, &occurrence.digest(), 1, 0).unwrap();
}

#[test]
fn the_same_decision_across_account_machine_policy_or_payer_is_refused() {
    let (mut occurrence, decision) = approved(1);
    for changed in [
        ApprovalSubjectV1 {
            account: BOB,
            ..subject(1)
        },
        ApprovalSubjectV1 {
            machine: [2; 32],
            ..subject(1)
        },
        ApprovalSubjectV1 {
            policy_revision: 5,
            ..subject(1)
        },
        ApprovalSubjectV1 {
            payer: [13; 32],
            ..subject(1)
        },
        ApprovalSubjectV1 {
            body: [14; 32],
            ..subject(1)
        },
    ] {
        assert_eq!(
            occurrence.claim(&changed, &decision, &live()),
            Err(Refusal::SubjectMismatch)
        );
    }
    // A decision that names another subject is no approval of this one.
    let mut fresh = Occurrence::prepare(subject(3)).unwrap();
    fresh.request().unwrap();
    let wrong = Decision {
        id: [50; 32],
        subject: [99; 32],
        approvers: vec![approver(ALICE, [99; 32])],
    };
    assert_eq!(fresh.approve(&wrong), Err(Refusal::SubjectMismatch));
    // A model's or a tool's approval is none.
    let machine_made = Decision {
        approvers: vec![Approver {
            origin: ValueOrigin::PlanConstant,
            ..approver(ALICE, fresh.digest())
        }],
        ..decision.clone()
    };
    let machine_made = Decision {
        subject: fresh.digest(),
        ..machine_made
    };
    assert_eq!(fresh.approve(&machine_made), Err(Refusal::NotHuman));
    // Another decision on the same subject, never the one approved.
    let other = Decision {
        id: [51; 32],
        ..decision.clone()
    };
    assert_eq!(
        occurrence.claim(&subject(1), &other, &live()),
        Err(Refusal::SubjectMismatch)
    );
    // The original claim still stands once the right subject is shown.
    occurrence.claim(&subject(1), &decision, &live()).unwrap();
}

#[test]
fn expiry_and_revocation_before_and_after_the_durable_claim() {
    let checks: [(LiveAuthority<'static>, Refusal); 6] = [
        (
            LiveAuthority {
                now: 1_000,
                ..live()
            },
            Refusal::Expired,
        ),
        (
            LiveAuthority {
                revoked: true,
                ..live()
            },
            Refusal::Revoked,
        ),
        (
            LiveAuthority {
                grant_revision: 7,
                ..live()
            },
            Refusal::Revoked,
        ),
        (
            LiveAuthority {
                membership_revision: 3,
                ..live()
            },
            Refusal::Revoked,
        ),
        (
            LiveAuthority {
                payer_live: false,
                ..live()
            },
            Refusal::PayerGone,
        ),
        (LiveAuthority { boot: 10, ..live() }, Refusal::WrongBoot),
    ];
    for (authority, refusal) in checks {
        // Before the claim: refused, nothing spent.
        let (mut before, decision) = approved(1);
        assert_eq!(
            before.claim(&subject(1), &decision, &authority),
            Err(refusal)
        );
        assert!(!before.consumed());
        // After the durable spend: refused at use, and the spend is kept.
        let (mut after, decision) = approved(1);
        after.claim(&subject(1), &decision, &live()).unwrap();
        after.spend(Some(spend(1))).unwrap();
        assert_eq!(after.dispatch(CHANNEL, &authority), Err(refusal));
        assert_eq!(after.outcome(), Some(Outcome::RevokedAtUse));
        assert!(after.consumed());
        assert!(after.attention().is_none());
    }
    // An approver no longer eligible.
    let (mut occurrence, decision) = approved(1);
    let nobody: [[u8; 32]; 1] = [BOB];
    assert_eq!(
        occurrence.claim(
            &subject(1),
            &decision,
            &LiveAuthority {
                eligible: &nobody,
                ..live()
            }
        ),
        Err(Refusal::Ineligible)
    );
}

#[test]
fn a_lost_spend_acknowledgement_is_uncertain_never_unspent() {
    let (mut occurrence, decision) = approved(1);
    occurrence.claim(&subject(1), &decision, &live()).unwrap();
    occurrence.spend(None).unwrap();
    assert!(occurrence.consumed());
    assert_eq!(
        occurrence.dispatch(CHANNEL, &live()),
        Err(Refusal::SpendUncertain)
    );
    assert_eq!(
        occurrence.claim(&subject(1), &decision, &live()),
        Err(Refusal::AlreadyUsed)
    );
    assert!(occurrence.attention().is_none());
    // A read back that finds nothing (trimmed or erased history) leaves it
    // uncertain; one that finds the record makes it spent.
    occurrence.spend(None).unwrap();
    assert_eq!(
        occurrence.dispatch(CHANNEL, &live()),
        Err(Refusal::SpendUncertain)
    );
    assert_eq!(
        occurrence.spend(Some(Spend {
            operation: 2,
            ..spend(1)
        })),
        Err(Refusal::SpendMismatch)
    );
    assert_eq!(
        occurrence.spend(Some(Spend {
            decision: [51; 32],
            ..spend(1)
        })),
        Err(Refusal::SpendMismatch)
    );
    occurrence.spend(Some(spend(1))).unwrap();
    occurrence.dispatch(CHANNEL, &live()).unwrap();
}

#[test]
fn a_crash_after_the_spend_or_the_send_leaves_the_outcome_unknown() {
    // After the spend, before the send.
    let (mut spent, decision) = approved(1);
    spent.claim(&subject(1), &decision, &live()).unwrap();
    spent.spend(Some(spend(1))).unwrap();
    spent.reboot();
    assert_eq!(spent.outcome(), Some(Outcome::Unknown));
    assert_eq!(
        spent.claim(&subject(1), &decision, &live()),
        Err(Refusal::AlreadyUsed)
    );
    assert_eq!(spent.dispatch(CHANNEL, &live()), Err(Refusal::OutOfOrder));
    // After the send, before settlement.
    let (mut dispatched, decision) = approved(1);
    dispatched.claim(&subject(1), &decision, &live()).unwrap();
    dispatched.spend(Some(spend(1))).unwrap();
    let _witness = dispatched.dispatch(CHANNEL, &live()).unwrap();
    dispatched.reboot();
    assert_eq!(dispatched.outcome(), Some(Outcome::Unknown));
    assert_eq!(
        dispatched.settle(Outcome::Succeeded),
        Err(Refusal::OutOfOrder)
    );
    // An uncertain spend across a reboot is unknown, never unspent.
    let (mut uncertain, decision) = approved(1);
    uncertain.claim(&subject(1), &decision, &live()).unwrap();
    uncertain.spend(None).unwrap();
    uncertain.reboot();
    assert_eq!(uncertain.outcome(), Some(Outcome::Unknown));
    assert!(uncertain.consumed());
}

#[test]
fn a_reboot_invalidates_what_was_approved_or_claimed_but_never_sent() {
    let (mut approved_only, decision) = approved(1);
    approved_only.reboot();
    assert!(approved_only.consumed());
    assert_eq!(
        approved_only.claim(&subject(1), &decision, &live()),
        Err(Refusal::OutOfOrder)
    );
    let (mut claimed, decision) = approved(1);
    claimed.claim(&subject(1), &decision, &live()).unwrap();
    claimed.reboot();
    assert_eq!(claimed.spend(Some(spend(1))), Err(Refusal::OutOfOrder));
    assert_eq!(claimed.outcome(), None);
}

#[test]
fn two_person_acts_need_two_distinct_accounts_on_the_identical_subject() {
    let two = ApprovalSubjectV1 {
        quorum: Quorum::Two { policy_revision: 1 },
        ..subject(1)
    };
    let prepare = || {
        let mut occurrence = Occurrence::prepare(two.clone()).unwrap();
        occurrence.request().unwrap();
        occurrence
    };
    let mut occurrence = prepare();
    let digest = occurrence.digest();
    // One account's two passkeys are one person.
    let same = Decision {
        id: [50; 32],
        subject: digest,
        approvers: vec![
            approver(ALICE, digest),
            Approver {
                device: [41; 32],
                ..approver(ALICE, digest)
            },
        ],
    };
    assert_eq!(occurrence.approve(&same), Err(Refusal::Quorum));
    let alone = Decision {
        approvers: vec![approver(ALICE, digest)],
        ..same.clone()
    };
    assert_eq!(occurrence.approve(&alone), Err(Refusal::Quorum));
    // Two approvals of different subjects.
    let mixed = Decision {
        approvers: vec![approver(ALICE, digest), approver(BOB, [98; 32])],
        ..same.clone()
    };
    assert_eq!(occurrence.approve(&mixed), Err(Refusal::SubjectMismatch));
    let pair = Decision {
        approvers: vec![approver(ALICE, digest), approver(BOB, digest)],
        ..same
    };
    occurrence.approve(&pair).unwrap();
    // A co-approver revoked since: not grandfathered into the claim.
    let alice_only: [[u8; 32]; 1] = [ALICE];
    assert_eq!(
        occurrence.claim(
            &two,
            &pair,
            &LiveAuthority {
                eligible: &alice_only,
                ..live()
            }
        ),
        Err(Refusal::Ineligible)
    );
    occurrence.claim(&two, &pair, &live()).unwrap();
}

#[test]
fn a_witness_copied_to_a_foreign_channel_or_occurrence_is_refused() {
    let (mut occurrence, decision) = approved(1);
    occurrence.claim(&subject(1), &decision, &live()).unwrap();
    occurrence.spend(Some(spend(1))).unwrap();
    let witness = occurrence.dispatch(CHANNEL, &live()).unwrap();
    let digest = occurrence.digest();
    assert_eq!(witness.check(&CHANNEL, &digest, 1, 0), Ok(()));
    assert_eq!(
        witness.check(&[31; 32], &digest, 1, 0),
        Err(Refusal::ForeignWitness)
    );
    assert_eq!(
        witness.check(&CHANNEL, &[97; 32], 1, 0),
        Err(Refusal::ForeignWitness)
    );
    assert_eq!(
        witness.check(&CHANNEL, &digest, 2, 0),
        Err(Refusal::ForeignWitness)
    );
    assert_eq!(
        witness.check(&CHANNEL, &digest, 1, 1),
        Err(Refusal::ForeignWitness)
    );
}

#[test]
fn transitions_out_of_order_are_refused() {
    let mut occurrence = Occurrence::prepare(subject(1)).unwrap();
    let decision = decision(&occurrence, vec![approver(ALICE, occurrence.digest())]);
    assert_eq!(occurrence.approve(&decision), Err(Refusal::OutOfOrder));
    assert_eq!(
        occurrence.claim(&subject(1), &decision, &live()),
        Err(Refusal::OutOfOrder)
    );
    assert_eq!(occurrence.spend(Some(spend(1))), Err(Refusal::OutOfOrder));
    assert_eq!(
        occurrence.settle(Outcome::Succeeded),
        Err(Refusal::OutOfOrder)
    );
    occurrence.request().unwrap();
    assert_eq!(occurrence.request(), Err(Refusal::OutOfOrder));
    assert!(occurrence.attention().is_none());
}
