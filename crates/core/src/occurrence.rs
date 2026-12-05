//! An approval binds one occurrence and is consumed once. Types only: no
//! evaluator path takes them as authority yet.
//!
//! [`crate::eval::Approval`] compares a mark, `Call::digest(tool, args)` and
//! a human origin, so identical content in two operations reuses one
//! approval. A digest proves a commitment, not authority or consumption.
//! This module is the contract an enforcing host's authority extends, never
//! a Redeye grant ledger:
//!
//! * [`ApprovalSubjectV1`], the canonical subject one decision binds: the
//!   machine, account and work; the operation and effect slot; the exact
//!   body, objects, destination, byte and effect ceilings and payer; the
//!   policy, membership and grant revisions; a deadline in the authority's
//!   own boot and time domain; a unique challenge nonce; and, for a
//!   two-person act, the quorum. Changing any of them is a new subject.
//! * [`Occurrence`], the one-use life of one subject: prepared, requested,
//!   approved, claimed, spent, dispatched, settled. A claim is serialized
//!   (a second is refused), checks the live authority, and is reserved
//!   before anything yields; a spend is the owner's durable record, and a
//!   lost acknowledgement is uncertain, never unspent; settling a refusal
//!   does not make the decision spendable again; a reboot invalidates what
//!   was not sent and leaves an open spend's outcome unknown.
//! * [`DispatchWitness`]: what the designated effect owner receives, bound
//!   to its channel, neither `Clone` nor serializable.
//! * [`VerifiedAttentionRef`]: the evaluator's view of a spent approval,
//!   constructed only from a spent occurrence. It verifies; it cannot spend.
//!
//! No evaluation result or retained observation is executable permission;
//! one-use approval is a property the host's integration and its cut and
//! replay tests must still show.

use alloc::vec::Vec;

use crate::bounds::{APPROVAL_SUBJECT_BYTES_MAX, LIST_ENTRIES_MAX};
use crate::hash::DigestBytes;
use crate::label::ValueOrigin;

use crate::name::{Name, decode_names, encode_names};
use crate::wire::{DigestTag, In, Out, WireError, tagged};

/// The subject encoding's version.
pub const SUBJECT_VERSION_V1: u8 = 1;

const ZERO: DigestBytes = [0; 32];

/// How many distinct people must approve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Quorum {
    /// One person.
    One,
    /// Two distinct accounts on the identical subject, under this quorum
    /// policy revision.
    Two {
        /// The quorum policy's revision.
        policy_revision: u64,
    },
}

/// `FlowApprovalSubjectV1`: the one occurrence a decision approves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApprovalSubjectV1 {
    /// The fleet; zero for a machine in no fleet.
    pub fleet: DigestBytes,
    /// The machine.
    pub machine: DigestBytes,
    /// The account (principal).
    pub account: DigestBytes,
    /// The agent and run.
    pub run: DigestBytes,
    /// The conversation or root work.
    pub root_work: DigestBytes,
    /// The boot the approval is bound to.
    pub boot: u64,
    /// The authority owner's incarnation.
    pub owner_incarnation: u64,
    /// The unique operation.
    pub operation: u128,
    /// Its attempt or effect slot.
    pub effect_slot: u32,
    /// The authenticated original request.
    pub request: DigestBytes,
    /// The full subject's revision.
    pub subject_revision: u64,
    /// The action class.
    pub action_class: u16,
    /// The attention marks, a sorted set.
    pub marks: Vec<Name>,
    /// The installed tool, component or provider.
    pub tool: DigestBytes,
    /// Its semantic version.
    pub tool_version: u32,
    /// The exact body or argument commitment.
    pub body: DigestBytes,
    /// The immutable object versions and their source label roots.
    pub objects: DigestBytes,
    /// The forwarded-data set.
    pub forwarded: DigestBytes,
    /// The disclosure or projection class.
    pub disclosure_class: u16,
    /// The exact destination, recipient or resource audience.
    pub destination: DigestBytes,
    /// The bytes it may send.
    pub bytes_max: u64,
    /// The effects it may cause.
    pub effects_max: u32,
    /// The payer and its reservation.
    pub payer: DigestBytes,
    /// The budget ceiling.
    pub budget_ceiling: u64,
    /// The policy revision.
    pub policy_revision: u64,
    /// The membership revision.
    pub membership_revision: u64,
    /// The grant revision.
    pub grant_revision: u64,
    /// The reader semantic the decision was shown under.
    pub reader_semantic: u16,
    /// The deadline, in the authority's boot and time domain.
    pub deadline: u64,
    /// The unique challenge nonce.
    pub nonce: DigestBytes,
    /// The replay domain.
    pub replay_domain: u16,
    /// The quorum.
    pub quorum: Quorum,
}

/// Why a subject's bytes were refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SubjectRefusal {
    /// Torn, trailing, past its bound, or a reserved value.
    Wire(WireError),
    /// A field that must be set is zero.
    Unbound(&'static str),
}

impl From<WireError> for SubjectRefusal {
    fn from(error: WireError) -> SubjectRefusal {
        SubjectRefusal::Wire(error)
    }
}

impl ApprovalSubjectV1 {
    /// Its canonical bytes.
    ///
    /// # Errors
    ///
    /// [`WireError::Bound`] past [`LIST_ENTRIES_MAX`] marks or
    /// [`APPROVAL_SUBJECT_BYTES_MAX`]; [`WireError::Reserved`] for marks
    /// not strictly ascending (a set has one spelling).
    pub fn encode(&self) -> Result<Vec<u8>, WireError> {
        if self.marks.len() > LIST_ENTRIES_MAX {
            return Err(WireError::Bound);
        }
        if self.marks.windows(2).any(|pair| match pair {
            [left, right] => left >= right,
            _ => false,
        }) {
            return Err(WireError::Reserved);
        }
        let mut out = Out::new();
        out.u8(SUBJECT_VERSION_V1)
            .digest(&self.fleet)
            .digest(&self.machine)
            .digest(&self.account)
            .digest(&self.run)
            .digest(&self.root_work)
            .u64(self.boot)
            .u64(self.owner_incarnation)
            .u128(self.operation)
            .u32(self.effect_slot)
            .digest(&self.request)
            .u64(self.subject_revision)
            .u16(self.action_class);
        encode_names(&self.marks, &mut out);
        out.digest(&self.tool)
            .u32(self.tool_version)
            .digest(&self.body)
            .digest(&self.objects)
            .digest(&self.forwarded)
            .u16(self.disclosure_class)
            .digest(&self.destination)
            .u64(self.bytes_max)
            .u32(self.effects_max)
            .digest(&self.payer)
            .u64(self.budget_ceiling)
            .u64(self.policy_revision)
            .u64(self.membership_revision)
            .u64(self.grant_revision)
            .u16(self.reader_semantic)
            .u64(self.deadline)
            .digest(&self.nonce)
            .u16(self.replay_domain);
        match self.quorum {
            Quorum::One => out.u8(1),
            Quorum::Two { policy_revision } => out.u8(2).u64(policy_revision),
        };
        if out.len() > APPROVAL_SUBJECT_BYTES_MAX {
            return Err(WireError::Bound);
        }
        Ok(out.into_vec())
    }

    /// The commitment a decision, a cosign and a spend name.
    ///
    /// # Errors
    ///
    /// As [`ApprovalSubjectV1::encode`].
    pub fn digest(&self) -> Result<DigestBytes, WireError> {
        Ok(tagged(DigestTag::ApprovalSubject, &self.encode()?))
    }

    /// Read a subject's exact presented bytes.
    ///
    /// # Errors
    ///
    /// A [`SubjectRefusal`]: the bound before parsing, every torn prefix and
    /// trailing byte, an unknown version or quorum, unsorted marks, and an
    /// unbound machine, account, run, operation, request, tool, body,
    /// destination, payer, deadline or nonce.
    pub fn decode(bytes: &[u8]) -> Result<ApprovalSubjectV1, SubjectRefusal> {
        if bytes.len() > APPROVAL_SUBJECT_BYTES_MAX {
            return Err(WireError::Bound.into());
        }
        let mut input = In::new(bytes);
        if input.u8()? != SUBJECT_VERSION_V1 {
            return Err(WireError::Reserved.into());
        }
        let subject = ApprovalSubjectV1 {
            fleet: input.digest()?,
            machine: input.digest()?,
            account: input.digest()?,
            run: input.digest()?,
            root_work: input.digest()?,
            boot: input.u64()?,
            owner_incarnation: input.u64()?,
            operation: input.u128()?,
            effect_slot: input.u32()?,
            request: input.digest()?,
            subject_revision: input.u64()?,
            action_class: input.u16()?,
            marks: decode_names(&mut input, LIST_ENTRIES_MAX)?,
            tool: input.digest()?,
            tool_version: input.u32()?,
            body: input.digest()?,
            objects: input.digest()?,
            forwarded: input.digest()?,
            disclosure_class: input.u16()?,
            destination: input.digest()?,
            bytes_max: input.u64()?,
            effects_max: input.u32()?,
            payer: input.digest()?,
            budget_ceiling: input.u64()?,
            policy_revision: input.u64()?,
            membership_revision: input.u64()?,
            grant_revision: input.u64()?,
            reader_semantic: input.u16()?,
            deadline: input.u64()?,
            nonce: input.digest()?,
            replay_domain: input.u16()?,
            quorum: match input.u8()? {
                1 => Quorum::One,
                2 => Quorum::Two {
                    policy_revision: input.u64()?,
                },
                _ => return Err(WireError::Reserved.into()),
            },
        };
        input.finish()?;
        subject.judge()?;
        Ok(subject)
    }

    fn judge(&self) -> Result<(), SubjectRefusal> {
        for (digest, name) in [
            (&self.machine, "approval-subject-machine"),
            (&self.account, "approval-subject-account"),
            (&self.run, "approval-subject-run"),
            (&self.request, "approval-subject-request"),
            (&self.tool, "approval-subject-tool"),
            (&self.body, "approval-subject-body"),
            (&self.destination, "approval-subject-destination"),
            (&self.payer, "approval-subject-payer"),
            (&self.nonce, "approval-subject-nonce"),
        ] {
            if *digest == ZERO {
                return Err(SubjectRefusal::Unbound(name));
            }
        }
        if self.operation == 0 {
            return Err(SubjectRefusal::Unbound("approval-subject-operation"));
        }
        if self.deadline == 0 || self.boot == 0 {
            return Err(SubjectRefusal::Unbound("approval-subject-deadline"));
        }
        Ok(())
    }
}

/// One person's approval of a subject, from the owner's durable decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Approver {
    /// The account that approved.
    pub account: DigestBytes,
    /// The enrolled device it approved on.
    pub device: DigestBytes,
    /// The subject it approved.
    pub subject: DigestBytes,
    /// Where the approval came from: only a human transition counts.
    pub origin: ValueOrigin,
}

/// The authority owner's durable decision on one subject.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decision {
    /// The decision's identity in the owner's record.
    pub id: DigestBytes,
    /// The subject it decides.
    pub subject: DigestBytes,
    /// Who approved: one, or two distinct accounts for a two-person act.
    pub approvers: Vec<Approver>,
}

/// The authority as the owner holds it at the moment of a claim or a use:
/// current revocation and eligibility, not only the original request's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveAuthority<'a> {
    /// Now, in the authority's boot and time domain.
    pub now: u64,
    /// The running boot.
    pub boot: u64,
    /// The current policy revision.
    pub policy_revision: u64,
    /// The current membership revision.
    pub membership_revision: u64,
    /// The current grant revision.
    pub grant_revision: u64,
    /// Whether anything the subject rests on was revoked.
    pub revoked: bool,
    /// Whether the payer's reservation is still live.
    pub payer_live: bool,
    /// The accounts currently eligible to approve.
    pub eligible: &'a [DigestBytes],
}

/// The owner's durable spend record: this decision, this operation, this
/// effect slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spend {
    /// The spend record's identity.
    pub id: DigestBytes,
    /// The decision spent.
    pub decision: DigestBytes,
    /// The operation.
    pub operation: u128,
    /// The effect slot.
    pub effect_slot: u32,
}

/// How a dispatched occurrence ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Outcome {
    /// The owner's evidence says it succeeded.
    Succeeded,
    /// The owner's evidence says it was refused.
    Refused,
    /// Refused at use: the authority was revoked after the spend.
    RevokedAtUse,
    /// Unknown: a timeout or crash after the spend.
    Unknown,
}

/// Where one occurrence is in its life.
#[derive(Clone, Debug, PartialEq, Eq)]
enum State {
    Prepared,
    Requested,
    Approved(DigestBytes),
    Claimed(DigestBytes),
    Spent(Spend),
    SpendUncertain(DigestBytes),
    Dispatched(Spend),
    Settled(Outcome, Option<Spend>),
    Invalidated(Refusal),
}

/// Why a transition was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Refusal {
    /// Not a transition from the current state.
    OutOfOrder,
    /// The presented subject is not the one approved.
    SubjectMismatch,
    /// An approver is not a human transition.
    NotHuman,
    /// Too few approvers, or two from one account.
    Quorum,
    /// An approver no longer eligible.
    Ineligible,
    /// Already claimed or spent: one use only.
    AlreadyUsed,
    /// Past its deadline.
    Expired,
    /// Approved in another boot.
    WrongBoot,
    /// A revision moved, or something it rests on was revoked.
    Revoked,
    /// The payer's reservation is gone.
    PayerGone,
    /// A spend record of another decision, operation or effect slot.
    SpendMismatch,
    /// A spend whose acknowledgement was lost: uncertain, never unspent.
    SpendUncertain,
    /// A witness presented on another channel or for another occurrence.
    ForeignWitness,
}

impl Refusal {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Refusal::OutOfOrder => "occurrence-out-of-order",
            Refusal::SubjectMismatch => "occurrence-subject-mismatch",
            Refusal::NotHuman => "occurrence-not-human",
            Refusal::Quorum => "occurrence-quorum",
            Refusal::Ineligible => "occurrence-ineligible",
            Refusal::AlreadyUsed => "occurrence-already-used",
            Refusal::Expired => "occurrence-expired",
            Refusal::WrongBoot => "occurrence-wrong-boot",
            Refusal::Revoked => "occurrence-revoked",
            Refusal::PayerGone => "occurrence-payer-gone",
            Refusal::SpendMismatch => "occurrence-spend-mismatch",
            Refusal::SpendUncertain => "occurrence-spend-uncertain",
            Refusal::ForeignWitness => "occurrence-foreign-witness",
        }
    }
}

/// What the designated effect owner receives for one spent occurrence: not
/// `Clone`, not serializable, bound to the channel it was issued on.
#[derive(Debug, PartialEq, Eq)]
pub struct DispatchWitness {
    subject: DigestBytes,
    spend: Spend,
    channel: DigestBytes,
}

impl DispatchWitness {
    /// Whether this witness authorizes `operation`'s `effect_slot` on
    /// `channel`; the owner checks live revocation beside it at use.
    ///
    /// # Errors
    ///
    /// [`Refusal::ForeignWitness`] for another channel, subject or
    /// occurrence.
    pub fn check(
        &self,
        channel: &DigestBytes,
        subject: &DigestBytes,
        operation: u128,
        effect_slot: u32,
    ) -> Result<(), Refusal> {
        if self.channel != *channel
            || self.subject != *subject
            || self.spend.operation != operation
            || self.spend.effect_slot != effect_slot
        {
            return Err(Refusal::ForeignWitness);
        }
        Ok(())
    }
}

/// The evaluator's view of one spent approval: subject, operation, decision,
/// spend and policy, constructed only from a spent occurrence. It verifies
/// that an attention mark is met for exactly this occurrence; it cannot
/// spend, and it is not `Clone`.
#[derive(Debug, PartialEq, Eq)]
pub struct VerifiedAttentionRef {
    subject: DigestBytes,
    operation: u128,
    effect_slot: u32,
    marks: Vec<Name>,
    decision: DigestBytes,
    spend: DigestBytes,
    policy_revision: u64,
}

impl VerifiedAttentionRef {
    /// Whether `mark` is met for exactly this subject, operation, effect
    /// slot and policy revision.
    #[must_use]
    pub fn meets(
        &self,
        mark: &Name,
        subject: &DigestBytes,
        operation: u128,
        effect_slot: u32,
        policy_revision: u64,
    ) -> bool {
        self.subject == *subject
            && self.operation == operation
            && self.effect_slot == effect_slot
            && self.policy_revision == policy_revision
            && self.marks.binary_search(mark).is_ok()
    }

    /// The decision and the spend it rests on, for the observation that
    /// cites it.
    #[must_use]
    pub fn references(&self) -> (DigestBytes, DigestBytes) {
        (self.decision, self.spend)
    }
}

/// One subject's one-use life, as the authority owner serializes it. Not
/// `Clone`: two copies could each claim.
#[derive(Debug, PartialEq, Eq)]
pub struct Occurrence {
    subject: ApprovalSubjectV1,
    digest: DigestBytes,
    state: State,
}

impl Occurrence {
    /// Prepared: the canonical subject and unique operation fixed; nothing
    /// authorized.
    ///
    /// # Errors
    ///
    /// As [`ApprovalSubjectV1::encode`].
    pub fn prepare(subject: ApprovalSubjectV1) -> Result<Occurrence, WireError> {
        let digest = subject.digest()?;
        Ok(Occurrence {
            subject,
            digest,
            state: State::Prepared,
        })
    }

    /// The subject's commitment.
    #[must_use]
    pub fn digest(&self) -> DigestBytes {
        self.digest
    }

    /// Whether its decision can never be used again: spent, uncertain,
    /// dispatched, settled or invalidated.
    #[must_use]
    pub fn consumed(&self) -> bool {
        matches!(
            self.state,
            State::Spent(_)
                | State::SpendUncertain(_)
                | State::Dispatched(_)
                | State::Settled(..)
                | State::Invalidated(_)
        )
    }

    /// Requested: the owner durably recorded the ask and its challenge.
    ///
    /// # Errors
    ///
    /// [`Refusal::OutOfOrder`] unless prepared.
    pub fn request(&mut self) -> Result<(), Refusal> {
        if self.state != State::Prepared {
            return Err(Refusal::OutOfOrder);
        }
        self.state = State::Requested;
        Ok(())
    }

    /// Approved: the authenticated decision reached durability, unspent.
    ///
    /// # Errors
    ///
    /// [`Refusal::OutOfOrder`] unless requested; [`Refusal::SubjectMismatch`]
    /// when the decision or an approver names another subject;
    /// [`Refusal::NotHuman`]; [`Refusal::Quorum`] for too few approvers or
    /// two from one account.
    pub fn approve(&mut self, decision: &Decision) -> Result<(), Refusal> {
        if self.state != State::Requested {
            return Err(Refusal::OutOfOrder);
        }
        self.judge_decision(decision)?;
        self.state = State::Approved(decision.id);
        Ok(())
    }

    fn judge_decision(&self, decision: &Decision) -> Result<(), Refusal> {
        if decision.subject != self.digest
            || decision
                .approvers
                .iter()
                .any(|approver| approver.subject != self.digest)
        {
            return Err(Refusal::SubjectMismatch);
        }
        if decision
            .approvers
            .iter()
            .any(|approver| approver.origin != ValueOrigin::HumanTransition)
        {
            return Err(Refusal::NotHuman);
        }
        let needed = match self.subject.quorum {
            Quorum::One => 1,
            Quorum::Two { .. } => 2,
        };
        let mut accounts: Vec<DigestBytes> = decision
            .approvers
            .iter()
            .map(|approver| approver.account)
            .collect();
        accounts.sort_unstable();
        accounts.dedup();
        if accounts.len() != decision.approvers.len() || accounts.len() < needed {
            return Err(Refusal::Quorum);
        }
        Ok(())
    }

    /// Claimed: under the owner's serialized compare-and-claim, the live
    /// subject, the original authority, current revocations, the deadline
    /// and the payer are checked, and the claim is reserved before anything
    /// yields, so a racing caller is refused.
    ///
    /// # Errors
    ///
    /// [`Refusal::AlreadyUsed`] once claimed or consumed;
    /// [`Refusal::OutOfOrder`] unless approved; and each live check by name.
    pub fn claim(
        &mut self,
        presented: &ApprovalSubjectV1,
        decision: &Decision,
        live: &LiveAuthority<'_>,
    ) -> Result<(), Refusal> {
        let approved = match &self.state {
            State::Approved(id) => *id,
            State::Claimed(_)
            | State::Spent(_)
            | State::SpendUncertain(_)
            | State::Dispatched(_)
            | State::Settled(..) => return Err(Refusal::AlreadyUsed),
            _ => return Err(Refusal::OutOfOrder),
        };
        if decision.id != approved {
            return Err(Refusal::SubjectMismatch);
        }
        if presented.digest().ok() != Some(self.digest) {
            return Err(Refusal::SubjectMismatch);
        }
        self.judge_decision(decision)?;
        self.judge_live(live)?;
        if decision
            .approvers
            .iter()
            .any(|approver| !live.eligible.contains(&approver.account))
        {
            return Err(Refusal::Ineligible);
        }
        self.state = State::Claimed(approved);
        Ok(())
    }

    fn judge_live(&self, live: &LiveAuthority<'_>) -> Result<(), Refusal> {
        if live.boot != self.subject.boot {
            return Err(Refusal::WrongBoot);
        }
        if live.now >= self.subject.deadline {
            return Err(Refusal::Expired);
        }
        if live.revoked
            || live.policy_revision != self.subject.policy_revision
            || live.membership_revision != self.subject.membership_revision
            || live.grant_revision != self.subject.grant_revision
        {
            return Err(Refusal::Revoked);
        }
        if !live.payer_live {
            return Err(Refusal::PayerGone);
        }
        Ok(())
    }

    /// Spent: the owner's durable dispatch record for this decision, this
    /// operation and this effect slot, acknowledged. `None` is a lost
    /// acknowledgement: the occurrence is uncertain, and never unspent.
    ///
    /// # Errors
    ///
    /// [`Refusal::OutOfOrder`] unless claimed (or uncertain, for a read
    /// back); [`Refusal::SpendMismatch`] for another decision, operation or
    /// slot.
    pub fn spend(&mut self, acknowledged: Option<Spend>) -> Result<(), Refusal> {
        let decision = match &self.state {
            State::Claimed(id) | State::SpendUncertain(id) => *id,
            _ => return Err(Refusal::OutOfOrder),
        };
        let Some(spend) = acknowledged else {
            self.state = State::SpendUncertain(decision);
            return Ok(());
        };
        if spend.decision != decision
            || spend.operation != self.subject.operation
            || spend.effect_slot != self.subject.effect_slot
        {
            return Err(Refusal::SpendMismatch);
        }
        self.state = State::Spent(spend);
        Ok(())
    }

    /// Dispatched: the designated effect owner receives a witness bound to
    /// `channel`, after the live authority is checked again at use. A
    /// revocation after the spend settles it refused at use; the spend is
    /// kept.
    ///
    /// # Errors
    ///
    /// [`Refusal::SpendUncertain`] while a spend is uncertain;
    /// [`Refusal::OutOfOrder`] unless spent; each live check by name.
    pub fn dispatch(
        &mut self,
        channel: DigestBytes,
        live: &LiveAuthority<'_>,
    ) -> Result<DispatchWitness, Refusal> {
        let spend = match &self.state {
            State::Spent(spend) => *spend,
            State::SpendUncertain(_) => return Err(Refusal::SpendUncertain),
            _ => return Err(Refusal::OutOfOrder),
        };
        if let Err(refusal) = self.judge_live(live) {
            self.state = State::Settled(Outcome::RevokedAtUse, Some(spend));
            return Err(refusal);
        }
        self.state = State::Dispatched(spend);
        Ok(DispatchWitness {
            subject: self.digest,
            spend,
            channel,
        })
    }

    /// Settled: the owner's evidence of how it ended. Settling never makes
    /// the decision spendable again.
    ///
    /// # Errors
    ///
    /// [`Refusal::OutOfOrder`] unless dispatched.
    pub fn settle(&mut self, outcome: Outcome) -> Result<(), Refusal> {
        let State::Dispatched(spend) = &self.state else {
            return Err(Refusal::OutOfOrder);
        };
        self.state = State::Settled(outcome, Some(*spend));
        Ok(())
    }

    /// A reboot: what was approved or claimed but never sent is invalid in
    /// the new boot; an open spend's outcome is unknown and its spend kept.
    pub fn reboot(&mut self) {
        self.state = match &self.state {
            State::Prepared | State::Requested | State::Approved(_) | State::Claimed(_) => {
                State::Invalidated(Refusal::WrongBoot)
            }
            State::Spent(spend) | State::Dispatched(spend) => {
                State::Settled(Outcome::Unknown, Some(*spend))
            }
            State::SpendUncertain(_) => State::Settled(Outcome::Unknown, None),
            settled @ (State::Settled(..) | State::Invalidated(_)) => settled.clone(),
        };
    }

    /// How it ended, once settled.
    #[must_use]
    pub fn outcome(&self) -> Option<Outcome> {
        match &self.state {
            State::Settled(outcome, _) => Some(*outcome),
            _ => None,
        }
    }

    /// The evaluator's reference, only while spent or dispatched.
    #[must_use]
    pub fn attention(&self) -> Option<VerifiedAttentionRef> {
        let (State::Spent(spend) | State::Dispatched(spend)) = &self.state else {
            return None;
        };
        Some(VerifiedAttentionRef {
            subject: self.digest,
            operation: self.subject.operation,
            effect_slot: self.subject.effect_slot,
            marks: self.subject.marks.clone(),
            decision: spend.decision,
            spend: spend.id,
            policy_revision: self.subject.policy_revision,
        })
    }
}
