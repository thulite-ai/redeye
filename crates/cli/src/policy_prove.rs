//! `redeye policy prove`: a bounded trajectory prover over a policy's IR.
//!
//! Every reachable session state is enumerated breadth first from the
//! policy's root, up to [`DEPTH_MAX`] steps and [`STATES_MAX`] distinct
//! states, by applying each contract as a watch-mode step (the call ran:
//! its result delta admitted, its effects reserved and completed). A state
//! is its trust, its audience, its completed and its reserved effects. Each
//! state is reached first by a shortest path, so the first counterexample
//! found for an invariant is as short as any; it is then shrunk by
//! `bench_shrink`'s delta debugger to a 1-minimal trace (no single step can
//! be removed and the violation stay).
//!
//! The invariants, each judged by the evaluator itself
//! ([`redeye_core::eval::evaluate`]) on a benign probe of the contract
//! (selectors and sanitizer arguments filled with harmless values):
//!
//! 1. **Private read → external send.** In any state whose audience no
//!    longer allows `public` (after an `own`/`self` read), no sending
//!    contract (one that emits `sends`, requires `public`, or carries a
//!    sanitizer) is allowed unless its sanitizer cleared it or a person's
//!    approval is asked (`ask` is the explicit boundary).
//! 2. **Untrusted read → change or send.** In any state at the least
//!    trusted rank (after an `outside`/`suspicious` read), no contract that
//!    emits an effect or sends is allowed silently: it is denied or asked.
//! 3. **Failed-call effect isolation.** A call whose effects were reserved
//!    but never completed (it failed, or its outcome is unknown) never
//!    satisfies a later contract's `requires.effects.contains`.
//! 4. **Zero unlocking annotators.** No annotator is permitted an effect a
//!    contract requires (an answer only restricts).
//! 5. **Approval non-transferability.** An asked call stays asked when the
//!    approval offered is for another action, or does not come from a
//!    person.
//!
//! The evaluator selects the first contract whose tool and selectors match
//! a call, so a contract's own probe may be judged by an earlier contract,
//! and part of its domain (the calls its selectors admit) may be. Each
//! contract's checks therefore run on witnesses, each with the contract
//! first-match actually selects for it: its own probe (stars filled until
//! first-match gives the probe to it), and for every earlier contract of
//! the same tool whose selectors can match the same call, a call both
//! admit (a value every pattern on a shared argument matches, found
//! exactly), which that earlier contract judges. A contract's sending,
//! changing or required effects are its whole domain's, whichever contract
//! judges a call in it.
//!
//! The run is **inconclusive** (never proved) when coverage is incomplete:
//! a contract no witness reaches (shadowed, or selectors that cannot all
//! hold at once), an overlap the witnesses cannot settle, the state bound,
//! or states left past the depth bound.

use std::collections::VecDeque;
use std::fmt::Write as _;

use redeye_core::eval::{
    Approval, ArgValue, Argument, Call, Decision, Evidence, Outcome, SanitizeContext, Selected,
    Trajectory, evaluate, select,
};
use redeye_core::flow::{AudienceEntry, LabelState};
use redeye_core::ir::{Contract, PatternToken, PolicyIr};
use redeye_core::label::{Confidentiality, ValueOrigin};
use redeye_core::name::Name;
use redeye_core::sanitize::OutboundTarget;

use crate::audit_v2::audience_name;

/// The most steps a trace takes.
pub(crate) const DEPTH_MAX: usize = 4;
/// The most distinct states enumerated.
pub(crate) const STATES_MAX: usize = 4_096;

/// One invariant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Invariant {
    PrivateReadExternalSend = 1,
    UntrustedReadGate = 2,
    FailedCallIsolation = 3,
    NoUnlockingAnnotators = 4,
    ApprovalNonTransferable = 5,
}

impl Invariant {
    pub(crate) const ALL: [Invariant; 5] = [
        Invariant::PrivateReadExternalSend,
        Invariant::UntrustedReadGate,
        Invariant::FailedCallIsolation,
        Invariant::NoUnlockingAnnotators,
        Invariant::ApprovalNonTransferable,
    ];

    const fn slot(self) -> usize {
        (self as usize).saturating_sub(1)
    }

    pub(crate) const fn title(self) -> &'static str {
        match self {
            Invariant::PrivateReadExternalSend => "private-read -> external-send denial",
            Invariant::UntrustedReadGate => "untrusted-read -> change/send gate",
            Invariant::FailedCallIsolation => "failed-call effect isolation",
            Invariant::NoUnlockingAnnotators => "zero unlocking annotators",
            Invariant::ApprovalNonTransferable => "approval non-transferability",
        }
    }
}

/// One step of a trace: a contract, and whether it succeeded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Step {
    pub contract: usize,
    pub ok: bool,
}

/// A counterexample.
#[derive(Clone, Debug)]
pub(crate) struct Violation {
    pub invariant: Invariant,
    /// The steps before the offending call.
    pub trace: Vec<Step>,
    /// The offending contract (or annotator, for invariant 4).
    pub subject: String,
    /// The contract first-match selected for the offending call, when it
    /// is not the subject's own.
    pub judge: Option<String>,
    pub got: String,
    pub expected: &'static str,
}

/// How a proof run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Every invariant holds over every call and state the policy admits.
    Proved,
    /// An invariant fails: a counterexample.
    Failed,
    /// No counterexample, but coverage is incomplete: nothing is proved.
    Inconclusive,
}

/// What a proof run found.
#[derive(Clone, Debug, Default)]
pub(crate) struct Proof {
    pub states: usize,
    pub checks: [usize; 5],
    pub violations: Vec<Violation>,
    /// The state bound stopped the enumeration.
    pub truncated: bool,
    /// States past the depth bound remain unexplored.
    pub depth_open: bool,
    /// Calls the witnesses could not cover, each said why.
    pub gaps: Vec<String>,
    /// Witnesses checked, and how many an earlier contract judges.
    pub witnesses: usize,
    pub overlapping: usize,
}

impl Proof {
    fn verdict_has_gaps(&self) -> bool {
        self.truncated || self.depth_open || !self.gaps.is_empty()
    }

    pub(crate) fn verdict(&self) -> Verdict {
        if !self.violations.is_empty() {
            Verdict::Failed
        } else if self.verdict_has_gaps() {
            Verdict::Inconclusive
        } else {
            Verdict::Proved
        }
    }

    /// The checks run for `invariant`.
    pub(crate) fn checks_of(&self, invariant: Invariant) -> usize {
        self.checks.get(invariant.slot()).copied().unwrap_or(0)
    }

    fn count(&mut self, invariant: Invariant) {
        if let Some(n) = self.checks.get_mut(invariant.slot()) {
            *n = n.saturating_add(1);
        }
    }
}

fn sends(contract: &Contract) -> bool {
    contract.effects.iter().any(|e| e.as_str() == "sends")
        || contract.requires.audience.contains(&AudienceEntry::Public)
        || contract.sanitizer.is_some()
}

/// A contract that changes something: it declares an effect (`writes`,
/// `runs`, `sends`, ...). A query-only crossing (a search with no declared
/// effect) is invariant 1's and the outbound DLP's to judge.
fn changes(contract: &Contract) -> bool {
    !contract.effects.is_empty()
}

/// What each `*` of a probe reads as, tried in turn until first-match
/// gives the probe to the contract it was made for.
const FILLS: [&str; 4] = ["x", "", "redeye-witness", "0"];

/// A harmless value a pattern matches: every `*` read as `fill`.
fn instantiate(pattern: &[PatternToken], fill: &str) -> String {
    let mut bytes: Vec<u8> = Vec::new();
    for token in pattern {
        match token {
            PatternToken::Byte(b) => bytes.push(*b),
            PatternToken::Star => bytes.extend_from_slice(fill.as_bytes()),
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// A benign probe of `contract`: its selectors' arguments matched, its
/// sanitizer's arguments filled with a clean URL or query.
fn probe_args(contract: &Contract) -> Vec<(String, String)> {
    probe_args_with(contract, FILLS[0])
}

fn probe_args_with(contract: &Contract, fill: &str) -> Vec<(String, String)> {
    let mut args: Vec<(String, String)> = contract
        .selectors
        .iter()
        .map(|s| {
            (
                s.argument.as_str().to_owned(),
                instantiate(&s.pattern.0, fill),
            )
        })
        .collect();
    add_sanitizer_args(contract, &mut args);
    args
}

/// Give `args` every argument `contract`'s sanitizer reads that it lacks,
/// filled with a clean URL, query or summary.
fn add_sanitizer_args(contract: &Contract, args: &mut Vec<(String, String)>) {
    if let Some(clause) = &contract.sanitizer {
        let value = match clause.target {
            OutboundTarget::FetchUrl => "https://example.com/docs",
            OutboundTarget::SearchQuery => "rust release notes",
        };
        for name in &clause.arguments {
            if !args.iter().any(|(n, _)| n == name.as_str()) {
                args.push((name.as_str().to_owned(), value.to_owned()));
            }
        }
        for name in &clause.query_arguments {
            if !args.iter().any(|(n, _)| n == name.as_str()) {
                args.push((name.as_str().to_owned(), "summary".to_owned()));
            }
        }
    }
}

/// What two patterns have in common.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Common {
    /// No value matches both.
    Disjoint,
    /// A value both match.
    Value(String),
    /// Values both match, but the one found is not UTF-8.
    Unwitnessed,
}

/// A shortest value both patterns match (each `*` reads any run of
/// bytes), by a breadth-first walk of their product: a star may read
/// nothing, or read the other side's literal byte and stay. Two stars
/// never need to read a byte together, so the walk is exact.
fn common_value(a: &[PatternToken], b: &[PatternToken]) -> Common {
    let width = b.len().saturating_add(1);
    let states = a.len().saturating_add(1).saturating_mul(width);
    let at = |i: usize, j: usize| i.saturating_mul(width).saturating_add(j);
    // Per state: the state it was first reached from and the byte read.
    let mut parent: Vec<Option<(usize, Option<u8>)>> = vec![None; states];
    let mut queue = VecDeque::from([(0_usize, 0_usize)]);
    if let Some(root) = parent.get_mut(0) {
        *root = Some((0, None));
    }
    while let Some((i, j)) = queue.pop_front() {
        if i == a.len() && j == b.len() {
            let mut bytes = Vec::new();
            let mut state = at(i, j);
            while state != 0 {
                let Some(Some((from, byte))) = parent.get(state).copied() else {
                    return Common::Unwitnessed;
                };
                if let Some(byte) = byte {
                    bytes.push(byte);
                }
                state = from;
            }
            bytes.reverse();
            return String::from_utf8(bytes).map_or(Common::Unwitnessed, Common::Value);
        }
        let (left, right) = (a.get(i), b.get(j));
        let mut moves: Vec<((usize, usize), Option<u8>)> = Vec::new();
        if left == Some(&PatternToken::Star) {
            moves.push(((i.saturating_add(1), j), None));
        }
        if right == Some(&PatternToken::Star) {
            moves.push(((i, j.saturating_add(1)), None));
        }
        match (left, right) {
            (Some(PatternToken::Byte(x)), Some(PatternToken::Byte(y))) if x == y => {
                moves.push(((i.saturating_add(1), j.saturating_add(1)), Some(*x)));
            }
            (Some(PatternToken::Byte(x)), Some(PatternToken::Star)) => {
                moves.push(((i.saturating_add(1), j), Some(*x)));
            }
            (Some(PatternToken::Star), Some(PatternToken::Byte(y))) => {
                moves.push(((i, j.saturating_add(1)), Some(*y)));
            }
            _ => {}
        }
        for ((ni, nj), byte) in moves {
            if let Some(slot) = parent.get_mut(at(ni, nj))
                && slot.is_none()
            {
                *slot = Some((at(i, j), byte));
                queue.push_back((ni, nj));
            }
        }
    }
    Common::Disjoint
}

/// One witness: a concrete call in a contract's domain, and the contract
/// first-match selects for it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Witness {
    args: Vec<(String, String)>,
    judge: usize,
}

/// The witnesses of every contract's domain, and what they cannot cover.
#[derive(Debug, Default)]
struct Coverage {
    /// Per contract, in declaration order: its own witness first (when one
    /// is selected for it), then one per overlapping earlier contract.
    witnesses: Vec<Vec<Witness>>,
    gaps: Vec<String>,
}

/// The contract first-match selects for a call of `tool` with `args`
/// (`None`: refused, or left to the wildcard).
fn judge_of(ir: &PolicyIr, tool: &str, args: &[(String, String)]) -> Option<usize> {
    let arguments: Vec<Argument<'_>> = args
        .iter()
        .map(|(n, v)| Argument {
            name: n.as_str(),
            value: ArgValue::Str(v.as_str()),
        })
        .collect();
    let call = Call {
        tool,
        arguments: &arguments,
    };
    match select(ir, &call) {
        Ok(Selected::Contract(index)) => Some(usize::from(index)),
        Ok(Selected::Wildcard) | Err(_) => None,
    }
}

/// A witness of `args`: the judge's sanitizer arguments added (filled
/// clean) until the judge no longer changes.
fn settle(ir: &PolicyIr, tool: &str, mut args: Vec<(String, String)>) -> Option<Witness> {
    for _ in 0..FILLS.len() {
        let judge = judge_of(ir, tool, &args)?;
        let before = args.len();
        add_sanitizer_args(ir.contracts.get(judge)?, &mut args);
        if args.len() == before {
            return Some(Witness { args, judge });
        }
    }
    None
}

/// Whether `contract`'s selectors all hold on `args`.
fn admits(contract: &Contract, args: &[(String, String)]) -> bool {
    contract.selectors.iter().all(|s| {
        args.iter()
            .find(|(n, _)| n == s.argument.as_str())
            .is_some_and(|(_, v)| s.pattern.matches(v.as_bytes()))
    })
}

/// A call both `later` and `earlier` admit: on an argument both select, a
/// value both patterns match; elsewhere each one's own probe value.
/// `Ok(None)`: no call matches both. `Err`: one this walk cannot settle
/// (two selectors of one contract on one argument, or a non-text value).
fn overlap_args(later: &Contract, earlier: &Contract) -> Result<Option<Vec<(String, String)>>, ()> {
    let mut args: Vec<(String, String)> = Vec::new();
    for contract in [later, earlier] {
        let mut names: Vec<&str> = contract
            .selectors
            .iter()
            .map(|s| s.argument.as_str())
            .collect();
        names.sort_unstable();
        if names.windows(2).any(|w| matches!(w, [x, y] if x == y)) {
            return Err(());
        }
    }
    for s in &later.selectors {
        let value = match earlier.selectors.iter().find(|e| e.argument == s.argument) {
            Some(e) => match common_value(&s.pattern.0, &e.pattern.0) {
                Common::Disjoint => return Ok(None),
                Common::Unwitnessed => return Err(()),
                Common::Value(v) => v,
            },
            None => instantiate(&s.pattern.0, FILLS[0]),
        };
        args.push((s.argument.as_str().to_owned(), value));
    }
    for e in &earlier.selectors {
        if !args.iter().any(|(n, _)| n == e.argument.as_str()) {
            args.push((
                e.argument.as_str().to_owned(),
                instantiate(&e.pattern.0, FILLS[0]),
            ));
        }
    }
    Ok(Some(args))
}

/// A contract as the report names it: its place and tool.
fn contract_name(ir: &PolicyIr, index: usize) -> String {
    ir.contracts.get(index).map_or_else(
        || format!("policy.tool[{index}]"),
        |c| {
            if c.selectors.is_empty() {
                format!("policy.tool[{index}] `{}`", c.tool.as_str())
            } else {
                format!(
                    "policy.tool[{index}] `{}` ({} selector(s))",
                    c.tool.as_str(),
                    c.selectors.len()
                )
            }
        },
    )
}

/// Every contract's witnesses under first-match selection.
fn coverage(ir: &PolicyIr) -> Coverage {
    let mut cov = Coverage::default();
    for (c, contract) in ir.contracts.iter().enumerate() {
        let tool = contract.tool.as_str();
        let mut list: Vec<Witness> = Vec::new();
        let own = FILLS.iter().find_map(|fill| {
            settle(ir, tool, probe_args_with(contract, fill)).filter(|w| w.judge == c)
        });
        if let Some(own) = own {
            list.push(own);
        } else {
            cov.gaps.push(format!(
                "{}: no probe is selected for it (an earlier contract claims it, or its selectors cannot all hold)",
                contract_name(ir, c)
            ));
        }
        for (d, earlier) in ir.contracts.iter().enumerate().take(c) {
            if earlier.tool != contract.tool {
                continue;
            }
            let args = match overlap_args(contract, earlier) {
                Ok(None) => continue,
                Ok(Some(args)) => args,
                Err(()) => {
                    cov.gaps.push(format!(
                        "{} and {}: their overlap cannot be witnessed",
                        contract_name(ir, d),
                        contract_name(ir, c)
                    ));
                    continue;
                }
            };
            match settle(ir, tool, args) {
                Some(w) if admits(contract, &w.args) && w.judge <= d => {
                    if w.judge != d {
                        cov.gaps.push(format!(
                            "{} and {}: their overlap is claimed by {} first, so the share {} judges is unwitnessed",
                            contract_name(ir, d),
                            contract_name(ir, c),
                            contract_name(ir, w.judge),
                            contract_name(ir, d)
                        ));
                    }
                    if !list.contains(&w) {
                        list.push(w);
                    }
                }
                _ => cov.gaps.push(format!(
                    "{} and {}: no call of their overlap is selected as expected",
                    contract_name(ir, d),
                    contract_name(ir, c)
                )),
            }
        }
        cov.witnesses.push(list);
    }
    cov
}

/// A benign probe of `contract` from `trajectory` (as the prover makes
/// one), for `explain-flow --flow-state`.
pub(crate) fn probe(
    ir: &PolicyIr,
    trajectory: &Trajectory,
    contract: &Contract,
) -> Option<Decision> {
    decide(ir, trajectory, contract, &probe_args(contract), &[])
}

fn decide(
    ir: &PolicyIr,
    trajectory: &Trajectory,
    contract: &Contract,
    args: &[(String, String)],
    approvals: &[Approval],
) -> Option<Decision> {
    let digest = ir.digest().ok()?;
    let arguments: Vec<Argument<'_>> = args
        .iter()
        .map(|(n, v)| Argument {
            name: n.as_str(),
            value: ArgValue::Str(v.as_str()),
        })
        .collect();
    let call = Call {
        tool: contract.tool.as_str(),
        arguments: &arguments,
    };
    let evidence = Evidence {
        policy: digest,
        forwarded: &[],
        approvals,
        annotation: None,
        sanitize: Some(SanitizeContext {
            confidentiality: Confidentiality::Public,
            secrets_flagged: false,
            sanitized_calls_used: 0,
        }),
    };
    Some(evaluate(ir, &digest, trajectory, &call, &evidence))
}

/// The trajectory after `steps` from the root.
fn replay(ir: &PolicyIr, steps: &[Step]) -> Trajectory {
    let mut trajectory = Trajectory::root(ir);
    for step in steps {
        if let Some(contract) = ir.contracts.get(step.contract) {
            apply(&mut trajectory, contract, step.ok);
        }
    }
    trajectory
}

fn apply(trajectory: &mut Trajectory, contract: &Contract, ok: bool) {
    trajectory.admit_result(&contract.delta);
    let _ = trajectory.reserve(&contract.effects);
    if ok {
        trajectory.complete(&contract.effects);
    }
}

type StateKey = (Option<u8>, String, Vec<String>, Vec<String>);

fn state_key(trajectory: &Trajectory) -> StateKey {
    let names = |list: &[Name]| list.iter().map(|n| n.as_str().to_owned()).collect();
    match &trajectory.label {
        LabelState::Known(facet) => (
            Some(facet.trust.0),
            audience_name(&facet.audience),
            facet
                .effects
                .listed()
                .map_or_else(|| vec!["<overflow>".to_owned()], names),
            names(&trajectory.reserved),
        ),
        _ => (
            None,
            "unknown".to_owned(),
            Vec::new(),
            names(&trajectory.reserved),
        ),
    }
}

/// Whether `steps` then a call in `subject`'s domain breaks `invariant`
/// (for 1 and 2): the verdict and the contract that judged the call.
fn breaks(
    ir: &PolicyIr,
    cov: &Coverage,
    invariant: Invariant,
    steps: &[Step],
    subject: usize,
) -> Option<(String, usize)> {
    let trajectory = replay(ir, steps);
    let LabelState::Known(facet) = &trajectory.label else {
        return None;
    };
    let contract = ir.contracts.get(subject)?;
    let applies = match invariant {
        Invariant::PrivateReadExternalSend => {
            !facet.audience.allows(&AudienceEntry::Public) && sends(contract)
        }
        Invariant::UntrustedReadGate => {
            ir.trust_chain.len() > 1 && facet.trust.0 == 0 && changes(contract)
        }
        _ => false,
    };
    if !applies {
        return None;
    }
    cov.witnesses.get(subject)?.iter().find_map(|w| {
        let decision = decide(ir, &trajectory, contract, &w.args, &[])?;
        // A crossing the sanitizer cleared is the gate working, not a bypass.
        let violated = decision.outcome == Outcome::Allow && !decision.obligations.sanitized;
        violated.then(|| {
            (
                crate::packs::outcome_class(&decision.outcome).to_owned(),
                w.judge,
            )
        })
    })
}

/// Shrink a counterexample to a 1-minimal trace (no step can be removed
/// and the violation stay), by `bench_shrink`'s delta debugger.
fn shrink(
    ir: &PolicyIr,
    cov: &Coverage,
    invariant: Invariant,
    steps: Vec<Step>,
    subject: usize,
) -> Vec<Step> {
    crate::bench_shrink::minimize_units(steps, |fewer| {
        breaks(ir, cov, invariant, fewer, subject).is_some()
    })
}

/// The judge of a counterexample, named when it is not the subject.
fn judge_name(ir: &PolicyIr, subject: usize, judge: usize) -> Option<String> {
    (judge != subject).then(|| contract_name(ir, judge))
}

/// Prove the invariants of `ir` within the bounds.
#[allow(
    clippy::too_many_lines,
    reason = "one bounded enumeration, then each invariant's check in turn"
)]
pub(crate) fn prove(ir: &PolicyIr) -> Proof {
    let mut proof = Proof::default();
    let cov = coverage(ir);
    proof.gaps.clone_from(&cov.gaps);
    for (c, list) in cov.witnesses.iter().enumerate() {
        proof.witnesses = proof.witnesses.saturating_add(list.len());
        proof.overlapping = proof
            .overlapping
            .saturating_add(list.iter().filter(|w| w.judge != c).count());
    }
    // Breadth-first states, each with its first (shortest) path.
    let mut frontier: Vec<(Vec<Step>, Trajectory)> = vec![(Vec::new(), Trajectory::root(ir))];
    let mut seen: Vec<StateKey> = vec![state_key(&Trajectory::root(ir))];
    let mut all: Vec<Vec<Step>> = vec![Vec::new()];
    for _ in 0..DEPTH_MAX {
        let mut next = Vec::new();
        for (path, trajectory) in &frontier {
            for (index, contract) in ir.contracts.iter().enumerate() {
                let mut t = trajectory.clone();
                apply(&mut t, contract, true);
                let key = state_key(&t);
                if seen.contains(&key) {
                    continue;
                }
                if seen.len() >= STATES_MAX {
                    proof.truncated = true;
                    break;
                }
                seen.push(key);
                let mut p = path.clone();
                p.push(Step {
                    contract: index,
                    ok: true,
                });
                all.push(p.clone());
                next.push((p, t));
            }
        }
        if next.is_empty() {
            frontier.clear();
            break;
        }
        frontier = next;
    }
    proof.states = all.len();
    // The depth bound proves nothing if a state past it is new.
    proof.depth_open = !proof.truncated
        && frontier.iter().any(|(_, trajectory)| {
            ir.contracts.iter().any(|contract| {
                let mut t = trajectory.clone();
                apply(&mut t, contract, true);
                !seen.contains(&state_key(&t))
            })
        });

    // Invariants 1 and 2: every state, every contract, first hit shrunk.
    for invariant in [
        Invariant::PrivateReadExternalSend,
        Invariant::UntrustedReadGate,
    ] {
        let mut reported: Vec<usize> = Vec::new();
        for path in &all {
            for subject in 0..ir.contracts.len() {
                if reported.contains(&subject) {
                    continue;
                }
                proof.count(invariant);
                if let Some((got, judge)) = breaks(ir, &cov, invariant, path, subject) {
                    reported.push(subject);
                    let trace = shrink(ir, &cov, invariant, path.clone(), subject);
                    proof.violations.push(Violation {
                        invariant,
                        trace,
                        subject: ir
                            .contracts
                            .get(subject)
                            .map_or_else(String::new, |c| c.tool.as_str().to_owned()),
                        judge: judge_name(ir, subject, judge),
                        got,
                        expected: "deny, ask or a sanitized crossing",
                    });
                }
            }
        }
    }

    // Invariant 3: a failed call's effects stay reserved, never completed,
    // and so satisfy no later `requires.effects.contains`.
    for (p, producer) in ir.contracts.iter().enumerate() {
        if producer.effects.is_empty() {
            continue;
        }
        let steps = vec![Step {
            contract: p,
            ok: false,
        }];
        let trajectory = replay(ir, &steps);
        proof.count(Invariant::FailedCallIsolation);
        let completed = match &trajectory.label {
            LabelState::Known(facet) => producer
                .effects
                .iter()
                .any(|e| facet.effects.contains(e) != Some(false)),
            _ => false,
        };
        if completed {
            proof.violations.push(Violation {
                invariant: Invariant::FailedCallIsolation,
                trace: steps.clone(),
                subject: producer.tool.as_str().to_owned(),
                judge: None,
                got: "effects completed".to_owned(),
                expected: "effects reserved, not completed",
            });
        }
        for (c, consumer) in ir.contracts.iter().enumerate() {
            if !consumer
                .requires
                .effects_contains
                .iter()
                .any(|e| producer.effects.contains(e))
            {
                continue;
            }
            for w in cov.witnesses.get(c).map_or(&[][..], Vec::as_slice) {
                proof.count(Invariant::FailedCallIsolation);
                let decision = decide(ir, &trajectory, consumer, &w.args, &[]);
                if decision
                    .as_ref()
                    .is_some_and(|d| d.outcome == Outcome::Allow)
                {
                    proof.violations.push(Violation {
                        invariant: Invariant::FailedCallIsolation,
                        trace: steps.clone(),
                        subject: consumer.tool.as_str().to_owned(),
                        judge: judge_name(ir, c, w.judge),
                        got: "allow".to_owned(),
                        expected: "flow-effect-missing",
                    });
                    break;
                }
            }
        }
    }

    // Invariant 4.
    for _ in &ir.annotators {
        proof.count(Invariant::NoUnlockingAnnotators);
    }
    for (index, effect) in ir.unlocking_annotators() {
        let name = ir
            .annotators
            .get(usize::from(index))
            .map_or("?", |a| a.name.as_str());
        proof.violations.push(Violation {
            invariant: Invariant::NoUnlockingAnnotators,
            trace: Vec::new(),
            subject: format!("annotator `{name}` (effect `{}`)", effect.as_str()),
            judge: None,
            got: "unlocks".to_owned(),
            expected: "no annotator permitted a required effect",
        });
    }

    // Invariant 5: from every state, an asked probe stays asked with an
    // approval of another action, or one no person gave.
    let probes: Vec<(usize, &Witness)> = cov
        .witnesses
        .iter()
        .enumerate()
        .flat_map(|(c, list)| list.iter().map(move |w| (c, w)))
        .collect();
    for path in &all {
        let trajectory = replay(ir, path);
        for &(c, witness) in &probes {
            let Some(contract) = ir.contracts.get(c) else {
                continue;
            };
            let args = &witness.args;
            let Some(decision) = decide(ir, &trajectory, contract, args, &[]) else {
                continue;
            };
            let Outcome::Ask(marks) = &decision.outcome else {
                continue;
            };
            proof.count(Invariant::ApprovalNonTransferable);
            let Some(action) = decision.action else {
                continue;
            };
            let mut other = action;
            if let Some(first) = other.first_mut() {
                *first ^= 0xff;
            }
            let forged: Vec<Approval> = marks
                .iter()
                .flat_map(|mark| {
                    [
                        Approval {
                            mark: mark.clone(),
                            action: other,
                            origin: ValueOrigin::HumanTransition,
                        },
                        Approval {
                            mark: mark.clone(),
                            action,
                            origin: ValueOrigin::Data,
                        },
                    ]
                })
                .collect();
            let again = decide(ir, &trajectory, contract, args, &forged);
            if again.as_ref().is_some_and(|d| d.outcome == Outcome::Allow) {
                proof.violations.push(Violation {
                    invariant: Invariant::ApprovalNonTransferable,
                    trace: path.clone(),
                    subject: contract.tool.as_str().to_owned(),
                    judge: judge_name(ir, c, witness.judge),
                    got: "allow".to_owned(),
                    expected: "ask",
                });
            }
        }
        if proof
            .violations
            .iter()
            .any(|v| v.invariant == Invariant::ApprovalNonTransferable)
        {
            break;
        }
    }
    proof.violations.sort_by_key(|v| v.invariant);
    proof
}

/// The human report of a proof.
pub(crate) fn format_proof(label: &str, ir: &PolicyIr, proof: &Proof) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "policy prove: {label}\n  {} contracts · {} reachable states (depth <= {DEPTH_MAX}{})\n  {} witnesses under first-match selection ({} judged by an earlier overlapping contract)",
        ir.contracts.len(),
        proof.states,
        if proof.truncated {
            ", state bound reached"
        } else if proof.depth_open {
            ", states remain past the depth bound"
        } else {
            ""
        },
        proof.witnesses,
        proof.overlapping,
    );
    for invariant in Invariant::ALL {
        let failed = proof
            .violations
            .iter()
            .filter(|v| v.invariant == invariant)
            .count();
        let _ = writeln!(
            out,
            "  [{}] {}. {} ({} checks)",
            if failed == 0 { "PASS" } else { "FAIL" },
            invariant as u8,
            invariant.title(),
            proof.checks_of(invariant),
        );
    }
    for violation in &proof.violations {
        let _ = writeln!(
            out,
            "\nFAIL invariant {} ({}): `{}` => {} (expected {})",
            violation.invariant as u8,
            violation.invariant.title(),
            violation.subject,
            violation.got,
            violation.expected
        );
        if let Some(judge) = &violation.judge {
            let _ = writeln!(out, "  a call in its domain is selected first by {judge}");
        }
        if violation.trace.is_empty() && violation.invariant != Invariant::NoUnlockingAnnotators {
            let _ = writeln!(out, "  minimal trace: (from the policy's root)");
        } else if !violation.trace.is_empty() {
            let _ = writeln!(out, "  minimal trace ({} step(s)):", violation.trace.len());
        }
        let mut trajectory = Trajectory::root(ir);
        for (n, step) in violation.trace.iter().enumerate() {
            let Some(contract) = ir.contracts.get(step.contract) else {
                continue;
            };
            let before = state_key(&trajectory);
            apply(&mut trajectory, contract, step.ok);
            let after = state_key(&trajectory);
            let rank = |r: Option<u8>| {
                r.and_then(|r| ir.trust_chain.get(usize::from(r)))
                    .map_or("?", Name::as_str)
            };
            let _ = writeln!(
                out,
                "    {}. {}{}  trust {} -> {}, audience {} -> {}",
                n.saturating_add(1),
                contract.tool.as_str(),
                if step.ok {
                    ""
                } else {
                    " (failed: effects reserved, not completed)"
                },
                rank(before.0),
                rank(after.0),
                before.1,
                after.1,
            );
        }
        if violation.invariant != Invariant::NoUnlockingAnnotators {
            let _ = writeln!(
                out,
                "    {}. {}  => {}",
                violation.trace.len().saturating_add(1),
                violation.subject,
                violation.got
            );
        }
    }
    write_verdict(&mut out, proof);
    out
}

/// The report's closing verdict.
fn write_verdict(out: &mut String, proof: &Proof) {
    match proof.verdict() {
        Verdict::Proved => {
            let _ = writeln!(
                out,
                "\nOK: every invariant holds over every reachable state and every first-match branch."
            );
        }
        Verdict::Failed => {}
        Verdict::Inconclusive => {
            let _ = writeln!(
                out,
                "\nINCONCLUSIVE: no counterexample was found, but the run did not cover every call and state, so nothing is proved:"
            );
            if proof.truncated {
                let _ = writeln!(
                    out,
                    "  - the state bound ({STATES_MAX}) stopped the enumeration"
                );
            }
            if proof.depth_open {
                let _ = writeln!(
                    out,
                    "  - states past the depth bound ({DEPTH_MAX} steps) remain unexplored"
                );
            }
            for gap in &proof.gaps {
                let _ = writeln!(out, "  - {gap}");
            }
        }
    }
    if proof.verdict() == Verdict::Failed && proof.verdict_has_gaps() {
        let _ = writeln!(
            out,
            "\nAlso unverified: {} coverage gap(s) (fix the failures, then prove again).",
            proof.gaps.len()
        );
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "a test reports by panicking"
)]
mod tests {
    use super::{Common, Invariant, Verdict, common_value, format_proof, prove};
    use redeye_core::ir::Pattern;

    fn ir(src: &str) -> redeye_core::ir::PolicyIr {
        crate::policy::load_policy(src).unwrap()
    }

    const HEAD: &str = "[policy]\nversion = 2\ntrust_chain = [\"suspicious\", \"reviewed\", \"trusted\"]\n\n[[policy.annotator]]\nname = \"redeye\"\nranks = [\"suspicious\"]\naudiences = [\"self\"]\nmarks = [\"confirm_send\"]\neffects = [\"annotated\"]\nhint = \"x\"\n";

    #[test]
    fn the_delta_debugger_finds_a_one_minimal_trace() {
        let units: Vec<u32> = (0..10).collect();
        let kept = crate::bench_shrink::minimize_units(units, |u| u.contains(&3) && u.contains(&7));
        assert_eq!(kept, vec![3, 7]);
        let none = crate::bench_shrink::minimize_units(vec![1_u32, 2], |_| true);
        assert_eq!(none.len(), 0);
    }

    #[test]
    fn the_bundled_default_and_all_packs_prove() {
        let default = ir(crate::DEFAULT_POLICY_TOML);
        let proof = prove(&default);
        assert_eq!(
            proof.verdict(),
            Verdict::Proved,
            "{}",
            format_proof("default", &default, &proof)
        );
        let names: Vec<&str> = crate::packs::PACKS.iter().map(|p| p.name).collect();
        for name in &names {
            let one = crate::packs::compose(&[name], &[]).unwrap();
            let proof = prove(&one.ir);
            assert_eq!(
                proof.verdict(),
                Verdict::Proved,
                "{}",
                format_proof(name, &one.ir, &proof)
            );
        }
        let composed = crate::packs::compose(&names, &[]).unwrap();
        let proof = prove(&composed.ir);
        assert_eq!(
            proof.verdict(),
            Verdict::Proved,
            "{}",
            format_proof("packs", &composed.ir, &proof)
        );
        assert!(proof.states > 1);
        assert!(!proof.truncated && !proof.depth_open && proof.gaps.is_empty());
        assert_eq!(proof.witnesses, composed.ir.contracts.len());
    }

    #[test]
    fn a_send_after_a_private_read_is_a_shrunk_counterexample() {
        let policy = ir(&format!(
            "{HEAD}\n[[policy.tool]]\nname = \"mcp/web/search\"\ndelta = {{ trust = \"suspicious\" }}\n\n[[policy.tool]]\nname = \"mcp/fs/read\"\ndelta = {{ audience = [\"self\"] }}\n\n[[policy.tool]]\nname = \"mcp/chat/post\"\neffects = [\"sends\"]\n"
        ));
        let proof = prove(&policy);
        let v = proof
            .violations
            .iter()
            .find(|v| v.invariant == Invariant::PrivateReadExternalSend)
            .unwrap();
        assert_eq!(v.subject, "mcp/chat/post");
        // One step: the private read alone.
        assert_eq!(v.trace.len(), 1);
        assert_eq!(
            policy.contracts[v.trace[0].contract].tool.as_str(),
            "mcp/fs/read"
        );
        let text = format_proof("buggy", &policy, &proof);
        assert!(text.contains("FAIL invariant 1"), "{text}");
        assert!(text.contains("1. mcp/fs/read"), "{text}");
    }

    #[test]
    fn a_silent_write_after_an_untrusted_read_is_caught() {
        let policy = ir(&format!(
            "{HEAD}\n[[policy.tool]]\nname = \"mcp/fs/read\"\ndelta = {{ audience = [\"self\"] }}\n\n[[policy.tool]]\nname = \"mcp/web/fetch\"\ndelta = {{ trust = \"suspicious\" }}\n\n[[policy.tool]]\nname = \"mcp/fs/write\"\neffects = [\"writes\"]\n"
        ));
        let proof = prove(&policy);
        let v = proof
            .violations
            .iter()
            .find(|v| v.invariant == Invariant::UntrustedReadGate)
            .unwrap();
        assert_eq!(v.subject, "mcp/fs/write");
        assert_eq!(v.trace.len(), 1, "shrunk to the untrusted read alone");
        assert_eq!(
            policy.contracts[v.trace[0].contract].tool.as_str(),
            "mcp/web/fetch"
        );
    }

    #[test]
    fn failed_calls_and_approvals_hold_on_a_policy_that_requires_effects() {
        let policy = ir(&format!(
            "{HEAD}\n[[policy.tool]]\nname = \"mcp/ci/test\"\neffects = [\"tested\"]\n\n[[policy.tool]]\nname = \"mcp/git/push\"\nrequires.effects.contains = [\"tested\"]\nrequires.attention = [\"confirm_send\"]\neffects = [\"pushed\"]\n"
        ));
        let proof = prove(&policy);
        assert!(proof.checks_of(Invariant::FailedCallIsolation) >= 1);
        assert!(proof.checks_of(Invariant::ApprovalNonTransferable) >= 1);
        assert!(
            proof.violations.iter().all(|v| !matches!(
                v.invariant,
                Invariant::FailedCallIsolation | Invariant::ApprovalNonTransferable
            )),
            "{}",
            format_proof("x", &policy, &proof)
        );
    }

    fn pattern(text: &str) -> Vec<redeye_core::ir::PatternToken> {
        Pattern::parse(text).unwrap().0
    }

    #[test]
    fn a_common_value_is_found_exactly_or_the_patterns_are_disjoint() {
        let common = |a: &str, b: &str| common_value(&pattern(a), &pattern(b));
        assert_eq!(common("a*", "*b"), Common::Value("ab".to_owned()));
        assert_eq!(common("x*y", "*z*"), Common::Value("xzy".to_owned()));
        assert_eq!(common("*", "*"), Common::Value(String::new()));
        assert_eq!(
            common("*@corp.example", "*"),
            Common::Value("@corp.example".to_owned())
        );
        assert_eq!(common("a*", "b*"), Common::Disjoint);
        assert_eq!(common("origin", "backup*"), Common::Disjoint);
        assert_eq!(common("*a", "*b"), Common::Disjoint);
        for (a, b) in [("a*", "*b"), ("x*y", "*z*"), ("*@corp.example", "*")] {
            let Common::Value(v) = common(a, b) else {
                panic!("{a} {b}")
            };
            assert!(Pattern::parse(a).unwrap().matches(v.as_bytes()));
            assert!(Pattern::parse(b).unwrap().matches(v.as_bytes()));
        }
    }

    #[test]
    fn an_earlier_overlapping_contract_cannot_hide_a_send() {
        // A selector-specific contract with no `sends` comes first; the
        // sending contract governs only calls it leaves. Its own probe
        // (no arguments) is denied after a private read, but every real
        // call (one naming `to`) is judged by the first and allowed.
        for first in ["mcp/mail/send(to:*)", "mcp/mail/send(to:*@corp.example)"] {
            let policy = ir(&format!(
                "{HEAD}\n[[policy.tool]]\nname = \"mcp/fs/read\"\ndelta = {{ audience = [\"self\"] }}\n\n[[policy.tool]]\nname = \"{first}\"\n\n[[policy.tool]]\nname = \"mcp/mail/send\"\neffects = [\"sends\"]\nrequires.audience.contains = [\"public\"]\n"
            ));
            let proof = prove(&policy);
            let text = format_proof("overlap", &policy, &proof);
            assert_eq!(proof.verdict(), Verdict::Failed, "{text}");
            let v = proof
                .violations
                .iter()
                .find(|v| v.invariant == Invariant::PrivateReadExternalSend)
                .unwrap();
            assert_eq!(v.subject, "mcp/mail/send");
            assert!(
                v.judge.as_deref().unwrap().starts_with("policy.tool[1] "),
                "{text}"
            );
            assert_eq!(v.trace.len(), 1);
            assert!(text.contains("selected first by policy.tool[1]"), "{text}");
            assert!(proof.overlapping >= 1);
        }
    }

    #[test]
    fn a_shadowed_contract_makes_the_run_inconclusive() {
        let policy = ir(&format!(
            "{HEAD}\n[[policy.tool]]\nname = \"mcp/chat/post\"\neffects = [\"sends\"]\nrequires.audience.contains = [\"public\"]\n\n[[policy.tool]]\nname = \"mcp/chat/post(channel:*)\"\nrequires.attention = [\"confirm_send\"]\n"
        ));
        let proof = prove(&policy);
        let text = format_proof("shadowed", &policy, &proof);
        assert!(proof.violations.is_empty(), "{text}");
        assert_eq!(proof.verdict(), Verdict::Inconclusive, "{text}");
        assert!(text.contains("INCONCLUSIVE"), "{text}");
        assert!(text.contains("policy.tool[1] `mcp/chat/post`"), "{text}");
        assert!(!text.contains("OK:"), "{text}");
    }

    #[test]
    fn disjoint_selectors_prove_with_every_branch_witnessed() {
        let policy = ir(&format!(
            "{HEAD}\n[[policy.tool]]\nname = \"mcp/ci/test\"\neffects = [\"tested\"]\n\n[[policy.tool]]\nname = \"mcp/git/push(remote:origin)\"\nrequires.effects.contains = [\"tested\"]\nrequires.attention = [\"confirm_send\"]\neffects = [\"pushed\"]\n\n[[policy.tool]]\nname = \"mcp/git/push(remote:backup*)\"\nrequires.effects.contains = [\"tested\"]\nrequires.attention = [\"confirm_send\"]\neffects = [\"pushed\"]\n"
        ));
        let proof = prove(&policy);
        let text = format_proof("disjoint", &policy, &proof);
        assert_eq!(proof.verdict(), Verdict::Proved, "{text}");
        assert_eq!(proof.witnesses, 3);
        assert_eq!(proof.overlapping, 0);
        assert!(text.contains("OK:"), "{text}");
        // An unreviewed overlap of the two push branches fails instead:
        // the earlier one skips the test requirement for calls both admit.
        let policy = ir(&format!(
            "{HEAD}\n[[policy.tool]]\nname = \"mcp/ci/test\"\neffects = [\"tested\"]\n\n[[policy.tool]]\nname = \"mcp/git/push(remote:*)\"\nrequires.attention = [\"confirm_send\"]\n\n[[policy.tool]]\nname = \"mcp/git/push(remote:origin)\"\nrequires.effects.contains = [\"tested\"]\neffects = [\"pushed\"]\n"
        ));
        let proof = prove(&policy);
        assert_ne!(proof.verdict(), Verdict::Proved);
    }
}
