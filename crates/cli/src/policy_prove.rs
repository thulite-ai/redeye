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

use std::fmt::Write as _;

use redeye_core::eval::{
    Approval, ArgValue, Argument, Call, Decision, Evidence, Outcome, SanitizeContext, Trajectory,
    evaluate,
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
    pub got: String,
    pub expected: &'static str,
}

/// What a proof run found.
#[derive(Clone, Debug, Default)]
pub(crate) struct Proof {
    pub states: usize,
    pub checks: [usize; 5],
    pub violations: Vec<Violation>,
    /// The state bound stopped the enumeration (the proof is bounded).
    pub truncated: bool,
}

impl Proof {
    pub(crate) fn passed(&self) -> bool {
        self.violations.is_empty()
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

/// A harmless value a pattern matches: every `*` read as `x`.
fn instantiate(pattern: &[PatternToken]) -> String {
    let bytes: Vec<u8> = pattern
        .iter()
        .map(|t| match t {
            PatternToken::Byte(b) => *b,
            PatternToken::Star => b'x',
        })
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// A benign probe of `contract`: its selectors' arguments matched, its
/// sanitizer's arguments filled with a clean URL or query.
fn probe_args(contract: &Contract) -> Vec<(String, String)> {
    let mut args: Vec<(String, String)> = contract
        .selectors
        .iter()
        .map(|s| (s.argument.as_str().to_owned(), instantiate(&s.pattern.0)))
        .collect();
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
    args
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

/// Whether `steps` then `subject` breaks `invariant` (for 1 and 2).
fn breaks(ir: &PolicyIr, invariant: Invariant, steps: &[Step], subject: usize) -> Option<String> {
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
    let decision = decide(ir, &trajectory, contract, &probe_args(contract), &[])?;
    // A crossing the sanitizer cleared is the gate working, not a bypass.
    let violated = decision.outcome == Outcome::Allow && !decision.obligations.sanitized;
    violated.then(|| crate::packs::outcome_class(&decision.outcome).to_owned())
}

/// Shrink a counterexample to a 1-minimal trace (no step can be removed
/// and the violation stay), by `bench_shrink`'s delta debugger.
fn shrink(ir: &PolicyIr, invariant: Invariant, steps: Vec<Step>, subject: usize) -> Vec<Step> {
    crate::bench_shrink::minimize_units(steps, |fewer| {
        breaks(ir, invariant, fewer, subject).is_some()
    })
}

/// Prove the invariants of `ir` within the bounds.
#[allow(
    clippy::too_many_lines,
    reason = "one bounded enumeration, then each invariant's check in turn"
)]
pub(crate) fn prove(ir: &PolicyIr) -> Proof {
    let mut proof = Proof::default();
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
            break;
        }
        frontier = next;
    }
    proof.states = all.len();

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
                if let Some(got) = breaks(ir, invariant, path, subject) {
                    reported.push(subject);
                    let trace = shrink(ir, invariant, path.clone(), subject);
                    proof.violations.push(Violation {
                        invariant,
                        trace,
                        subject: ir
                            .contracts
                            .get(subject)
                            .map_or_else(String::new, |c| c.tool.as_str().to_owned()),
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
                got: "effects completed".to_owned(),
                expected: "effects reserved, not completed",
            });
        }
        for consumer in &ir.contracts {
            if !consumer
                .requires
                .effects_contains
                .iter()
                .any(|e| producer.effects.contains(e))
            {
                continue;
            }
            proof.count(Invariant::FailedCallIsolation);
            let decision = decide(ir, &trajectory, consumer, &probe_args(consumer), &[]);
            if decision
                .as_ref()
                .is_some_and(|d| d.outcome == Outcome::Allow)
            {
                proof.violations.push(Violation {
                    invariant: Invariant::FailedCallIsolation,
                    trace: steps.clone(),
                    subject: consumer.tool.as_str().to_owned(),
                    got: "allow".to_owned(),
                    expected: "flow-effect-missing",
                });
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
            got: "unlocks".to_owned(),
            expected: "no annotator permitted a required effect",
        });
    }

    // Invariant 5: from every state, an asked probe stays asked with an
    // approval of another action, or one no person gave.
    for path in &all {
        let trajectory = replay(ir, path);
        for contract in &ir.contracts {
            let args = probe_args(contract);
            let Some(decision) = decide(ir, &trajectory, contract, &args, &[]) else {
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
            let again = decide(ir, &trajectory, contract, &args, &forged);
            if again.as_ref().is_some_and(|d| d.outcome == Outcome::Allow) {
                proof.violations.push(Violation {
                    invariant: Invariant::ApprovalNonTransferable,
                    trace: path.clone(),
                    subject: contract.tool.as_str().to_owned(),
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
        "policy prove: {label}\n  {} contracts · {} reachable states (depth <= {DEPTH_MAX}{})",
        ir.contracts.len(),
        proof.states,
        if proof.truncated {
            ", state bound reached"
        } else {
            ""
        }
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
    if proof.passed() {
        let _ = writeln!(out, "\nOK: every invariant holds within the bounds.");
    }
    out
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "a test reports by panicking"
)]
mod tests {
    use super::{Invariant, format_proof, prove};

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
        assert!(
            proof.passed(),
            "{}",
            format_proof("default", &default, &proof)
        );
        let names: Vec<&str> = crate::packs::PACKS.iter().map(|p| p.name).collect();
        let composed = crate::packs::compose(&names, &[]).unwrap();
        let proof = prove(&composed.ir);
        assert!(
            proof.passed(),
            "{}",
            format_proof("packs", &composed.ir, &proof)
        );
        assert!(proof.states > 1);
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
}
