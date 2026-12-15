//! The scratch one joint field head pass and one `FiLM` X-Ray pass over it
//! hold at once, measured: every buffer the two passes allocate is taken
//! from a `ScratchMeter`, so its peak is exactly what they held. At the
//! released shape (2,048 tokens of a 768-wide encoder, a 256-wide head with
//! four heads and a 512-wide feed-forward, an X-Ray bottleneck of 256) the
//! peak is at most 7 MiB, a budget of the peak admits the passes, and a
//! budget one byte below it refuses them, by name, before allocating past
//! it. Across smaller shapes and thread counts the peak never passes
//! `scratch_bound`, and every buffer is returned.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "fixtures and assertions"
)]

mod b1_support;

use b1_support::Threads;
use redeye_model::encoder::{AffineNorm, EncoderError, HEAD_NORM_EPS};
use redeye_model::exec::Serial;
use redeye_model::joint_head::{
    AttentionProjections, CrossFieldLayer, DynamicOptionHead, DynamicOptionParts, EvidenceRoute,
    FeedForward, JointFieldHead, JointFieldParts, scratch_bound,
};
use redeye_model::quant_i8::{LinearLayer, ScalarQ8};
use redeye_model::scratch::ScratchMeter;
use redeye_model::xray::{FiLMHybridStage3XRayHead, FiLMXRayParts};

const MIB: usize = 1024 * 1024;

/// A small deterministic generator.
struct Gen(u64);

impl Gen {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.5
    }

    fn values(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next()).collect()
    }

    fn norm(&mut self, n: usize) -> AffineNorm {
        AffineNorm {
            weight: (0..n).map(|_| 1.0 + self.next()).collect(),
            bias: self.values(n),
            eps: HEAD_NORM_EPS,
        }
    }

    fn q8(&mut self, rows: usize, cols: usize) -> LinearLayer {
        LinearLayer::f32(
            self.values(rows * cols),
            Some(self.values(rows)),
            rows,
            cols,
        )
        .unwrap()
        .to_q8()
        .unwrap()
    }

    fn attention(&mut self, d: usize) -> AttentionProjections {
        AttentionProjections {
            q_proj: self.q8(d, d),
            k_proj: self.q8(d, d),
            v_proj: self.q8(d, d),
            o_proj: self.q8(d, d),
        }
    }

    fn ffn(&mut self, d: usize, ff: usize) -> FeedForward {
        FeedForward {
            norm: self.norm(d),
            ff1: self.q8(ff, d),
            ff2: self.q8(d, ff),
        }
    }

    fn joint(&mut self, h: usize, d: usize, heads: usize, ff: usize) -> JointFieldHead {
        let parts = JointFieldParts {
            in_norm: self.norm(h),
            mem_proj: self.q8(d, h),
            global_proj: self.q8(d, h),
            field_queries: self.values(11 * d),
            type_emb: self.values(3 * d),
            evidence_route: EvidenceRoute {
                q_norm: self.norm(d),
                m_norm: self.norm(d),
                attn: self.attention(d),
                ffn: self.ffn(d, ff),
            },
            cf_layers: (0..2)
                .map(|_| CrossFieldLayer {
                    norm1: self.norm(d),
                    attn: self.attention(d),
                    ffn: self.ffn(d, ff),
                })
                .collect(),
            field_norm: self.norm(d),
            readout_weight: self.values(11 * d),
            readout_bias: self.values(11),
        };
        JointFieldHead::new(parts, heads).unwrap()
    }

    fn film(&mut self, h: usize, d: usize, bottleneck: usize) -> FiLMHybridStage3XRayHead {
        FiLMHybridStage3XRayHead::new(FiLMXRayParts {
            h_norm: self.norm(h),
            h_fc1: self.q8(bottleneck, h),
            h_fc2: self.q8(3, bottleneck),
            m_norm: self.norm(d),
            tok_bilin: self.q8(d, d),
            fld_norm: self.norm(d),
            fld_gate: self.values(3),
            doc_w: self.values(3 * d),
            doc_b: self.values(3),
            doc_gate: self.values(3),
            scale_w: self.values(3 * d),
            scale_b: self.values(3),
        })
        .unwrap()
    }

    fn dynamic(&mut self, h: usize, d: usize) -> DynamicOptionHead {
        DynamicOptionHead::new(DynamicOptionParts {
            question_proj: self.q8(d, h),
            option_proj: self.q8(d, h),
            option_scorer_0: self.q8(d, 4 * d),
            option_scorer_2: self.q8(1, d),
        })
        .unwrap()
    }
}

/// One joint pass and one X-Ray pass over it, every buffer from `meter`;
/// the logits and token logits' bits.
fn run_both(
    joint: &JointFieldHead,
    film: &FiLMHybridStage3XRayHead,
    states: &[f32],
    seq: usize,
    threads: usize,
    meter: &ScratchMeter,
) -> Result<(Vec<u32>, Vec<u32>), EncoderError> {
    let pass = if threads == 1 {
        joint.forward_metered(states, seq, &ScalarQ8, &Serial, meter)?
    } else {
        joint.forward_metered(states, seq, &ScalarQ8, &Threads(threads), meter)?
    };
    let tokens = if threads == 1 {
        film.score_pass_metered(states, &pass, &ScalarQ8, &Serial, meter)?
    } else {
        film.score_pass_metered(states, &pass, &ScalarQ8, &Threads(threads), meter)?
    };
    Ok((
        pass.logits().iter().map(|v| v.to_bits()).collect(),
        tokens.iter().map(|v| v.to_bits()).collect(),
    ))
}

#[test]
fn the_released_shape_holds_at_most_seven_mib_of_scratch_measured_exactly() {
    let (seq, h, d, heads, ff, bottleneck) = (2048, 768, 256, 4, 512, 256);
    let mut g = Gen(0x005e_edb1);
    let joint = g.joint(h, d, heads, ff);
    let film = g.film(h, d, bottleneck);
    let states = g.values(seq * h);

    let meter = ScratchMeter::unbounded();
    let (logits, tokens) = run_both(&joint, &film, &states, seq, 1, &meter).unwrap();
    let peak = meter.peak();
    let bound = scratch_bound(seq, h, d, heads, ff, bottleneck, 1);
    eprintln!(
        "released shape: measured peak scratch {peak} bytes ({:.3} MiB), bound {bound} bytes ({:.3} MiB), budget {} bytes (7 MiB)",
        peak as f64 / MIB as f64,
        bound as f64 / MIB as f64,
        7 * MIB
    );
    assert_eq!(meter.live(), 0, "every buffer returned");
    assert!(peak <= 7 * MIB, "{peak} bytes past 7 MiB");
    assert_eq!(peak, bound, "the measured peak is the stated figure");
    assert!(
        scratch_bound(seq, h, d, heads, ff, bottleneck, 16) <= 7 * MIB,
        "sixteen workers' bound past 7 MiB"
    );

    // Exactly the peak: a budget of the peak admits the same passes and the
    // same bits; one byte less is refused by name.
    let at = ScratchMeter::with_budget(peak);
    assert_eq!(
        run_both(&joint, &film, &states, seq, 1, &at).unwrap(),
        (logits, tokens)
    );
    assert_eq!(at.peak(), peak);
    let under = ScratchMeter::with_budget(peak - 1);
    assert_eq!(
        run_both(&joint, &film, &states, seq, 1, &under).map(|_| ()),
        Err(EncoderError::ScratchBudget)
    );
    assert_eq!(under.live(), 0, "a refused pass returns every buffer");
    assert!(under.peak() < peak);
}

#[test]
fn every_shape_and_thread_count_stays_within_the_stated_bound() {
    let mut g = Gen(17);
    for &(h, d, heads, ff, bottleneck) in &[
        (64, 2, 1, 4, 2),
        (24, 16, 4, 32, 8),
        (64, 32, 4, 64, 32),
        (40, 24, 2, 16, 48),
    ] {
        let joint = g.joint(h, d, heads, ff);
        let film = g.film(h, d, bottleneck);
        for seq in [1, 5, 16, 17, 40] {
            let states = g.values(seq * h);
            let serial = ScratchMeter::unbounded();
            let want = run_both(&joint, &film, &states, seq, 1, &serial).unwrap();
            assert_eq!(serial.live(), 0);
            for threads in [1, 2, 4, 7] {
                let meter = ScratchMeter::unbounded();
                let got = run_both(&joint, &film, &states, seq, threads, &meter).unwrap();
                assert_eq!(got, want, "seq {seq}, {threads} threads: same bits");
                assert_eq!(meter.live(), 0);
                let bound = scratch_bound(seq, h, d, heads, ff, bottleneck, threads);
                assert!(
                    meter.peak() <= bound,
                    "seq {seq} ({h}, {d}, {heads}, {ff}, {bottleneck}), {threads} threads: {} past {bound}",
                    meter.peak()
                );
            }
        }
    }
}

#[test]
fn small_valid_head_runs_at_its_advertised_scratch_bound_and_meters_pass_outputs() {
    let (seq, h, d, heads, ff, bottleneck) = (16, 64, 2, 1, 4, 2);
    let mut g = Gen(99);
    let joint = g.joint(h, d, heads, ff);
    let film = g.film(h, d, bottleneck);
    let states = g.values(seq * h);

    // Every live JointPass buffer (memory, global_d, fields, logits) stays
    // counted on the meter while the pass lives and returns to 0 on drop.
    let pass_meter = ScratchMeter::unbounded();
    {
        let pass = joint
            .forward_metered(&states, seq, &ScalarQ8, &Serial, &pass_meter)
            .unwrap();
        let expected_live = 4 * seq * d + 4 * d + 4 * 11 * d + 4 * 11;
        assert_eq!(pass_meter.live(), expected_live);
        let _ = pass.logits();
    }
    assert_eq!(pass_meter.live(), 0);

    // Exact bound admission & one-byte-below refusal on the small head where
    // the 3-output FiLM projection dominates `max(b, d, 3)`.
    let bound = scratch_bound(seq, h, d, heads, ff, bottleneck, 1);
    let at = ScratchMeter::with_budget(bound);
    let _ = run_both(&joint, &film, &states, seq, 1, &at).unwrap();
    assert_eq!(at.live(), 0);
    assert_eq!(at.peak(), bound);

    let under = ScratchMeter::with_budget(bound - 1);
    assert_eq!(
        run_both(&joint, &film, &states, seq, 1, &under).unwrap_err(),
        EncoderError::ScratchBudget
    );
    assert_eq!(under.live(), 0);

    // Dynamic option scoring also meters every buffer including its output
    // vector and refuses one byte below its exact peak.
    let dynamic = g.dynamic(h, d);
    let q_vecs = g.values(2 * h);
    let o_vecs = g.values(2 * 3 * h);
    let dyn_meter = ScratchMeter::unbounded();
    let want_dyn = {
        let pass = joint
            .forward_metered(&states, seq, &ScalarQ8, &Serial, &dyn_meter)
            .unwrap();
        dynamic
            .score_options_metered(
                &joint, &pass, &q_vecs, &o_vecs, 3, &ScalarQ8, &Serial, &dyn_meter,
            )
            .unwrap()
    };
    assert_eq!(dyn_meter.live(), 0);
    let dyn_peak = dyn_meter.peak();
    let dyn_at = ScratchMeter::with_budget(dyn_peak);
    let got_dyn = {
        let pass = joint
            .forward_metered(&states, seq, &ScalarQ8, &Serial, &dyn_at)
            .unwrap();
        dynamic
            .score_options_metered(
                &joint, &pass, &q_vecs, &o_vecs, 3, &ScalarQ8, &Serial, &dyn_at,
            )
            .unwrap()
    };
    assert_eq!(dyn_at.live(), 0);
    assert_eq!(
        got_dyn.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want_dyn.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let dyn_under = ScratchMeter::with_budget(dyn_peak - 1);
    let err = (|| -> Result<Vec<f32>, EncoderError> {
        let pass = joint.forward_metered(&states, seq, &ScalarQ8, &Serial, &dyn_under)?;
        dynamic.score_options_metered(
            &joint, &pass, &q_vecs, &o_vecs, 3, &ScalarQ8, &Serial, &dyn_under,
        )
    })()
    .unwrap_err();
    assert_eq!(err, EncoderError::ScratchBudget);
    assert_eq!(dyn_under.live(), 0);
}
