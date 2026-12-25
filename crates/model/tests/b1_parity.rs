//! Cross-language parity of the version 4 runtime: every output of the
//! `RedeyeBaseV1` encoder, the joint field head, the isolated dynamic
//! option head and the `FiLM` hybrid X-Ray head equals, bit for bit
//! (`f32::to_bits`), the golden values an independent binary32 reference
//! computed from the same weights, under the scalar backend and under every
//! thread count. See `b1_support` for where the fixtures come from.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "fixtures and assertions"
)]

mod b1_support;

use std::path::Path;

use b1_support::{Golden, Threads, bits, floats, max_ulp, micro_dirs, read};
use redeye_model::encoder::{EncoderArch, EncoderConfig, WeightLoadMode};
use redeye_model::encoder_bundle::{EncoderLayout, load_redeye_base};
use redeye_model::exec::Serial;
use redeye_model::joint_head::{DynamicOptionHead, JointFieldHead, JointPass};
use redeye_model::quant_i8::ScalarQ8;
use redeye_model::safetensors::ShardSet;
use redeye_model::scratch::ScratchMeter;
use redeye_model::xray::{FiLMHybridStage3XRayHead, certified_tanh};

/// The thread counts every pass is run at.
const THREADS: [usize; 6] = [1, 2, 3, 5, 8, 16];

fn redeye_base_config(golden: &Golden) -> EncoderConfig {
    let layers = golden.dim("num_layers");
    let every = golden.dim("global_attn_every");
    let radius = golden.dim("local_window") / 2;
    #[allow(clippy::cast_possible_truncation, reason = "binary32 parameters")]
    let (global, local, eps) = (
        golden.number("rope_theta_global") as f32,
        golden.number("rope_theta_local") as f32,
        golden.number("norm_eps") as f32,
    );
    let hidden = golden.dim("hidden_size");
    let heads = golden.dim("num_heads");
    EncoderConfig {
        arch: EncoderArch::RedeyeBaseV1,
        vocab_size: golden.dim("vocab_size"),
        hidden_size: hidden,
        num_layers: layers,
        num_heads: heads,
        head_dim: hidden / heads,
        intermediate_size: golden.dim("intermediate_size"),
        norm_eps: eps,
        layer_window_radii: (0..layers)
            .map(|l| (l % every != 0).then_some(radius))
            .collect(),
        layer_rope_theta: (0..layers)
            .map(|l| if l % every == 0 { global } else { local })
            .collect(),
        max_seq_len: 64,
    }
}

fn redeye_base_case(dir: &Path) {
    let golden = Golden::open(&dir.join("redeye_base_micro_golden.json"));
    let bytes = read(&dir.join("redeye_base_micro.safetensors"));
    let set = ShardSet::single(&bytes).unwrap();
    let config = redeye_base_config(&golden);
    let model = load_redeye_base(
        &set,
        &EncoderLayout::redeye_base(config, WeightLoadMode::Q8Only),
    )
    .unwrap();
    assert!(model.is_q8());
    let ids = golden.ints("token_ids");
    let want_states = golden.hex("final_hidden_f32_hex");
    let want_pooled = golden.hex("pooled_f32_hex");

    let states = model.forward_states_with_q8(&ids, &ScalarQ8).unwrap();
    let ulp = max_ulp(&bits(&states), &want_states);
    let pooled = model.pool_states(&states, ids.len()).unwrap();
    let pooled_ulp = max_ulp(&bits(&pooled), &want_pooled);
    eprintln!(
        "redeye_base_micro ({}): final states max {ulp} ULP over {} values, pooled max {pooled_ulp} ULP",
        dir.display(),
        states.len()
    );
    assert_eq!(bits(&states), want_states, "final states");
    assert_eq!(bits(&pooled), want_pooled, "pooled");
    assert_eq!(floats(&want_pooled), pooled);

    let serial = model
        .forward_states_with_exec(&ids, &ScalarQ8, &Serial)
        .unwrap();
    assert_eq!(bits(&serial), want_states);
    for threads in THREADS {
        let threaded = model
            .forward_states_with_exec(&ids, &ScalarQ8, &Threads(threads))
            .unwrap();
        assert_eq!(bits(&threaded), want_states, "{threads} threads");
    }
}

#[test]
fn redeye_base_micro_matches_the_reference_bit_for_bit() {
    for dir in micro_dirs() {
        redeye_base_case(&dir);
    }
}

fn joint_head(dir: &Path) -> (JointFieldHead, Golden) {
    let golden = Golden::open(&dir.join("joint_field_head_micro_golden.json"));
    let bytes = read(&dir.join("joint_field_head_micro.safetensors"));
    let head = JointFieldHead::from_safetensors(&bytes, golden.dim("heads")).unwrap();
    assert_eq!(
        (head.hidden(), head.width(), head.ff()),
        (golden.dim("H"), golden.dim("D"), golden.dim("ff"))
    );
    (head, golden)
}

/// Every output of one fixed pass against the golden values, its ULP
/// distance reported.
fn check_joint(label: &str, pass: &JointPass<'_>, golden: &Golden, rows0: bool) {
    let want_logits = golden.hex("logits_f32_hex");
    let ulp = max_ulp(&bits(pass.logits()), &want_logits);
    eprintln!("{label}: 11 logits max {ulp} ULP");
    assert_eq!(bits(pass.logits()), want_logits, "{label}: logits");
    if rows0 {
        let d = pass.width();
        assert_eq!(
            bits(&pass.memory()[..d]),
            golden.hex("memory_row0_f32_hex"),
            "{label}: memory row 0"
        );
        assert_eq!(
            bits(&pass.fields()[..d]),
            golden.hex("fields_row0_f32_hex"),
            "{label}: fields row 0"
        );
    } else {
        assert_eq!(
            bits(&pass.fields()[..8]),
            golden.hex("fields_row0_prefix8_hex"),
            "{label}: fields row 0"
        );
    }
}

#[test]
fn joint_field_head_micro_matches_the_reference_bit_for_bit() {
    for dir in micro_dirs() {
        let (head, golden) = joint_head(&dir);
        let seq = golden.dim("L");
        let hidden = floats(&golden.hex("hidden_f32_hex"));
        let pass = head.forward(&hidden, seq).unwrap();
        check_joint("joint_field_head_micro scalar", &pass, &golden, true);
        for threads in THREADS {
            let pass = head
                .forward_with_exec(&hidden, seq, &ScalarQ8, &Threads(threads))
                .unwrap();
            check_joint(
                &format!("joint_field_head_micro {threads} threads"),
                &pass,
                &golden,
                true,
            );
        }
    }
}

#[test]
fn dynamic_option_micro_matches_the_reference_and_leaves_the_fixed_logits_alone() {
    for dir in micro_dirs() {
        let (joint, joint_golden) = joint_head(&dir);
        let golden = Golden::open(&dir.join("dynamic_option_micro_golden.json"));
        let head = DynamicOptionHead::from_safetensors(&read(
            &dir.join("dynamic_option_micro.safetensors"),
        ))
        .unwrap();
        let seq = joint_golden.dim("L");
        let hidden = floats(&joint_golden.hex("hidden_f32_hex"));
        let questions = floats(&golden.hex("question_vecs_f32_hex"));
        let options = floats(&golden.hex("option_vecs_f32_hex"));
        let k_options = golden.dim("K");

        let pass = joint.forward(&hidden, seq).unwrap();
        let fixed_before = bits(pass.logits());
        let scores = head
            .score_options_with_q8(&joint, &pass, &questions, &options, k_options, &ScalarQ8)
            .unwrap();
        let want_bits = bits(&scores);
        assert_eq!(scores.len(), 2 * k_options);
        for threads in THREADS {
            let threaded = head
                .score_options_with_exec(
                    &joint,
                    &pass,
                    &questions,
                    &options,
                    k_options,
                    &ScalarQ8,
                    &Threads(threads),
                )
                .unwrap();
            assert_eq!(bits(&threaded), want_bits, "{threads} threads");
        }
        // Isolation: the fixed pass's logits are the golden ones before and
        // after the dynamic questions ran, and a fresh fixed pass after them
        // gives the same bits.
        assert_eq!(bits(pass.logits()), fixed_before);
        assert_eq!(fixed_before, joint_golden.hex("logits_f32_hex"));
        let again = joint.forward(&hidden, seq).unwrap();
        assert_eq!(bits(again.logits()), fixed_before);
        // Zero-ULP single-question invariance (M-03): each dynamic question is
        // routed independently (`questions = 1`), so scoring `[Q0]` alone or
        // `[Q1]` alone or `[Q1, Q0]` swapped gives bit-identical scores for
        // each question without cross-question interference.
        let h = joint.hidden();
        let q0_alone = head
            .score_options_with_q8(
                &joint,
                &again,
                &questions[..h],
                &options[..k_options * h],
                k_options,
                &ScalarQ8,
            )
            .unwrap();
        let q1_alone = head
            .score_options_with_q8(
                &joint,
                &again,
                &questions[h..2 * h],
                &options[k_options * h..2 * k_options * h],
                k_options,
                &ScalarQ8,
            )
            .unwrap();
        assert_eq!(bits(&q0_alone), want_bits[..k_options]);
        assert_eq!(bits(&q1_alone), want_bits[k_options..]);
        let swapped_q: Vec<f32> = questions[h..2 * h]
            .iter()
            .chain(&questions[..h])
            .copied()
            .collect();
        let swapped_o: Vec<f32> = options[k_options * h..2 * k_options * h]
            .iter()
            .chain(&options[..k_options * h])
            .copied()
            .collect();
        let swapped = head
            .score_options_with_q8(&joint, &again, &swapped_q, &swapped_o, k_options, &ScalarQ8)
            .unwrap();
        assert_eq!(bits(&swapped[..k_options]), want_bits[k_options..]);
        assert_eq!(bits(&swapped[k_options..]), want_bits[..k_options]);
        assert_eq!(bits(again.logits()), fixed_before);
        let fresh = joint.forward(&hidden, seq).unwrap();
        assert_eq!(bits(fresh.logits()), fixed_before);
    }
}

#[test]
fn joint_field_head_768_matches_the_trained_reference_when_present() {
    let Some((weights, golden)) = b1_support::real_768() else {
        eprintln!("joint_field_head_768: REDEYE_B1_FIXTURES_DIR unset or incomplete; skipped");
        return;
    };
    let golden = Golden::open(&golden);
    let head = JointFieldHead::from_safetensors(&read(&weights), golden.dim("heads")).unwrap();
    assert_eq!((head.hidden(), head.width(), head.ff()), (768, 256, 512));
    let seq = golden.dim("L");
    let hidden = floats(&golden.hex("hidden_f32_hex"));
    let pass = head.forward(&hidden, seq).unwrap();
    check_joint("joint_field_head_768 scalar", &pass, &golden, false);
    for threads in THREADS {
        let pass = head
            .forward_with_exec(&hidden, seq, &ScalarQ8, &Threads(threads))
            .unwrap();
        check_joint(
            &format!("joint_field_head_768 {threads} threads"),
            &pass,
            &golden,
            false,
        );
    }
}

#[test]
fn film_xray_micro_matches_the_reference_and_leaves_the_fixed_logits_alone() {
    for dir in micro_dirs() {
        let (joint, joint_golden) = joint_head(&dir);
        let golden = Golden::open(&dir.join("film_xray_micro_golden.json"));
        let head = FiLMHybridStage3XRayHead::from_safetensors(&read(
            &dir.join("film_xray_micro.safetensors"),
        ))
        .unwrap();
        assert_eq!(
            (head.hidden(), head.width(), head.bottleneck()),
            (golden.dim("H"), golden.dim("D"), golden.dim("bottleneck"))
        );
        let seq = joint_golden.dim("L");
        let hidden = floats(&joint_golden.hex("hidden_f32_hex"));
        let want = golden.hex("token_logits_f32_hex");
        let pass = joint.forward(&hidden, seq).unwrap();
        let fixed = bits(pass.logits());
        let tokens = head
            .score_tokens_with_q8(&hidden, seq, pass.memory(), pass.v1_fields(), &ScalarQ8)
            .unwrap();
        let ulp = max_ulp(&bits(&tokens), &want);
        eprintln!(
            "film_xray_micro: {} token logits max {ulp} ULP",
            tokens.len()
        );
        assert_eq!(bits(&tokens), want, "token logits");
        for threads in THREADS {
            let meter = ScratchMeter::unbounded();
            let pass = joint
                .forward_metered(&hidden, seq, &ScalarQ8, &Threads(threads), &meter)
                .unwrap();
            let threaded = head
                .score_pass_metered(&hidden, &pass, &ScalarQ8, &Threads(threads), &meter)
                .unwrap();
            assert_eq!(bits(&threaded), want, "{threads} threads");
            assert_eq!(
                bits(pass.logits()),
                fixed,
                "{threads} threads: fixed logits"
            );
        }
        // The fixed pass's logits are the golden ones with the X-Ray head
        // run beside them.
        assert_eq!(bits(pass.logits()), joint_golden.hex("logits_f32_hex"));
    }
}

#[test]
fn certified_tanh_saturates_exactly_and_is_odd_by_construction() {
    assert_eq!(certified_tanh(10.0).unwrap(), 1.0);
    assert_eq!(certified_tanh(-10.0).unwrap(), -1.0);
    assert_eq!(certified_tanh(1.0e9).unwrap(), 1.0);
    assert_eq!(certified_tanh(0.0).unwrap().to_bits(), 0);
    assert_eq!(certified_tanh(-0.0).unwrap().to_bits(), 0);
    for x in [1.0e-3_f32, 0.25, 0.5, 1.0, 2.0, 3.5, 9.999] {
        let (pos, neg) = (certified_tanh(x).unwrap(), certified_tanh(-x).unwrap());
        assert_eq!(pos.to_bits(), (-neg).to_bits(), "{x}");
        assert!((f64::from(pos) - f64::from(x).tanh()).abs() < 1e-6, "{x}");
    }
    assert!(certified_tanh(f32::NAN).is_err());
    assert!(certified_tanh(f32::INFINITY).is_err());
}
