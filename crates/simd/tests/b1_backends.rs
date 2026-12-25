//! The version 4 parts on every backend this processor admits: the
//! `RedeyeBaseV1` micro backbone, the joint field head (micro, and the
//! trained 768-wide head when `REDEYE_B1_FIXTURES_DIR` names it), the
//! dynamic option head and the `FiLM` X-Ray head, each against the
//! reference's golden bits at 1 to 16 threads. (A whole version 4 kit is
//! admitted under the detected backend by the command line's kit tests.)
//!
//! A backend the processor does not admit is reported and skipped; the
//! scalar oracle always runs.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::panic,
    clippy::integer_division,
    clippy::cast_precision_loss,
    reason = "fixtures and assertions"
)]

mod b1_support;

use std::path::Path;

use redeye_model::encoder::{EncoderArch, EncoderConfig, WeightLoadMode};
use redeye_model::encoder_bundle::{EncoderLayout, load_redeye_base};
use redeye_model::joint_head::{DynamicOptionHead, JointFieldHead};
use redeye_model::safetensors::ShardSet;
use redeye_model::scratch::ScratchMeter;
use redeye_model::xray::FiLMHybridStage3XRayHead;
use redeye_simd::BestQ8;

use b1_support::{Golden, Threads, bits, floats, max_ulp, micro_dirs, read, real_768};

const THREADS: [usize; 6] = [1, 2, 3, 5, 8, 16];

/// Every backend this processor admits, by name; each refused one is
/// reported.
fn backends() -> Vec<BestQ8> {
    let mut all = vec![BestQ8::scalar()];
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    for (name, backend) in [
        ("avx2", BestQ8::avx2()),
        ("avx512", BestQ8::avx512()),
        ("avx512-vnni", BestQ8::avx512_vnni()),
    ] {
        match backend {
            Ok(backend) => all.push(backend),
            Err(refusal) => eprintln!("{name}: not admitted on this processor ({refusal:?})"),
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    all.push(BestQ8::neon());
    all
}

/// The serial pass and each thread count, by label.
fn runs() -> Vec<(String, Threads)> {
    THREADS
        .iter()
        .map(|&n| (format!("{n} threads"), Threads(n)))
        .collect()
}

fn redeye_base_config(golden: &Golden) -> EncoderConfig {
    let layers = golden.dim("num_layers");
    let every = golden.dim("global_attn_every");
    let radius = golden.dim("local_window") / 2;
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

/// The largest ULP distance seen for one fixture on one backend.
fn report(fixture: &str, backend: BestQ8, values: usize, worst: u64) {
    eprintln!(
        "{fixture} on {}: {values} values, max {worst} ULP over serial and {THREADS:?} threads",
        backend.backend_name()
    );
}

fn joint(dir: &Path) -> (JointFieldHead, Golden) {
    let golden = Golden::open(&dir.join("joint_field_head_micro_golden.json"));
    let head = JointFieldHead::from_safetensors(
        &read(&dir.join("joint_field_head_micro.safetensors")),
        golden.dim("heads"),
    )
    .unwrap();
    (head, golden)
}

#[test]
fn redeye_base_micro_is_bit_exact_on_every_backend() {
    for dir in micro_dirs() {
        let golden = Golden::open(&dir.join("redeye_base_micro_golden.json"));
        let bytes = read(&dir.join("redeye_base_micro.safetensors"));
        let set = ShardSet::single(&bytes).unwrap();
        let model = load_redeye_base(
            &set,
            &EncoderLayout::redeye_base(redeye_base_config(&golden), WeightLoadMode::Q8Only),
        )
        .unwrap();
        let ids = golden.ints("token_ids");
        let want = golden.hex("final_hidden_f32_hex");
        let want_pooled = golden.hex("pooled_f32_hex");
        for backend in backends() {
            let states = model.forward_states_with_q8(&ids, &backend).unwrap();
            let pooled = model.pool_states(&states, ids.len()).unwrap();
            let mut worst =
                max_ulp(&bits(&states), &want).max(max_ulp(&bits(&pooled), &want_pooled));
            assert_eq!(bits(&states), want, "{}", backend.backend_name());
            assert_eq!(bits(&pooled), want_pooled, "{}", backend.backend_name());
            for (label, exec) in runs() {
                let states = model
                    .forward_states_with_exec(&ids, &backend, &exec)
                    .unwrap();
                worst = worst.max(max_ulp(&bits(&states), &want));
                assert_eq!(bits(&states), want, "{} {label}", backend.backend_name());
            }
            report("redeye_base_micro", backend, want.len(), worst);
        }
    }
}

/// The joint head's passes on every backend and run against `golden`'s
/// logits, and, for the micro head, its first memory and field rows.
fn joint_case(fixture: &str, head: &JointFieldHead, golden: &Golden, rows0: bool) {
    let seq = golden.dim("L");
    let hidden = floats(&golden.hex("hidden_f32_hex"));
    let want = golden.hex("logits_f32_hex");
    for backend in backends() {
        let mut worst = 0;
        let mut check = |label: &str, exec: &Threads| {
            let pass = head
                .forward_with_exec(&hidden, seq, &backend, exec)
                .unwrap();
            worst = worst.max(max_ulp(&bits(pass.logits()), &want));
            assert_eq!(
                bits(pass.logits()),
                want,
                "{} {label}",
                backend.backend_name()
            );
            let d = pass.width();
            if rows0 {
                assert_eq!(bits(&pass.memory()[..d]), golden.hex("memory_row0_f32_hex"));
                assert_eq!(bits(&pass.fields()[..d]), golden.hex("fields_row0_f32_hex"));
            } else {
                assert_eq!(
                    bits(&pass.fields()[..8]),
                    golden.hex("fields_row0_prefix8_hex")
                );
            }
        };
        let serial = head.forward_with_q8(&hidden, seq, &backend).unwrap();
        assert_eq!(
            bits(serial.logits()),
            want,
            "{} serial",
            backend.backend_name()
        );
        for (label, exec) in runs() {
            check(&label, &exec);
        }
        report(fixture, backend, want.len(), worst);
    }
}

#[test]
fn joint_field_head_micro_is_bit_exact_on_every_backend() {
    for dir in micro_dirs() {
        let (head, golden) = joint(&dir);
        joint_case("joint_field_head_micro", &head, &golden, true);
    }
}

#[test]
fn joint_field_head_768_is_bit_exact_on_every_backend_when_present() {
    let Some((weights, golden)) = real_768() else {
        eprintln!("joint_field_head_768: REDEYE_B1_FIXTURES_DIR unset or incomplete; skipped");
        return;
    };
    let golden = Golden::open(&golden);
    let head = JointFieldHead::from_safetensors(&read(&weights), golden.dim("heads")).unwrap();
    joint_case("joint_field_head_768", &head, &golden, false);
}

#[test]
fn film_xray_and_dynamic_option_micro_are_bit_exact_on_every_backend() {
    for dir in micro_dirs() {
        let (joint, joint_golden) = joint(&dir);
        let seq = joint_golden.dim("L");
        let hidden = floats(&joint_golden.hex("hidden_f32_hex"));
        let fixed = joint_golden.hex("logits_f32_hex");
        let film_golden = Golden::open(&dir.join("film_xray_micro_golden.json"));
        let film = FiLMHybridStage3XRayHead::from_safetensors(&read(
            &dir.join("film_xray_micro.safetensors"),
        ))
        .unwrap();
        let want_tokens = film_golden.hex("token_logits_f32_hex");
        let dyn_golden = Golden::open(&dir.join("dynamic_option_micro_golden.json"));
        let dynamic = DynamicOptionHead::from_safetensors(&read(
            &dir.join("dynamic_option_micro.safetensors"),
        ))
        .unwrap();
        let questions = floats(&dyn_golden.hex("question_vecs_f32_hex"));
        let options = floats(&dyn_golden.hex("option_vecs_f32_hex"));
        let k_options = dyn_golden.dim("K");
        let want_scores = {
            let ref_pass = joint.forward(&hidden, seq).unwrap();
            bits(
                &dynamic
                    .score_options_with_q8(
                        &joint,
                        &ref_pass,
                        &questions,
                        &options,
                        k_options,
                        &redeye_model::quant_i8::ScalarQ8,
                    )
                    .unwrap(),
            )
        };
        for backend in backends() {
            let (mut film_worst, mut dyn_worst) = (0, 0);
            for (label, exec) in runs() {
                let meter = ScratchMeter::unbounded();
                let pass = joint
                    .forward_metered(&hidden, seq, &backend, &exec, &meter)
                    .unwrap();
                let tokens = film
                    .score_pass_metered(&hidden, &pass, &backend, &exec, &meter)
                    .unwrap();
                film_worst = film_worst.max(max_ulp(&bits(&tokens), &want_tokens));
                assert_eq!(
                    bits(&tokens),
                    want_tokens,
                    "{} {label}",
                    backend.backend_name()
                );
                let scores = dynamic
                    .score_options_with_exec(
                        &joint, &pass, &questions, &options, k_options, &backend, &exec,
                    )
                    .unwrap();
                dyn_worst = dyn_worst.max(max_ulp(&bits(&scores), &want_scores));
                assert_eq!(
                    bits(&scores),
                    want_scores,
                    "{} {label}",
                    backend.backend_name()
                );
                assert_eq!(
                    bits(pass.logits()),
                    fixed,
                    "{} {label}: fixed",
                    backend.backend_name()
                );
            }
            report("film_xray_micro", backend, want_tokens.len(), film_worst);
            report(
                "dynamic_option_micro",
                backend,
                want_scores.len(),
                dyn_worst,
            );
        }
    }
}
