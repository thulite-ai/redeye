//! Thread-count invariance of the encoder pass: every output of
//! `forward_states_with_exec`, `classify_with_exec`,
//! `classify_states_with_exec`, the X-Ray head's `score_tokens_with_exec`
//! and `q8_linear_batch_with_exec` is the serial pass's, bit for bit
//! (`f32::to_bits`), for every partition of the work over 1 to 16 threads.
//! The fixtures are made-up encoders (`bundle_fixture`), in binary32 and in
//! Q8, with local and global attention layers.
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

#[allow(clippy::pedantic, reason = "the reference's fixtures, linted there")]
mod bundle_fixture;

use bundle_fixture::{Gen, SEQUENCES, VOCAB, WIDTHS, encoder, ultra};
use redeye_model::encoder::{EncoderArch, EncoderError};
use redeye_model::exec::{Executor, Serial};
use redeye_model::quant_i8::{Q8Matrix, ScalarQ8, q8_linear_batch_with, q8_linear_batch_with_exec};
use redeye_model::xray::XRaySpanHead;

/// A threaded executor for the test: contiguous runs on scoped threads.
struct Threads(usize);

impl Executor for Threads {
    fn threads(&self) -> usize {
        self.0
    }

    fn for_chunks<T: Send, F>(
        &self,
        output: &mut [T],
        chunk_len: usize,
        work: F,
    ) -> Result<(), EncoderError>
    where
        F: Fn(usize, &mut [T]) -> Result<(), EncoderError> + Sync,
    {
        if chunk_len == 0 {
            return Err(EncoderError::Shape);
        }
        if output.is_empty() {
            return Ok(());
        }
        let chunks = output.len().div_ceil(chunk_len);
        let workers = self.0.min(chunks).max(1);
        let (base, extra) = (chunks / workers, chunks % workers);
        let mut runs = Vec::new();
        let mut rest = output;
        let mut first = 0;
        for w in 0..workers {
            let n = base + usize::from(w < extra);
            let (run, tail) = rest.split_at_mut((n * chunk_len).min(rest.len()));
            runs.push((first, run));
            first += n;
            rest = tail;
        }
        let work = &work;
        std::thread::scope(|scope| {
            let handles: Vec<_> = runs
                .into_iter()
                .map(|(f, run)| scope.spawn(move || work(f, run)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Result<Vec<()>, _>>()
                .map(|_| ())
        })
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn heads_bits(v: &[Vec<f32>]) -> Vec<Vec<u32>> {
    v.iter().map(|h| bits(h)).collect()
}

fn sequences() -> Vec<Vec<u32>> {
    let mut out: Vec<Vec<u32>> = SEQUENCES.iter().map(|s| s.to_vec()).collect();
    // Irregular lengths up to the fixture's ceiling (16).
    for len in [2_usize, 7, 11, 16] {
        out.push(
            (0..len)
                .map(|i| u32::try_from((i * 7 + 3) % VOCAB).unwrap())
                .collect(),
        );
    }
    out
}

#[test]
fn forward_states_are_bit_identical_for_every_thread_count() {
    let mut g = Gen(0x5EED_0001);
    for arch in [EncoderArch::UltraBert, EncoderArch::ModernBert] {
        for w in WIDTHS {
            let f32_model = encoder(&mut g, arch, w);
            let q8_model = f32_model.quantize_to_q8().unwrap();
            for model in [&f32_model, &q8_model] {
                for seq in sequences() {
                    let reference = bits(&model.forward_states_with_q8(&seq, &ScalarQ8).unwrap());
                    assert_eq!(
                        bits(
                            &model
                                .forward_states_with_exec(&seq, &ScalarQ8, &Serial)
                                .unwrap()
                        ),
                        reference
                    );
                    for threads in 1..=16 {
                        let got = model
                            .forward_states_with_exec(&seq, &ScalarQ8, &Threads(threads))
                            .unwrap();
                        assert_eq!(
                            bits(&got),
                            reference,
                            "{arch:?} q8={} len {} threads {threads}",
                            model.is_q8(),
                            seq.len()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn head_logits_and_xray_tokens_from_one_pass_are_the_serial_ones() {
    let mut g = Gen(0x5EED_0002);
    for w in WIDTHS {
        for model in ultra(&mut g, w) {
            let model = model.quantize_to_q8().unwrap();
            let xray = XRaySpanHead::new(
                g.affine(w.hidden),
                g.linear(8, w.hidden, true).to_q8().unwrap(),
                g.linear(3, 8, true),
            )
            .unwrap();
            for seq in sequences() {
                let reference = heads_bits(&model.classify_with_q8(&seq, &ScalarQ8).unwrap());
                let xray_ref = bits(
                    &xray
                        .score_encoder_with_q8(model.encoder(), &seq, &ScalarQ8)
                        .unwrap(),
                );
                for threads in [1_usize, 2, 3, 4, 8, 16] {
                    let exec = Threads(threads);
                    assert_eq!(
                        heads_bits(&model.classify_with_exec(&seq, &ScalarQ8, &exec).unwrap()),
                        reference,
                        "threads {threads}"
                    );
                    let (heads, states) = model
                        .classify_states_with_exec(&seq, &ScalarQ8, &exec)
                        .unwrap();
                    assert_eq!(
                        heads_bits(&heads),
                        reference,
                        "single pass, threads {threads}"
                    );
                    let tokens = xray
                        .score_tokens_with_exec(&states, seq.len(), &ScalarQ8, &exec)
                        .unwrap();
                    assert_eq!(bits(&tokens), xray_ref, "xray, threads {threads}");
                }
            }
        }
    }
}

#[test]
fn one_token_partitioned_by_weight_rows_is_the_serial_product() {
    let mut g = Gen(0x5EED_0003);
    for (rows, cols, seq) in [(130_usize, 24_usize, 1_usize), (257, 33, 1), (300, 8, 3)] {
        let w = g.values(rows * cols, 0.4);
        let m = Q8Matrix::quantize_f32(&w, rows, cols).unwrap();
        let bias = g.values(rows, 0.1);
        let xs = g.values(seq * cols, 1.0);
        let mut reference = vec![0.0_f32; seq * rows];
        q8_linear_batch_with(&ScalarQ8, &m, &xs, seq, Some(&bias), &mut reference).unwrap();
        for threads in 1..=16 {
            let mut out = vec![0.0_f32; seq * rows];
            q8_linear_batch_with_exec(
                &ScalarQ8,
                &m,
                &xs,
                seq,
                Some(&bias),
                &mut out,
                &Threads(threads),
            )
            .unwrap();
            assert_eq!(
                bits(&out),
                bits(&reference),
                "{rows}x{cols} seq {seq} threads {threads}"
            );
        }
    }
}

#[test]
fn a_refusal_is_the_same_for_every_thread_count() {
    let mut g = Gen(0x5EED_0004);
    let model = encoder(&mut g, EncoderArch::UltraBert, WIDTHS[0]);
    for threads in [1_usize, 4] {
        let exec = Threads(threads);
        assert_eq!(
            model.forward_states_with_exec(&[], &ScalarQ8, &exec),
            Err(EncoderError::EmptySequence)
        );
        assert!(matches!(
            model.forward_states_with_exec(&[99], &ScalarQ8, &exec),
            Err(EncoderError::TokenOutOfRange { .. })
        ));
        assert!(matches!(
            model.forward_states_with_exec(&[1; 17], &ScalarQ8, &exec),
            Err(EncoderError::SequenceTooLong { .. })
        ));
    }
    assert_eq!(
        Serial.for_chunks(&mut [0_u8; 4], 0, |_, _| Ok(())),
        Err(EncoderError::Shape)
    );
}
