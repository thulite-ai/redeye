//! `prim::exp` against itself as it stood at 9e3e978e57, before its stage
//! one became table-driven: every one of the 2^32
//! binary32 arguments gives the same bits and none refuses (`--release
//! --ignored`), the digest of all 2^32 results is the base's, and the new
//! stage one holds its error, its table and its deferrals on sweeps that run
//! with the crate's ordinary tests. A latency comparison of `prim::exp`,
//! `ops::softmax` and `prim::silu` against the same functions built on the
//! frozen stage one is recorded as evidence, never claimed as a product
//! number (`--release -- --ignored --nocapture latency`).
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::integer_division,
    reason = "exhaustive sweeps, digests and timings over test vectors"
)]

use std::hint::black_box;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use redeye_core::hash::sha256::Sha256;
use redeye_model::ops;
use redeye_model::prim::{self, Primitive, STAGE1_RELATIVE, round_certified, stage_value};
use redeye_model::refusal::Refusal;
const fn mix64(state: u64) -> u64 {
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// `prim::exp` as it stood at 9e3e978e57 (`crates/native-model/src/prim.rs`
/// lines 383-407 and 629-647 there), its stage one copied verbatim and its
/// stage two taken from today's `stage_value`, which this change leaves
/// alone. Run at the base, the exhaustive test found this copy giving the
/// base's own bits for every argument; the digest it pins was measured
/// there too, so it holds today's results to the base's even if this copy
/// had slipped.
mod at_base {
    use redeye_model::prim::{
        Primitive, STAGE1_RELATIVE, STAGE2_RELATIVE, round_certified, stage_value,
    };

    const EXP_SATURATION: f32 = 150.0;
    const INV_LN2: f64 = f64::from_bits(0x3ff7_1547_652b_82fe);
    const LN2_HI32: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
    const LN2_LO32: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
    const EXP1_TERMS: u32 = 14;

    fn pow2(k: i32) -> f64 {
        f64::from_bits(u64::from((k + 1023).cast_unsigned()) << 52)
    }

    fn nearest(v: f64) -> i32 {
        (if v < 0.0 { v - 0.5 } else { v + 0.5 }) as i32
    }

    /// The base's `stages::exp_binary64`: fourteen nested Taylor terms, each
    /// with a division.
    pub(super) fn stage_one(x: f32) -> f64 {
        let xf = f64::from(x);
        let k = nearest(xf * INV_LN2);
        let kf = f64::from(k);
        let r = (xf - kf * LN2_HI32) - kf * LN2_LO32;
        let mut t = 1.0;
        for n in (1..=EXP1_TERMS).rev() {
            t = 1.0 + r * t / f64::from(n);
        }
        t * pow2(k)
    }

    fn certify_signed(hi: f64, lo: f64, relative: f64) -> Option<f32> {
        if hi < 0.0 {
            round_certified(-hi, -lo, -hi * relative).map(|r| -r)
        } else {
            round_certified(hi, lo, hi * relative)
        }
    }

    /// The base's `prim::exp`: its result (`None` for a refusal) and whether
    /// stage two decided it.
    pub(super) fn exp(x: f32) -> (Option<f32>, bool) {
        if x.is_nan() {
            return (Some(f32::NAN), false);
        }
        if x > EXP_SATURATION {
            return (Some(f32::INFINITY), false);
        }
        if x < -EXP_SATURATION {
            return (Some(0.0), false);
        }
        if x == 0.0 {
            return (Some(1.0), false);
        }
        if let Some(r) = certify_signed(stage_one(x), 0.0, STAGE1_RELATIVE) {
            return (Some(r), false);
        }
        let second = stage_value(Primitive::Exp, 2, x)
            .and_then(|(hi, lo)| certify_signed(hi, lo, STAGE2_RELATIVE));
        (second, true)
    }

    /// `x / (1 + exp(-x))` on the base's exp.
    pub(super) fn silu(x: f32) -> Option<f32> {
        Some(x / (1.0 + exp(-x).0?))
    }

    /// `ops::softmax` on the base's exp: first maximum, `exp(s - max)`,
    /// ascending sum, then each divided by the sum.
    pub(super) fn softmax(scores: &mut [f32]) -> Option<()> {
        let mut max: Option<f32> = None;
        for v in scores.iter() {
            if max.is_none_or(|m| *v > m) {
                max = Some(*v);
            }
        }
        let Some(max) = max else { return Some(()) };
        let mut sum = 0.0_f32;
        for v in scores.iter_mut() {
            *v = exp(*v - max).0?;
            sum += *v;
        }
        for v in scores.iter_mut() {
            *v /= sum;
        }
        Some(())
    }
}

/// SHA-256 over the 256 digests, in order, of each 2^24-argument block's
/// results (each result's bits, little-endian), all 2^32 arguments, of
/// `prim::exp` at 9e3e978e57: MEASURED there by this file, and the bits every
/// later `prim::exp` must reproduce.
const BASE_DIGEST: &str = "1504410ca3d7087583f44605a63b2cfaf40cc4361f0ec7e01d7fec2226e33032";

const BLOCK_LOG2: u32 = 24;
const BLOCKS: u32 = 1 << (32 - BLOCK_LOG2);

/// One block's share of the exhaustive comparison.
#[derive(Default)]
struct Tally {
    /// Arguments both stages evaluate (all but NaN, zero and |x| > 150).
    evaluated: u64,
    /// Arguments the base's stage one deferred to stage two.
    base_deferred: u64,
    /// Arguments today's stage one defers.
    head_deferred: u64,
    /// Arguments both defer.
    both_deferred: u64,
    /// Today's refusals.
    refused: u64,
    /// The base's refusals.
    base_refused: u64,
    /// Arguments whose bits differ from the base's, the first few kept.
    differ: u64,
    first_differ: Vec<(u32, Option<u32>, Option<u32>)>,
    /// The block's digest of today's result bits.
    digest: [u8; 32],
}

fn exhaust_block(block: u32) -> Tally {
    let mut tally = Tally::default();
    let mut hasher = Sha256::new();
    let mut buffer: Vec<u8> = Vec::with_capacity(1 << 14);
    let start = block << BLOCK_LOG2;
    for i in 0..(1_u32 << BLOCK_LOG2) {
        let b = start | i;
        let x = f32::from_bits(b);
        let head = prim::exp(x);
        if let Err(refusal) = head {
            assert_eq!(
                refusal,
                Refusal::NumericPrimitiveUnresolved {
                    primitive: Primitive::Exp,
                    argument: b
                }
            );
            tally.refused += 1;
        }
        let head = head.ok();
        let (base, base_second) = at_base::exp(x);
        if base.is_none() {
            tally.base_refused += 1;
        }
        let head_bits = head.map(f32::to_bits);
        let base_bits = base.map(f32::to_bits);
        if head_bits != base_bits {
            tally.differ += 1;
            if tally.first_differ.len() < 8 {
                tally.first_differ.push((b, head_bits, base_bits));
            }
        }
        if let Some((hi, lo)) = stage_value(Primitive::Exp, 1, x) {
            tally.evaluated += 1;
            let head_second = round_certified(hi, lo, hi * STAGE1_RELATIVE).is_none();
            tally.head_deferred += u64::from(head_second);
            tally.base_deferred += u64::from(base_second);
            tally.both_deferred += u64::from(head_second && base_second);
        }
        buffer.extend_from_slice(&head_bits.unwrap_or(0).to_le_bytes());
        if buffer.len() == buffer.capacity() {
            hasher.update(&buffer);
            buffer.clear();
        }
    }
    hasher.update(&buffer);
    tally.digest = hasher.finalize();
    tally
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::new(), |mut s, b| {
        write!(s, "{b:02x}").unwrap();
        s
    })
}

#[test]
#[ignore = "exhaustive: run with --release -- --ignored --nocapture"]
fn exp_gives_the_bases_bits_for_every_binary32() {
    // Every binary32, NaNs, infinities, zeros and subnormals included, in
    // 256 blocks shared out to the host's threads (at most eight): today's
    // prim::exp gives the bits of the base's, neither ever refuses, the
    // digest of today's results is the one measured at the base, and today's
    // stage one defers exactly the arguments the base's did (1,531, the
    // same set: as many as either, all of them both).
    let threads = std::thread::available_parallelism()
        .map_or(4, usize::from)
        .min(8);
    let next = AtomicU32::new(0);
    let started = Instant::now();
    let mut tallies: Vec<(u32, Tally)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let block = next.fetch_add(1, Ordering::Relaxed);
                        if block >= BLOCKS {
                            break mine;
                        }
                        mine.push((block, exhaust_block(block)));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().unwrap())
            .collect()
    });
    let elapsed = started.elapsed();
    tallies.sort_by_key(|(block, _)| *block);
    assert_eq!(tallies.len(), BLOCKS as usize);
    let mut hasher = Sha256::new();
    let mut total = Tally::default();
    for (_, t) in &tallies {
        hasher.update(&t.digest);
        total.evaluated += t.evaluated;
        total.base_deferred += t.base_deferred;
        total.head_deferred += t.head_deferred;
        total.both_deferred += t.both_deferred;
        total.refused += t.refused;
        total.base_refused += t.base_refused;
        total.differ += t.differ;
        total.first_differ.extend(t.first_differ.iter().copied());
    }
    let digest = hex(&hasher.finalize());
    println!(
        "summary exp: 4294967296 arguments in {:.1} s on {threads} threads; {} evaluated; \
         stage one deferred {} today, {} at the base, {} both; refused {} today, {} at the base; \
         {} differ from the base",
        elapsed.as_secs_f64(),
        total.evaluated,
        total.head_deferred,
        total.base_deferred,
        total.both_deferred,
        total.refused,
        total.base_refused,
        total.differ
    );
    println!("digest exp {digest}");
    assert_eq!(
        total.differ, 0,
        "first differences (x, today, base): {:08x?}",
        total.first_differ
    );
    assert_eq!(total.refused, 0);
    assert_eq!(total.base_refused, 0);
    assert_eq!(digest, BASE_DIGEST, "the base's digest");
    assert_eq!(
        (total.head_deferred, total.base_deferred),
        (total.both_deferred, total.both_deferred)
    );
    assert_eq!(total.both_deferred, 1_531);
}

/// Arguments for a sweep of exp's evaluated domain: random bits over every
/// binade up to 2^7 (both signs), then the arguments softmax and silu feed
/// it most, uniform on [-30, 30], then every seam of the table's reduction
/// (k ln2 / 64 for each |k| <= 13,850, three arguments around each) on a
/// stride.
fn sweep(n: u64) -> Vec<f32> {
    let mut xs: Vec<f32> = (0..n)
        .map(|i| {
            let r = mix64(i ^ 0xe4b0);
            let field = (r >> 40) as u32 % 134;
            f32::from_bits(((r as u32) & 0x807f_ffff) | (field << 23))
        })
        .collect();
    xs.extend((0..n).map(|i| {
        let u = (mix64(i ^ 0x50f7) >> 11) as f64 / (1_u64 << 53) as f64;
        (-30.0 + 60.0 * u) as f32
    }));
    for k in (-13_850_i32..=13_850).step_by(7) {
        let seam = (f64::from(k) * core::f64::consts::LN_2 / 64.0) as f32;
        for d in [-1_i32, 0, 1] {
            xs.push(f32::from_bits(seam.to_bits().wrapping_add_signed(d)));
        }
    }
    xs.retain(|x| stage_value(Primitive::Exp, 1, *x).is_some());
    xs
}

#[test]
fn exp_stage_one_stays_below_2_to_the_minus_50() {
    // The claim is 2^-44 (STAGE1_RELATIVE), the argued bound about 2^-51.5:
    // the table's and the final sum's roundings (2^-53 each), the degree-5
    // truncation (below 2^-54.6) and the rest below 2^-58. On the sweep,
    // stage one against stage two (2^-90) stays below 2^-50; its worst is
    // printed beside the base's fourteen-term stage one's.
    let bound = STAGE1_RELATIVE / 64.0;
    let mut worst = (0.0_f64, 0_u32);
    let mut base_worst = 0.0_f64;
    for x in sweep(120_000) {
        let (h1, l1) = stage_value(Primitive::Exp, 1, x).unwrap();
        let (h2, l2) = stage_value(Primitive::Exp, 2, x).unwrap();
        let v = h2 + l2;
        let err = ((h1 + l1 - h2) - l2).abs() / v;
        assert!(
            err <= bound,
            "exp({:08x}): stage one {h1:e} vs {v:e}, {err:e}",
            x.to_bits()
        );
        if err > worst.0 {
            worst = (err, x.to_bits());
        }
        base_worst = base_worst.max(((at_base::stage_one(x) - h2) - l2).abs() / v);
    }
    println!(
        "worst exp stage one: 2^{:.2} at {:08x} (the base's 2^{:.2})",
        worst.0.log2(),
        worst.1,
        base_worst.log2()
    );
}

#[test]
fn exp_stage_one_values_are_the_table_and_polynomial() {
    // A digest of today's stage-one bits over the sweep: the 64-entry table
    // and the four Taylor coefficients, and the order of every operation,
    // are fixed, and changing any of them, even by one unit in the last
    // place (well inside the 2^-44 claim, so no rounding test could see
    // it), changes this on purpose.
    let mut digest = 0_u64;
    for x in sweep(20_000) {
        let (hi, lo) = stage_value(Primitive::Exp, 1, x).unwrap();
        assert_eq!(lo, 0.0);
        digest = mix64(digest ^ hi.to_bits());
    }
    assert_eq!(
        digest, 0x8d02_f551_39d4_79bd,
        "exp stage-one digest {digest:#018x}"
    );
}

#[test]
fn exp_stage_one_defers_as_rarely_as_the_bases() {
    // Wherever today's stage one certifies, the result is the base's; it
    // defers on no more than about the share the base did (both carry the
    // same 2^-44 claim, so the deferral bands are the same width and only
    // values right at a band's edge can move), and never on so many that
    // stage two would become the common path.
    let mut head_deferred = 0_u32;
    let mut base_deferred = 0_u32;
    let xs = sweep(120_000);
    for &x in &xs {
        let (hi, lo) = stage_value(Primitive::Exp, 1, x).unwrap();
        let head = round_certified(hi, lo, hi * STAGE1_RELATIVE);
        let (base, base_second) = at_base::exp(x);
        if let Some(r) = head {
            assert_eq!(
                Some(r.to_bits()),
                base.map(f32::to_bits),
                "{:08x}",
                x.to_bits()
            );
        } else {
            head_deferred += 1;
        }
        base_deferred += u32::from(base_second);
        assert_eq!(
            prim::exp(x).ok().map(f32::to_bits),
            base.map(f32::to_bits),
            "{:08x}",
            x.to_bits()
        );
    }
    println!(
        "exp sweep: {} arguments, {head_deferred} deferred today, {base_deferred} at the base",
        xs.len()
    );
    assert!(head_deferred <= base_deferred + base_deferred / 4 + 4);
    assert!((xs.len() as u32) > 10_000 * head_deferred.max(1));
}

#[test]
fn exp_special_values_and_the_reductions_edges() {
    // The guards, unchanged, and the arguments where the table's index or
    // the power of two changes: every k ln2 / 64 up to |k| = 128 and its
    // neighbours, the saturation edges, the subnormals and the arguments
    // whose result is the least or greatest finite binary32.
    let bits = |x: f32| prim::exp(x).map(f32::to_bits).ok();
    assert!(prim::exp(f32::NAN).unwrap().is_nan());
    assert_eq!(bits(f32::INFINITY), Some(f32::INFINITY.to_bits()));
    assert_eq!(bits(f32::NEG_INFINITY), Some(0));
    assert_eq!(bits(0.0), Some(1.0_f32.to_bits()));
    assert_eq!(bits(-0.0), Some(1.0_f32.to_bits()));
    let mut xs = vec![
        150.0_f32,
        -150.0,
        f32::from_bits(0x4316_0001),
        f32::from_bits(0xc316_0001),
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        // ln f32::MAX's two sides, ln 2^-150's (the last argument that
        // rounds up to the least subnormal), ln 2^-149's and ln 2^-126's.
        f32::from_bits(0x42b1_7218),
        f32::from_bits(0x42b1_7219),
        f32::from_bits(0xc2cf_f1b4),
        f32::from_bits(0xc2cf_f1b5),
        f32::from_bits(0xc2ce_8ed0),
        f32::from_bits(0xc2ce_8ed1),
        f32::from_bits(0xc2ae_ac50),
        f32::from_bits(0xc2ae_ac51),
    ];
    for k in -128_i32..=128 {
        let seam = (f64::from(k) * core::f64::consts::LN_2 / 64.0) as f32;
        for d in -2_i32..=2 {
            xs.push(f32::from_bits(seam.to_bits().wrapping_add_signed(d)));
        }
    }
    for x in xs {
        assert_eq!(
            bits(x),
            at_base::exp(x).0.map(f32::to_bits),
            "exp({:08x})",
            x.to_bits()
        );
    }
}

/// Nanoseconds per call of `base` and of `head`, each the median of `runs`
/// timed passes of `n` calls, the two passes alternating so that a change in
/// the host's load falls on both alike; also the least pass of each.
fn alternating(runs: usize, n: usize, mut base: impl FnMut(), mut head: impl FnMut()) -> [f64; 4] {
    let time = |f: &mut dyn FnMut()| {
        let start = Instant::now();
        f();
        start.elapsed().as_nanos()
    };
    let mut b = Vec::with_capacity(runs);
    let mut h = Vec::with_capacity(runs);
    for _ in 0..runs {
        b.push(time(&mut base));
        h.push(time(&mut head));
    }
    b.sort_unstable();
    h.sort_unstable();
    let per = |t: u128| t as f64 / n as f64;
    [per(b[runs / 2]), per(h[runs / 2]), per(b[0]), per(h[0])]
}

fn uniform(seed: u64, n: usize, lo: f64, hi: f64) -> Vec<f32> {
    (0..n as u64)
        .map(|i| {
            let u = (mix64(i ^ seed) >> 11) as f64 / (1_u64 << 53) as f64;
            (lo + (hi - lo) * u) as f32
        })
        .collect()
}

fn row(name: &str, [base, head, base_least, head_least]: [f64; 4]) {
    println!(
        "latency\t{name}\tbase_ns={base:.2}\thead_ns={head:.2}\tspeedup={:.2}\tleast_base_ns={base_least:.2}\tleast_head_ns={head_least:.2}",
        base / head
    );
}

#[test]
#[ignore = "latency evidence: run with --release -- --ignored --nocapture latency"]
fn latency_of_exp_softmax_and_silu_against_the_base() {
    // Today's prim::exp, prim::silu and ops::softmax against the same
    // functions built on the base's frozen stage one, in one binary, on one
    // thread, each output compared bit for bit first. softmax's rows are the
    // Redeye encoders' sequence lengths (41, 434 and 471 tokens, one row per
    // query), its scores uniform on [-12, 12]; silu's arguments uniform on
    // [-8, 8]; exp's on [-30, 0] (what softmax feeds it) and over the whole
    // evaluated range [-87, 88]. Medians of 101 alternating passes, per call
    // (per row for softmax). Not pinned to a core, and the host is shared:
    // evidence of where the time goes only.
    const N: usize = 1 << 16;
    const RUNS: usize = 101;
    for (name, lo, hi) in [("exp [-30,0]", -30.0, 0.0), ("exp [-87,88]", -87.0, 88.0)] {
        let xs = uniform(0x1e57, N, lo, hi);
        for &x in &xs {
            assert_eq!(
                prim::exp(x).ok().map(f32::to_bits),
                at_base::exp(x).0.map(f32::to_bits)
            );
        }
        let t = alternating(
            RUNS,
            N,
            || {
                for &x in &xs {
                    black_box(at_base::exp(black_box(x)).0.unwrap());
                }
            },
            || {
                for &x in &xs {
                    black_box(prim::exp(black_box(x)).unwrap());
                }
            },
        );
        row(name, t);
    }
    let xs = uniform(0x5170, N, -8.0, 8.0);
    for &x in &xs {
        assert_eq!(
            prim::silu(x).ok().map(f32::to_bits),
            at_base::silu(x).map(f32::to_bits)
        );
    }
    let t = alternating(
        RUNS,
        N,
        || {
            for &x in &xs {
                black_box(at_base::silu(black_box(x)).unwrap());
            }
        },
        || {
            for &x in &xs {
                black_box(prim::silu(black_box(x)).unwrap());
            }
        },
    );
    row("silu [-8,8]", t);
    for len in [41_usize, 434, 471] {
        let rows = (N / len).max(8);
        let scores = uniform(0x50f7 ^ len as u64, rows * len, -12.0, 12.0);
        let mut a = scores.clone();
        let mut b = scores.clone();
        for (ra, rb) in a.chunks_mut(len).zip(b.chunks_mut(len)) {
            ops::softmax(ra).unwrap();
            at_base::softmax(rb).unwrap();
        }
        assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()));
        let t = alternating(
            RUNS,
            rows,
            || {
                b.copy_from_slice(&scores);
                for r in b.chunks_mut(len) {
                    at_base::softmax(black_box(r)).unwrap();
                }
                black_box(&b);
            },
            || {
                a.copy_from_slice(&scores);
                for r in a.chunks_mut(len) {
                    ops::softmax(black_box(r)).unwrap();
                }
                black_box(&a);
            },
        );
        row(&format!("softmax row of {len}"), t);
    }
}
