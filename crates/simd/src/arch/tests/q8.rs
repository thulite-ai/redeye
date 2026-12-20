//! The AVX-512BW and AVX-512 VNNI Q8 backends against the scalar oracle
//! (`ScalarQ8`, `q8_linear`, `q8_linear_batch_with`): the exact `i32` sum at
//! every tail and boundary up to `Q8_COLS_MAX` and at the extremes of `i8`,
//! every 4-row tile remainder, 4x4 batched GEMM, operands flush against an
//! inaccessible page, refusals before any kernel, MXCSR at every entry point,
//! and certified AVX-512F elementwise kernels.

use std::vec;
use std::vec::Vec;

use redeye_model::encoder::EncoderError;
use redeye_model::profile::MXCSR;
use redeye_model::quant_i8::{
    LinearLayer, Q8Kernels, Q8Matrix, ScalarQ8, q8_dot_i32, q8_linear_batch_with, q8_linear_with,
};
use redeye_model::refusal::{KernelFault, Refusal};

#[cfg(target_os = "linux")]
use super::guard::Guarded;
use super::q8_common::{
    Counted, bytes, check_dot, check_matmat, check_matvec, check_refusals, q8_bytes, tile_rows,
};
use super::{Draw, admitted, admitted_avx2, bits};
use crate::arch::dispatch::{MXCSR_STICKY, read_mxcsr_avx2};
use crate::arch::{q8_avx512, q8_avx512_elem, q8_avx512_vnni};
use crate::{Avx512Q8, Avx512VnniQ8};

fn avx() -> Avx512Q8 {
    Avx512Q8::from_admitted(admitted())
}

#[test]
#[ignore = "AVX-512 row: run with --ignored on an x86-64 AVX-512 host"]
fn the_q8_dot_product_is_the_scalars_at_every_tail_boundary_and_extreme() {
    let k = avx();
    assert_eq!(k.name(), "avx512bw-q8");
    assert_eq!(k.enter(), Ok(()));
    check_dot(&k, 0x0951_0001);
}

#[test]
#[ignore = "AVX-512 row: run with --ignored on an x86-64 AVX-512 host"]
fn the_q8_dot_product_refuses_before_any_kernel() {
    check_refusals(&avx());
}

#[test]
#[ignore = "AVX-512 row: run with --ignored on an x86-64 AVX-512 host"]
fn matvec_and_q8_linear_are_the_scalars_over_every_tile_remainder() {
    check_matvec(&avx(), 0x0951_0002, &tile_rows());
}

#[test]
#[cfg(target_os = "linux")]
#[ignore = "AVX-512 row: run with --ignored on an x86-64 AVX-512 host"]
fn the_dot_product_reads_no_byte_past_either_operand() {
    let k = avx();
    let mut d = Draw::new(0x0951_0003);
    for n in 1..=130 {
        let a = Guarded::of(&bytes(&mut d, n));
        let b = Guarded::of(&bytes(&mut d, n));
        let want = q8_dot_i32(a.slice(), b.slice()).unwrap();
        assert_eq!(k.q8_dot_i32(a.slice(), b.slice()), Ok(want), "{n}");
    }
}

#[test]
#[cfg(target_os = "linux")]
#[ignore = "AVX-512 row: run with --ignored on an x86-64 AVX-512 host"]
fn the_matvec_kernel_reads_no_byte_past_its_vector_or_its_matrix() {
    let _ = admitted();
    let mut d = Draw::new(0x0951_0004);
    for rows in 1..=9 {
        for cols in 1..=67 {
            let w = bytes(&mut d, rows * cols);
            let weights = Guarded::of(&w);
            let xq = Guarded::of(&bytes(&mut d, cols));
            let mut acc = Guarded::of(&vec![i32::MIN; rows]);
            let want: Vec<i32> = w
                .chunks_exact(cols)
                .map(|row| q8_dot_i32(xq.slice(), row).unwrap())
                .collect();
            // SAFETY: `admitted()` above proved this processor's AVX-512F and
            // AVX-512BW and their register state; `xq` is `cols` long,
            // `weights` `rows * cols` and `acc` `rows`, as `matvec` requires.
            unsafe { q8_avx512::matvec(weights.slice(), cols, xq.slice(), acc.slice_mut()) };
            assert_eq!(acc.slice(), want.as_slice(), "{rows}x{cols}");
            // The last row alone, flush against the page, through `dot`.
            let last = &weights.slice()[(rows - 1) * cols..];
            // SAFETY: admitted (above); `last` and `xq` are both `cols` long.
            let got = unsafe { q8_avx512::dot(xq.slice(), last) };
            assert_eq!(got, want[rows - 1], "{rows}x{cols}");
        }
    }
}

#[test]
fn the_byte_mask_covers_exactly_the_first_n_lanes() {
    for n in 0..=200 {
        let m = q8_avx512::mask64(n);
        assert_eq!(m.count_ones() as usize, n.min(64), "{n}");
        assert_eq!(m.trailing_ones() as usize, n.min(64), "{n}");
    }
    assert_eq!(q8_avx512::mask64(0), 0);
    assert_eq!(q8_avx512::mask64(63), u64::MAX >> 1);
    assert_eq!(q8_avx512::mask64(64), u64::MAX);
    assert_eq!(q8_avx512::mask64(usize::MAX), u64::MAX);
}

#[test]
fn the_f32_mask_covers_exactly_the_first_n_lanes() {
    for n in 0..=64 {
        let m = q8_avx512::mask16(n);
        assert_eq!(m.count_ones() as usize, n.min(16), "{n}");
        assert_eq!(m.trailing_ones() as usize, n.min(16), "{n}");
    }
    assert_eq!(q8_avx512::mask16(0), 0);
    assert_eq!(q8_avx512::mask16(15), u16::MAX >> 1);
    assert_eq!(q8_avx512::mask16(16), u16::MAX);
    assert_eq!(q8_avx512::mask16(usize::MAX), u16::MAX);
}

// ---------------------------------------------------------------------------
// MXCSR at every entry point.
// ---------------------------------------------------------------------------

/// MXCSR set to a value for this guard's life, restored on drop (a failed
/// assertion included).
pub(super) struct Mxcsr {
    saved: u32,
}

fn load_mxcsr(v: u32) {
    // SAFETY: `admitted_avx2()` proved SSE before any guard exists; LDMXCSR
    // reads 4 bytes from `v`, a live local, and no value loaded sets a
    // reserved bit.
    unsafe {
        core::arch::asm!("ldmxcsr [{}]", in(reg) &raw const v, options(nostack, readonly));
    }
}

impl Mxcsr {
    pub(super) fn set(value: u32) -> Mxcsr {
        let saved = read_mxcsr_avx2(admitted_avx2());
        load_mxcsr(value);
        Mxcsr { saved }
    }
}

impl Drop for Mxcsr {
    fn drop(&mut self) {
        load_mxcsr(self.saved);
    }
}

/// `f` under MXCSR `value`, restored before the result is returned.
pub(super) fn under<T>(value: u32, f: impl FnOnce() -> T) -> T {
    let _guard = Mxcsr::set(value);
    f()
}

/// Every floating-point entry point through `k` refuses each changed MXCSR
/// control bit as `Kernel`, before any other check (a malformed request
/// included), and ignores the sticky flags.
pub(super) fn check_mxcsr_at_every_entry<K: Q8Kernels>(k: &K, seed: u64) {
    let mut d = Draw::new(seed);
    let w = d.moderates(9 * 70, 1.0);
    let m = Q8Matrix::quantize_f32(&w, 9, 70).unwrap();
    let layer_f32 = LinearLayer::f32(w, None, 9, 70).unwrap();
    let layer_q8 = layer_f32.to_q8().unwrap();
    let x = d.moderates(70, 1.0);
    let xs = d.moderates(3 * 70, 1.0);
    assert_eq!(k.enter(), Ok(()));
    for value in [
        MXCSR | 0x8000,  // flush to zero
        MXCSR | 0x0040,  // denormals are zero
        MXCSR | 0x2000,  // round down
        MXCSR | 0x4000,  // round up
        MXCSR | 0x6000,  // round toward zero
        MXCSR & !0x0080, // invalid-operation exceptions unmasked
    ] {
        let want = Err(EncoderError::Kernel(Refusal::KernelUnavailable(
            KernelFault::Mxcsr { found: value },
        )));
        assert_eq!(under(value, || k.enter()), want, "{value:#x}");
        let mut out = vec![0.0; 9];
        assert_eq!(
            under(value, || q8_linear_with(k, &m, &x, None, &mut out)),
            want,
            "{value:#x}"
        );
        // Refused before the shapes: a malformed request is still `Kernel`.
        assert_eq!(
            under(value, || q8_linear_with(k, &m, &x[..69], None, &mut out)),
            want,
            "{value:#x}"
        );
        assert_eq!(
            under(value, || q8_linear_with(k, &m, &x, Some(&x[..3]), &mut out)),
            want,
            "{value:#x}"
        );
        let mut out_batch = vec![0.0; 3 * 9];
        assert_eq!(
            under(value, || q8_linear_batch_with(
                k,
                &m,
                &xs,
                3,
                None,
                &mut out_batch
            )),
            want,
            "{value:#x}"
        );
        for layer in [&layer_q8, &layer_f32] {
            assert_eq!(
                under(value, || layer.forward_with_q8(k, &x, &mut out)),
                want,
                "{value:#x}"
            );
            assert_eq!(
                under(value, || layer.forward_batch_with_q8(
                    k,
                    &xs,
                    3,
                    &mut out_batch
                )),
                want,
                "{value:#x}"
            );
        }
        let mut gate = vec![1.0_f32; 16];
        let up = vec![1.0_f32; 16];
        assert_eq!(
            under(value, || k.silu_mul_slice(&mut gate, &up)),
            want,
            "{value:#x}"
        );
        // Refused before shape mismatch on silu_mul_slice.
        assert_eq!(
            under(value, || k.silu_mul_slice(&mut gate, &up[..15])),
            want,
            "{value:#x}"
        );
        let mut scores = vec![0.5_f32; 16];
        assert_eq!(
            under(value, || k.softmax_slice(&mut scores)),
            want,
            "{value:#x}"
        );
    }
    // The sticky exception flags are ignored, and change no bit.
    let sticky = MXCSR | MXCSR_STICKY;
    assert_eq!(under(sticky, || k.enter()), Ok(()));
    let mut want_lin = vec![0.0; 9];
    q8_linear_with(&ScalarQ8, &m, &x, None, &mut want_lin).unwrap();
    let mut got_lin = vec![f32::NAN; 9];
    under(sticky, || q8_linear_with(k, &m, &x, None, &mut got_lin)).unwrap();
    assert_eq!(bits(&got_lin), bits(&want_lin));
    let mut want_batch = vec![0.0; 3 * 9];
    q8_linear_batch_with(&ScalarQ8, &m, &xs, 3, None, &mut want_batch).unwrap();
    let mut got_batch = vec![f32::NAN; 3 * 9];
    under(sticky, || {
        q8_linear_batch_with(k, &m, &xs, 3, None, &mut got_batch)
    })
    .unwrap();
    assert_eq!(bits(&got_batch), bits(&want_batch));
    assert_eq!(k.enter(), Ok(()), "restored");
}

#[test]
#[ignore = "AVX-512 row: run with --ignored on an x86-64 AVX-512 host"]
fn every_entry_point_refuses_a_changed_mxcsr_and_ignores_the_sticky_flags() {
    check_mxcsr_at_every_entry(&avx(), 0x0951_0300);
}

#[test]
#[ignore = "AVX-512 row: run with --ignored on an x86-64 AVX-512 host"]
fn the_backend_is_admitted_from_cpuid() {
    let k = Avx512Q8::new().unwrap();
    assert_eq!(k.admitted(), admitted());
    assert_eq!(Avx512Q8::from_admitted(k.admitted()), k);
}

#[test]
#[ignore = "AVX-512 row: run with --ignored on an x86-64 AVX-512 host"]
fn avx512bw_matmat_is_the_scalars_at_every_tile_and_tail() {
    check_matmat(&avx(), 0x0951_0400);
}

#[test]
#[ignore = "AVX-512 VNNI row: run with --ignored on an x86-64 AVX-512 VNNI host"]
fn avx512vnni_dot_matvec_matmat_and_mxcsr_are_the_scalars_bit_for_bit() {
    let host_has_vnni = (crate::dispatch::read_cpu().leaf7_ecx & (1_u32 << 11)) != 0;
    if !host_has_vnni {
        assert!(Avx512VnniQ8::new().is_err());
        return;
    }
    let k = Avx512VnniQ8::new().expect("AVX-512 VNNI admitted on VNNI-capable host");
    assert_eq!(k.name(), "avx512vnni-q8");
    assert_eq!(Avx512VnniQ8::from_admitted(k.admitted()), k);
    assert_eq!(k.enter(), Ok(()));
    check_dot(&k, 0x0951_0501);
    check_refusals(&k);
    check_matvec(&k, 0x0951_0502, &tile_rows());
    let counted = Counted::new(k);
    check_matmat(&counted, 0x0951_0503);
    assert!(counted.take() > 0);
    check_mxcsr_at_every_entry(&k, 0x0951_0506);
}

#[test]
#[cfg(target_os = "linux")]
#[ignore = "AVX-512 VNNI row: run with --ignored on an x86-64 AVX-512 VNNI host"]
fn avx512vnni_matmat_reads_no_byte_past_operands() {
    let host_has_vnni = (crate::dispatch::read_cpu().leaf7_ecx & (1_u32 << 11)) != 0;
    if !host_has_vnni {
        assert!(Avx512VnniQ8::new().is_err());
        return;
    }
    let k = Avx512VnniQ8::new().expect("AVX-512 VNNI admitted on VNNI-capable host");
    let mut d = Draw::new(0x0951_0507);
    for seq in [1_usize, 3, 4, 5, 6, 7, 12, 13] {
        for rows in [1_usize, 3, 4, 5, 7, 8, 9] {
            for cols in [1_usize, 63, 64, 65] {
                let w = q8_bytes(&mut d, rows * cols);
                let x = q8_bytes(&mut d, seq * cols);
                let weights = Guarded::of(&w);
                let xq = Guarded::of(&x);
                let mut acc = Guarded::of(&vec![i32::MIN; seq * rows]);
                let m = Q8Matrix::from_parts(w.clone(), vec![1.0; rows], rows, cols).unwrap();
                let sums = Guarded::of(m.row_sums_128());
                let mut want = vec![0_i32; seq * rows];
                ScalarQ8.q8_matmat_i32(&m, &x, seq, &mut want).unwrap();
                // SAFETY: `k` was admitted via `Avx512VnniQ8::new()` above;
                // `weights`, `sums`, `xq`, and `acc` match `rows * cols`, `rows`, `seq * cols`, `seq * rows`.
                unsafe {
                    q8_avx512_vnni::matmat_vnni_with_sums(
                        weights.slice(),
                        sums.slice(),
                        rows,
                        cols,
                        xq.slice(),
                        seq,
                        acc.slice_mut(),
                    );
                }
                assert_eq!(acc.slice(), want.as_slice(), "s={seq} r={rows} c={cols}");
                let _ = k;
            }
        }
    }
}

#[test]
#[ignore = "AVX-512 row: run with --ignored on an x86-64 AVX-512 host"]
fn avx512_exp8_certified_fast_path_gives_exact_known_binary32_bits() {
    let _k = avx();
    // Eight strictly normal non-zero inputs well away from binary32 midpoints:
    // all 8 lanes certify on the AVX-512F binary64 stage-1 path (fallback_mask == 0),
    // independent of scalar `prim::exp`.
    let input: [f32; 8] = [1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 3.25, -2.5];
    let want_bits: [u32; 8] = [
        0x402d_f854,
        0x3ebc_5ab2,
        0x3fd3_094c,
        0x3f1b_4598,
        0x40ec_7326,
        0x3e0a_9555,
        0x41ce_529e,
        0x3da8_1c2e,
    ];
    let (got, fallback_mask) = {
        // SAFETY: `avx()` admitted AVX-512F + BW above.
        unsafe { q8_avx512_elem::exp8_certified_with_fallback_mask(&input) }.unwrap()
    };
    assert_eq!(fallback_mask, 0, "all 8 lanes must certify on vector path");
    assert_eq!(bits(&got), want_bits);
}

#[test]
#[ignore = "runs on AVX-512BW hardware"]
fn avx512_exp8_silu_mul_and_softmax_are_bit_identical_to_prim_exp() {
    let k = avx();
    // Edge cases: zeros, subnormals, boundaries around +/-87..155, infinities, NaN.
    let mut vals: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        86.9999,
        87.0,
        87.0001,
        88.72283,
        88.72284,
        89.0,
        150.0,
        151.0,
        -86.9999,
        -87.0,
        -87.33655,
        -88.0,
        -103.2789,
        -104.0,
        -150.0,
        -151.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        core::f32::consts::LN_2,
        -core::f32::consts::LN_2,
        1.0e-7,
        -1.0e-7,
        42.125,
    ];
    let mut d = Draw::new(0x0951_0600);
    vals.extend(d.moderates(40_000, 120.0));
    vals.extend(d.moderates(40_000, 12.0));
    while !vals.len().is_multiple_of(8) {
        vals.push(0.5);
    }
    for arr in vals.as_chunks::<8>().0 {
        // SAFETY: `avx()` admitted AVX-512F + BW above.
        let got = unsafe { q8_avx512_elem::exp8_certified(arr) }.unwrap();
        for (x, g) in arr.iter().zip(got.iter()) {
            let want = redeye_model::prim::exp(*x).unwrap();
            if want.is_nan() {
                assert!(g.is_nan(), "x={x:?}");
            } else {
                assert_eq!(
                    g.to_bits(),
                    want.to_bits(),
                    "x={x:?} ({:#010x})",
                    x.to_bits()
                );
            }
        }
    }
    // Check silu_mul_slice & softmax_slice across multiple lengths (including tails).
    for n in [0_usize, 1, 7, 8, 15, 16, 17, 31, 64, 127, 257] {
        let mut g1 = d.moderates(n, 8.0);
        let u = d.moderates(n, 4.0);
        let mut g2 = g1.clone();
        k.silu_mul_slice(&mut g1, &u).unwrap();
        ScalarQ8.silu_mul_slice(&mut g2, &u).unwrap();
        assert_eq!(bits(&g1), bits(&g2), "silu_mul n={n}");

        let mut s1 = d.moderates(n, 15.0);
        let mut s2 = s1.clone();
        k.softmax_slice(&mut s1).unwrap();
        ScalarQ8.softmax_slice(&mut s2).unwrap();
        assert_eq!(bits(&s1), bits(&s2), "softmax n={n}");
    }
}

#[test]
#[ignore = "runs on AVX-512BW hardware"]
fn avx512_exp8_fallback_mask_catches_near_midpoint_lanes_prim_exp() {
    let _k = avx();
    // Lane 0 (`0xb300_0000`) is strictly in `0 < |x| < 87`, with stage-1 `hi`
    // (`0x3fef_ffff_f000_0004`) only 4 binary64 ULPs from the binary32 midpoint:
    // the midpoint check must route lane 0 to scalar `prim::exp`.
    // Lane 2 (`0.0`) and lane 3 (`100.0`) fail the range/non-zero mask.
    // Lanes 1, 4, 5, 6, 7 are certified on the fast vector path.
    let input: [f32; 8] = [
        f32::from_bits(0xb300_0000),
        1.0,
        0.0,
        100.0,
        -1.0,
        0.5,
        -2.5,
        3.25,
    ];
    let (got, fallback_mask) = {
        // SAFETY: `avx()` admitted AVX-512F + BW above.
        unsafe { q8_avx512_elem::exp8_certified_with_fallback_mask(&input) }.unwrap()
    };
    assert_eq!(fallback_mask, 0b0000_1101);
    for (x, g) in input.iter().zip(got.iter()) {
        let want = redeye_model::prim::exp(*x).unwrap();
        assert_eq!(g.to_bits(), want.to_bits(), "x={x:?}");
    }
}
