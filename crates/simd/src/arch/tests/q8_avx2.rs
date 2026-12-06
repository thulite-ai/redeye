//! The AVX2 Q8 backend ([`Avx2Q8`]) against the scalar oracle, by the shared
//! checks ([`super::q8_common`]): the exact `i32` sum at every tail and
//! boundary up to `Q8_COLS_MAX` and at the extremes of `i8`, every 4-row tile
//! remainder over 1 to 17 rows, batched matmat, refusals before any kernel,
//! MXCSR at every entry point, and operands flush against an inaccessible
//! page at every remainder (AVX2 has no masked load: only whole 32-byte
//! chunks are loaded, the rest summed in scalar). The row needs AVX2 only, so
//! it runs on an AVX-512 host too.

use std::vec;
use std::vec::Vec;

use redeye_model::quant_i8::{Q8_COLS_MAX, Q8Kernels, q8_dot_i32};

#[cfg(target_os = "linux")]
use super::guard::Guarded;
use super::q8::check_mxcsr_at_every_entry;
use super::q8_common::{bytes, check_dot, check_matmat, check_matvec, check_refusals};
use super::{Draw, SIMD_AVX2, admitted_avx2};
use crate::Avx2Q8;
use crate::arch::q8_avx2;
use crate::dispatch::{AdmittedAvx2, admit};

fn avx2() -> Avx2Q8 {
    Avx2Q8::from_admitted(admitted_avx2())
}

#[test]
#[ignore = "AVX2 row: run with --ignored on an x86-64 AVX2 host"]
fn the_avx2_ignore_reason_is_the_rows() {
    // The literal above must stay SIMD_AVX2's (attributes take no constant).
    assert_eq!(
        SIMD_AVX2,
        "AVX2 row: run with --ignored on an x86-64 AVX2 host"
    );
    let _ = admitted_avx2();
}

#[test]
#[ignore = "AVX2 row: run with --ignored on an x86-64 AVX2 host"]
fn the_avx2_dot_product_is_the_scalars_at_every_tail_boundary_and_extreme() {
    let k = avx2();
    assert_eq!(k.name(), "avx2-q8");
    assert_eq!(k.enter(), Ok(()));
    check_dot(&k, 0x0955_0001);
    // The products at their extremes, alone and alternating in sign, at
    // every length of the first four chunks.
    for n in 0..=130 {
        let low = vec![-128_i8; n];
        let high = vec![127_i8; n];
        let alt: Vec<i8> = (0..n)
            .map(|i| if i % 2 == 0 { -128 } else { 127 })
            .collect();
        for (a, b) in [
            (&low, &low),
            (&low, &high),
            (&high, &high),
            (&alt, &low),
            (&alt, &alt),
        ] {
            assert_eq!(k.q8_dot_i32(a, b), q8_dot_i32(a, b), "{n}");
        }
    }
    let low = vec![-128_i8; Q8_COLS_MAX];
    assert_eq!(k.q8_dot_i32(&low, &low), Ok(1 << 30));
}

#[test]
#[ignore = "AVX2 row: run with --ignored on an x86-64 AVX2 host"]
fn the_avx2_dot_product_refuses_before_any_kernel() {
    check_refusals(&avx2());
}

#[test]
#[ignore = "AVX2 row: run with --ignored on an x86-64 AVX2 host"]
fn avx2_matvec_and_q8_linear_are_the_scalars_over_every_tile_remainder() {
    let rows: Vec<usize> = (1..=17).chain([64, 768]).collect();
    check_matvec(&avx2(), 0x0955_0002, &rows);
    check_matmat(&avx2(), 0x0955_0006);
}

#[test]
#[ignore = "AVX2 row: run with --ignored on an x86-64 AVX2 host"]
fn the_avx2_matvec_kernel_is_the_scalars_for_zero_to_seventeen_rows() {
    let _ = admitted_avx2();
    let mut d = Draw::new(0x0955_0005);
    for rows in 0..=17 {
        for cols in (0..=70).chain([127, 128, 129, 384]) {
            let w = bytes(&mut d, rows * cols);
            let xq = bytes(&mut d, cols);
            let want: Vec<i32> = (0..rows)
                .map(|r| q8_dot_i32(&xq, &w[r * cols..(r + 1) * cols]).unwrap())
                .collect();
            let mut got = vec![i32::MIN; rows];
            // SAFETY: `admitted_avx2()` above proved this processor's AVX2
            // and its register state; `xq` is `cols` long, `w` `rows * cols`
            // and `got` `rows`, as `matvec` requires.
            unsafe { q8_avx2::matvec(&w, cols, &xq, &mut got) };
            assert_eq!(got, want, "{rows}x{cols}");
        }
    }
}

/// Lengths: every remainder (0 to 31) over zero to four whole chunks, and the
/// encoders' widths.
#[cfg(target_os = "linux")]
fn guard_lengths() -> Vec<usize> {
    let mut v: Vec<usize> = (0..=130).collect();
    v.extend([255, 256, 257, 384, 768, 1_024, 1_152, 1_536]);
    v
}

#[test]
#[cfg(target_os = "linux")]
#[ignore = "AVX2 row: run with --ignored on an x86-64 AVX2 host"]
fn the_avx2_dot_product_reads_no_byte_past_either_operand() {
    let k = avx2();
    let mut d = Draw::new(0x0955_0003);
    for n in guard_lengths() {
        let a = Guarded::of(&bytes(&mut d, n));
        let b = Guarded::of(&bytes(&mut d, n));
        let want = q8_dot_i32(a.slice(), b.slice()).unwrap();
        assert_eq!(k.q8_dot_i32(a.slice(), b.slice()), Ok(want), "{n}");
        // SAFETY: `avx2()` above proved this processor's AVX2 and its
        // register state; `a` and `b` are both `n` long.
        let got = unsafe { q8_avx2::dot(a.slice(), b.slice()) };
        assert_eq!(got, want, "{n}");
    }
}

#[test]
#[cfg(target_os = "linux")]
#[ignore = "AVX2 row: run with --ignored on an x86-64 AVX2 host"]
fn the_avx2_matvec_kernel_reads_no_byte_past_its_vector_or_its_matrix() {
    let _ = admitted_avx2();
    let mut d = Draw::new(0x0955_0004);
    let widths = [
        0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 384, 768, 1_024, 1_152, 1_536,
    ];
    for rows in 0..=9 {
        for cols in (0..=67).chain(widths) {
            let w = bytes(&mut d, rows * cols);
            let weights = Guarded::of(&w);
            let xq = Guarded::of(&bytes(&mut d, cols));
            let mut acc = Guarded::of(&vec![i32::MIN; rows]);
            let want: Vec<i32> = (0..rows)
                .map(|r| q8_dot_i32(xq.slice(), &w[r * cols..(r + 1) * cols]).unwrap())
                .collect();
            // SAFETY: `admitted_avx2()` above proved this processor's AVX2
            // and its register state; `xq` is `cols` long, `weights` `rows *
            // cols` and `acc` `rows`, as `matvec` requires.
            unsafe { q8_avx2::matvec(weights.slice(), cols, xq.slice(), acc.slice_mut()) };
            assert_eq!(acc.slice(), want.as_slice(), "{rows}x{cols}");
            if rows > 0 {
                // The last row alone, flush against the page, through `dot`.
                let last = &weights.slice()[(rows - 1) * cols..];
                // SAFETY: admitted (above); `last` and `xq` are both `cols`
                // long.
                let got = unsafe { q8_avx2::dot(xq.slice(), last) };
                assert_eq!(got, want[rows - 1], "{rows}x{cols}");
            }
        }
    }
}

#[test]
#[ignore = "AVX2 row: run with --ignored on an x86-64 AVX2 host"]
fn every_avx2_entry_point_refuses_a_changed_mxcsr_and_ignores_the_sticky_flags() {
    check_mxcsr_at_every_entry(&avx2(), 0x0955_0300);
}

#[test]
#[ignore = "AVX2 row: run with --ignored on an x86-64 AVX2 host"]
fn the_avx2_backend_is_admitted_from_cpuid_or_from_an_avx512_admission() {
    let k = Avx2Q8::new().unwrap();
    assert_eq!(k.admitted(), admitted_avx2());
    assert_eq!(Avx2Q8::from_admitted(k.admitted()), k);
    if let Ok(a) = admit() {
        assert_eq!(Avx2Q8::from_admitted(AdmittedAvx2::from_avx512(a)), k);
    }
}
