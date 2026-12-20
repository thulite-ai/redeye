//! The NEON Q8 backend ([`NeonQ8`]) against the scalar oracle, by the shared
//! checks ([`super::q8_common`]), and FPCR at entry. Built only for an arm64
//! target with NEON.

use std::vec;
use std::vec::Vec;

use redeye_model::encoder::EncoderError;
use redeye_model::quant_i8::{Q8Kernels, Q8Matrix, q8_dot_i32, q8_linear_with};
use redeye_model::refusal::{KernelFault, Refusal};

use super::Draw;
use super::q8_common::{bytes, check_dot, check_matmat, check_matvec, check_refusals};
use crate::NeonQ8;
use crate::arch::q8_neon;
use crate::dispatch::{FPCR_DN, FPCR_FZ, FPCR_RMODE, fpcr_admits, read_fpcr};

/// The ignore reason every NEON test carries.
const SIMD_NEON: &str = "NEON row: run with --ignored on an arm64 host";

#[test]
#[ignore = "NEON row: run with --ignored on an arm64 host"]
fn the_neon_ignore_reason_is_the_rows() {
    assert_eq!(SIMD_NEON, "NEON row: run with --ignored on an arm64 host");
}

#[test]
fn this_threads_fpcr_is_the_profiles() {
    assert_eq!(fpcr_admits(read_fpcr()), Ok(()), "{:#x}", read_fpcr());
    assert_eq!(NeonQ8::new().enter(), Ok(()));
    assert_eq!(NeonQ8::new().name(), "neon-q8");
}

#[test]
#[ignore = "NEON row: run with --ignored on an arm64 host"]
fn the_neon_dot_product_is_the_scalars_at_every_tail_boundary_and_extreme() {
    check_dot(&NeonQ8::new(), 0x0956_0001);
}

#[test]
#[ignore = "NEON row: run with --ignored on an arm64 host"]
fn the_neon_dot_product_refuses_before_any_kernel() {
    check_refusals(&NeonQ8::new());
}

#[test]
#[ignore = "NEON row: run with --ignored on an arm64 host"]
fn neon_matvec_and_q8_linear_are_the_scalars_over_every_tile_remainder() {
    let rows: Vec<usize> = (1..=17).chain([64, 768]).collect();
    check_matvec(&NeonQ8::new(), 0x0956_0002, &rows);
    check_matmat(&NeonQ8::new(), 0x0956_0006);
    #[cfg(target_feature = "dotprod")]
    {
        let dot_k = crate::NeonDotProdQ8::new();
        assert_eq!(dot_k.name(), "neondot-q8");
        check_dot(&dot_k, 0x0956_0101);
        check_refusals(&dot_k);
        check_matvec(&dot_k, 0x0956_0102, &rows);
        check_matmat(&dot_k, 0x0956_0106);
    }
}

#[test]
#[ignore = "NEON row: run with --ignored on an arm64 host"]
fn the_neon_matvec_kernel_is_the_scalars_for_zero_to_seventeen_rows() {
    let mut d = Draw::new(0x0956_0005);
    for rows in 0..=17 {
        for cols in (0..=70).chain([127, 128, 129, 384]) {
            let w = bytes(&mut d, rows * cols);
            let xq = bytes(&mut d, cols);
            let want: Vec<i32> = (0..rows)
                .map(|r| q8_dot_i32(&xq, &w[r * cols..(r + 1) * cols]).unwrap())
                .collect();
            let mut got = vec![i32::MIN; rows];
            // SAFETY: NEON is this target's baseline; `xq` is `cols` long,
            // `w` `rows * cols` and `got` `rows`, as `matvec` requires.
            unsafe { q8_neon::matvec(&w, cols, &xq, &mut got) };
            assert_eq!(got, want, "{rows}x{cols}");
        }
    }
}

fn write_fpcr(v: u64) {
    // SAFETY: NEON is this target's baseline, so MSR FPCR cannot trap; it
    // reads no memory and changes only the floating-point controls, which
    // the guard below restores.
    unsafe {
        core::arch::asm!("msr fpcr, {}", in(reg) v, options(nomem, nostack, preserves_flags));
    }
}

/// `f` under FPCR `value`, restored before the result is returned. Also
/// what FPCR read back as: a control the processor does not implement
/// reads as zero.
fn under_fpcr<T>(value: u64, f: impl FnOnce() -> T) -> (u64, T) {
    let saved = read_fpcr();
    write_fpcr(value);
    let found = read_fpcr();
    let out = f();
    write_fpcr(saved);
    (found, out)
}

#[test]
#[ignore = "NEON row: run with --ignored on an arm64 host"]
fn every_neon_entry_point_refuses_a_changed_fpcr() {
    let k = NeonQ8::new();
    let mut d = Draw::new(0x0956_0300);
    let m = Q8Matrix::quantize_f32(&d.moderates(9 * 70, 1.0), 9, 70).unwrap();
    let x = d.moderates(70, 1.0);
    for value in [FPCR_FZ, FPCR_DN, 1 << 22, 2 << 22, FPCR_RMODE] {
        let mut out = vec![0.0; 9];
        let (found, (enter, linear, malformed)) = under_fpcr(value, || {
            (
                k.enter(),
                q8_linear_with(&k, &m, &x, None, &mut out),
                q8_linear_with(&k, &m, &x[..69], None, &mut out),
            )
        });
        assert_eq!(found, value, "FZ, DN and RMode are in every arm64 FPCR");
        let want = Err(EncoderError::Kernel(Refusal::KernelUnavailable(
            KernelFault::Fpcr { found: value },
        )));
        assert_eq!(enter, want, "{value:#x}");
        assert_eq!(linear, want, "{value:#x}");
        assert_eq!(malformed, want, "{value:#x}");
    }
    assert_eq!(k.enter(), Ok(()), "restored");
}
