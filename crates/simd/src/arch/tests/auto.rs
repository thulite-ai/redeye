//! [`BestQ8`], the run-time choice: the pure decision over every combination
//! of the processor's words that matters (full AVX-512 VNNI, AVX-512BW, AVX2
//! without AVX-512, AVX without AVX2, SSE only, a broken XCR0, each single
//! requirement missing), the choice on this host, and on the hardware row the
//! chosen and every admitted variant end to end, bit for bit with the scalar
//! oracle.

use std::vec;
use std::vec::Vec;

use redeye_model::quant_i8::{Q8Kernels, Q8Matrix, ScalarQ8, q8_dot_i32};

use super::Draw;
use crate::BestQ8;
use crate::dispatch::{
    AVX2_REQUIREMENTS, CpuWords, LEAF7, REQUIREMENTS, Requirement, VNNI_REQUIREMENTS, Word, decide,
    decide_avx2, decide_vnni,
};

/// Words with every bit of `reqs` set, and leaf 7.
pub(super) fn words_with(reqs: &[Requirement]) -> CpuWords {
    let mut w = CpuWords {
        max_leaf: LEAF7,
        ..CpuWords::default()
    };
    for r in reqs {
        set(&mut w, *r, true);
    }
    w
}

/// Set or clear the requirement's bit.
pub(super) fn set(w: &mut CpuWords, r: Requirement, on: bool) {
    match r.word {
        Word::Leaf1Ecx => flip(&mut w.leaf1_ecx, r.bit, on),
        Word::Leaf1Edx => flip(&mut w.leaf1_edx, r.bit, on),
        Word::Leaf7Ebx => flip(&mut w.leaf7_ebx, r.bit, on),
        Word::Leaf7Ecx => flip(&mut w.leaf7_ecx, r.bit, on),
        Word::Xcr0 => {
            if on {
                w.xcr0 |= 1 << r.bit;
            } else {
                w.xcr0 &= !(1 << r.bit);
            }
        }
    }
}

fn flip(word: &mut u32, bit: u32, on: bool) {
    if on {
        *word |= 1 << bit;
    } else {
        *word &= !(1 << bit);
    }
}

/// The requirement named `name` of `reqs`.
pub(super) fn named(reqs: &[Requirement], name: &str) -> Requirement {
    *reqs
        .iter()
        .find(|r| r.name == name)
        .unwrap_or_else(|| panic!("{name} is not required"))
}

/// `words` without the named requirements.
fn without(mut words: CpuWords, names: &[&str]) -> CpuWords {
    for name in names {
        set(&mut words, named(REQUIREMENTS, name), false);
    }
    words
}

#[test]
fn the_choice_prefers_avx512_vnni_then_avx512_then_avx2_then_the_scalar_oracle() {
    let vnni = words_with(VNNI_REQUIREMENTS);
    let full = words_with(REQUIREMENTS);
    let avx2_only = words_with(AVX2_REQUIREMENTS);
    let kind = BestQ8::select_x86_kind;
    // Full AVX-512 VNNI.
    assert_eq!(kind(&vnni), "avx512vnni-q8");
    // Full AVX-512BW without VNNI.
    assert_eq!(kind(&full), "avx512bw-q8");
    // AVX2 without AVX-512.
    assert_eq!(kind(&avx2_only), "avx2-q8");
    assert_eq!(kind(&without(full, &["avx512bw"])), "avx2-q8");
    assert_eq!(kind(&without(full, &["avx512f", "avx512bw"])), "avx2-q8");
    assert_eq!(kind(&without(full, &["fma", "f16c"])), "avx2-q8");
    // An AVX-512 processor whose operating system enables no ZMM state.
    assert_eq!(
        kind(&without(
            full,
            &["xcr0-opmask", "xcr0-zmm-hi256", "xcr0-hi16-zmm"]
        )),
        "avx2-q8"
    );
    // AVX without AVX2, SSE only, nothing.
    assert_eq!(kind(&without(avx2_only, &["avx2"])), "scalar-q8");
    let sse_only = without(
        avx2_only,
        &["avx2", "avx", "osxsave", "xcr0-sse", "xcr0-avx"],
    );
    assert_eq!(kind(&sse_only), "scalar-q8");
    assert_eq!(kind(&CpuWords::default()), "scalar-q8");
    // A broken XCR0: the operating system has not enabled the YMM state, or
    // not even the XMM state, or reports no OSXSAVE (XCR0 then reads 0).
    assert_eq!(kind(&without(full, &["xcr0-avx"])), "scalar-q8");
    assert_eq!(kind(&without(full, &["xcr0-sse"])), "scalar-q8");
    assert_eq!(kind(&CpuWords { xcr0: 0, ..full }), "scalar-q8");
    assert_eq!(kind(&without(full, &["osxsave"])), "scalar-q8");
    // No leaf 7: AVX2's bit is not even reported.
    assert_eq!(
        kind(&CpuWords {
            max_leaf: 6,
            ..full
        }),
        "scalar-q8"
    );
}

#[test]
fn each_missing_requirement_moves_the_choice_down_exactly_as_far_as_it_must() {
    let full = words_with(REQUIREMENTS);
    for r in REQUIREMENTS {
        let mut w = full;
        set(&mut w, *r, false);
        let want = if AVX2_REQUIREMENTS.contains(r) {
            "scalar-q8"
        } else {
            "avx2-q8"
        };
        assert_eq!(BestQ8::select_x86_kind(&w), want, "{}", r.name);
        assert_eq!(
            BestQ8::select_x86_kind(&w) == "avx512bw-q8",
            decide(&w).is_ok()
        );
        assert_eq!(
            BestQ8::select_x86_kind(&w) == "avx2-q8",
            decide(&w).is_err() && decide_avx2(&w).is_ok()
        );
    }
}

#[test]
fn the_choice_never_fails_and_is_the_pure_decisions_on_this_host() {
    let best = BestQ8::detect();
    assert_eq!(BestQ8::detect(), best, "the same each time");
    assert_eq!(crate::select().name(), best.name());
    assert_eq!(crate::active_backend_name(), best.backend_name());
    assert!(
        crate::backends().contains(&best.backend_name()),
        "active backend {} not in {:?}",
        best.backend_name(),
        crate::backends()
    );
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        assert_eq!(
            crate::backends(),
            &["scalar", "avx2", "avx512", "avx512-vnni"]
        );
        let kind = BestQ8::select_x86_kind(&crate::dispatch::read_cpu());
        assert_eq!(best.name(), kind);
        assert_eq!(
            matches!(best, BestQ8::Avx512Vnni(_)),
            kind == "avx512vnni-q8"
        );
        assert_eq!(matches!(best, BestQ8::Avx512(_)), kind == "avx512bw-q8");
        assert_eq!(matches!(best, BestQ8::Avx2(_)), kind == "avx2-q8");
        assert_eq!(
            BestQ8::avx2().is_ok(),
            crate::dispatch::admit_avx2().is_ok()
        );
        assert_eq!(BestQ8::avx512().is_ok(), crate::dispatch::admit().is_ok());
        assert_eq!(
            BestQ8::avx512_vnni().is_ok(),
            crate::dispatch::admit_vnni().is_ok()
        );
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_feature = "dotprod"
    ))]
    {
        assert_eq!(crate::backends(), &["scalar", "neon", "neon-dotprod"]);
        assert_eq!(best.name(), "neondot-q8");
        assert_eq!(best.backend_name(), "neon-dotprod");
        assert_eq!(BestQ8::neon_dotprod(), best);
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        not(target_feature = "dotprod")
    ))]
    {
        assert_eq!(crate::backends(), &["scalar", "neon"]);
        assert_eq!(best.name(), "neon-q8");
        assert_eq!(best.backend_name(), "neon");
        assert_eq!(BestQ8::neon(), best);
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        assert_eq!(crate::backends(), &["scalar"]);
        assert_eq!(best, BestQ8::Scalar(ScalarQ8));
        assert_eq!(best.backend_name(), "scalar");
    }
    std::println!(
        "BestQ8::detect() on this host: {} ({})",
        best.name(),
        best.backend_name()
    );
}

#[test]
fn the_scalar_choice_is_the_oracle() {
    let k = BestQ8::scalar();
    assert_eq!(k, BestQ8::Scalar(ScalarQ8));
    assert_eq!(k.name(), "scalar-q8");
    assert_eq!(k.backend_name(), "scalar");
    assert_eq!(k.enter(), Ok(()));
    assert!(decide_vnni(&words_with(VNNI_REQUIREMENTS)).is_ok());
    assert!(decide_vnni(&words_with(REQUIREMENTS)).is_err());
    let mut d = Draw::new(0x0955_0400);
    for n in [0, 1, 31, 32, 33, 100] {
        let a: Vec<i8> = (0..n).map(|_| d.word() as i8).collect();
        let b: Vec<i8> = (0..n).map(|_| d.word() as i8).collect();
        assert_eq!(k.q8_dot_i32(&a, &b), q8_dot_i32(&a, &b), "{n}");
    }
    let m = Q8Matrix::quantize_f32(&d.moderates(5 * 37, 1.0), 5, 37).unwrap();
    let xq: Vec<i8> = (0..37).map(|_| d.word() as i8).collect();
    let mut want = vec![0; 5];
    ScalarQ8.q8_matvec_i32(&m, &xq, &mut want).unwrap();
    let mut got = vec![0; 5];
    k.q8_matvec_i32(&m, &xq, &mut got).unwrap();
    assert_eq!(got, want);
}

#[test]
fn vnni_admission_checks_literal_leaf7_ecx_bit_11() {
    // Independent of `VNNI_REQUIREMENTS`: verify CPUID leaf 7 subleaf 0 ECX bit 11
    // literally (so changing the constant table to bit 10 fails this test).
    let base_bw = words_with(REQUIREMENTS);
    assert_eq!(base_bw.leaf7_ecx & (1_u32 << 11), 0);
    assert!(decide_vnni(&base_bw).is_err());
    assert_eq!(BestQ8::select_x86_kind(&base_bw), "avx512bw-q8");

    let with_bit11 = CpuWords {
        leaf7_ecx: base_bw.leaf7_ecx | (1_u32 << 11),
        ..base_bw
    };
    assert!(decide_vnni(&with_bit11).is_ok());
    assert_eq!(BestQ8::select_x86_kind(&with_bit11), "avx512vnni-q8");

    let with_bit10_only = CpuWords {
        leaf7_ecx: base_bw.leaf7_ecx | (1_u32 << 10),
        ..base_bw
    };
    assert!(decide_vnni(&with_bit10_only).is_err());
    assert_eq!(BestQ8::select_x86_kind(&with_bit10_only), "avx512bw-q8");
}

#[test]
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[ignore = "requires AVX-512 VNNI hardware"]
fn avx512_vnni_matmat_and_matvec_equal_scalar_bit_for_bit() {
    let host_has_vnni = (crate::dispatch::read_cpu().leaf7_ecx & (1_u32 << 11)) != 0;
    if !host_has_vnni {
        assert!(crate::Avx512VnniQ8::new().is_err());
        return;
    }
    let vnni = crate::Avx512VnniQ8::new().expect("AVX-512 VNNI admitted on VNNI-capable host");
    let mut rng = Draw::new(0x564e_4e49_2026_1127);
    for &(rows, cols, seq) in &[
        (1, 1, 1),
        (3, 63, 2),
        (4, 64, 4),
        (5, 65, 5),
        (7, 129, 7),
        (13, 193, 9),
        (32, 768, 17),
        (67, 130, 11),
    ] {
        let mut weights = Vec::with_capacity(rows * cols);
        for _ in 0..rows * cols {
            let v = (rng.word() % 255) as i32 - 127;
            weights.push(v as i8);
        }
        let scales = vec![0.01_f32; rows];
        let m = Q8Matrix::from_parts(weights, scales, rows, cols).expect("valid Q8Matrix");
        let mut xq = Vec::with_capacity(seq * cols);
        for _ in 0..seq * cols {
            let v = (rng.word() % 255) as i32 - 127;
            xq.push(v as i8);
        }
        let mut acc_scalar = vec![0_i32; seq * rows];
        let mut acc_vnni = vec![0_i32; seq * rows];
        ScalarQ8
            .q8_matmat_i32(&m, &xq, seq, &mut acc_scalar)
            .expect("scalar matmat");
        vnni.q8_matmat_i32(&m, &xq, seq, &mut acc_vnni)
            .expect("vnni matmat");
        assert_eq!(
            acc_vnni, acc_scalar,
            "matmat mismatch at rows={rows} cols={cols} seq={seq}"
        );
        let mut mv_s = vec![0_i32; rows];
        let mut mv_v = vec![0_i32; rows];
        ScalarQ8.q8_matvec_i32(&m, &xq[..cols], &mut mv_s).unwrap();
        vnni.q8_matvec_i32(&m, &xq[..cols], &mut mv_v).unwrap();
        assert_eq!(mv_v, mv_s);
        assert_eq!(
            vnni.q8_dot_i32(&xq[..cols], &m.weights()[..cols]).unwrap(),
            q8_dot_i32(&xq[..cols], &m.weights()[..cols]).unwrap()
        );
    }
    let cols = 4_096;
    let rows = 8;
    let seq = 5;
    let weights = vec![127_i8; rows * cols];
    let m = Q8Matrix::from_parts(weights, vec![0.01_f32; rows], rows, cols).unwrap();
    let xq = vec![127_i8; seq * cols];
    let mut acc_s = vec![0_i32; seq * rows];
    let mut acc_v = vec![0_i32; seq * rows];
    ScalarQ8.q8_matmat_i32(&m, &xq, seq, &mut acc_s).unwrap();
    vnni.q8_matmat_i32(&m, &xq, seq, &mut acc_v).unwrap();
    assert_eq!(acc_v, acc_s);
}

/// The AVX2 row: the chosen backend end to end, and every variant this host
/// admits delegating every method to its own backend.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod row {
    use std::vec;

    use redeye_model::encoder::EncoderError;
    use redeye_model::profile::MXCSR;
    use redeye_model::quant_i8::{Q8Kernels, Q8Matrix, ScalarQ8, q8_linear_with};
    use redeye_model::refusal::{KernelFault, Refusal};

    use super::super::q8::under;
    use super::super::q8_common::{
        Counted, bytes, check_dot, check_matmat, check_matvec, check_refusals,
    };
    use super::super::{Draw, admitted_avx2, bits};
    use crate::dispatch::{admit, admit_vnni};
    use crate::{Avx2Q8, Avx512Q8, Avx512VnniQ8, BestQ8};

    #[test]
    #[ignore = "AVX2 row: run with --ignored on an x86-64 AVX2 host"]
    fn the_chosen_backend_is_the_scalars_bit_for_bit_end_to_end() {
        let _ = admitted_avx2();
        let best = BestQ8::detect();
        assert_ne!(
            best.name(),
            "scalar-q8",
            "an AVX2 host chooses a SIMD backend"
        );
        assert_eq!(best.enter(), Ok(()));
        check_dot(&best, 0x0955_0501);
        check_refusals(&best);
        check_matvec(&best, 0x0955_0502, &[1, 2, 3, 4, 5, 9, 17]);
        let counted = Counted::new(best);
        check_matmat(&counted, 0x0955_0503);
        assert!(counted.take() > 0);
        // Also verify `crate::select()` trait object agrees bit-for-bit.
        let selected = crate::select();
        assert_eq!(selected.name(), best.name());
        check_dot(selected, 0x0955_0504);
        check_refusals(selected);
        check_matmat(selected, 0x0955_0505);
        std::println!("BestQ8::detect() end to end: {}", best.name());
    }

    #[test]
    #[ignore = "AVX2 row: run with --ignored on an x86-64 AVX2 host"]
    fn every_admitted_variant_delegates_to_its_own_backend() {
        let avx2 = Avx2Q8::from_admitted(admitted_avx2());
        let mut variants = vec![
            (BestQ8::Scalar(ScalarQ8), "scalar-q8", "scalar"),
            (BestQ8::Avx2(avx2), "avx2-q8", "avx2"),
        ];
        if let Ok(a) = admit() {
            variants.push((
                BestQ8::Avx512(Avx512Q8::from_admitted(a)),
                "avx512bw-q8",
                "avx512",
            ));
        }
        if let Ok(v) = admit_vnni() {
            variants.push((
                BestQ8::Avx512Vnni(Avx512VnniQ8::from_admitted(v)),
                "avx512vnni-q8",
                "avx512-vnni",
            ));
        }
        let mut d = Draw::new(0x0955_0530);
        let m = Q8Matrix::quantize_f32(&d.moderates(9 * 70, 1.0), 9, 70).unwrap();
        let x = d.moderates(70, 1.0);
        let xq = bytes(&mut d, 70);
        let mut want = vec![0; 9];
        ScalarQ8.q8_matvec_i32(&m, &xq, &mut want).unwrap();
        let mut want_out = vec![0.0; 9];
        q8_linear_with(&ScalarQ8, &m, &x, None, &mut want_out).unwrap();
        let bad = MXCSR | 0x8000;
        for (k, name, short_name) in variants {
            assert_eq!(k.name(), name);
            assert_eq!(k.backend_name(), short_name);
            assert_eq!(k.enter(), Ok(()), "{name}");
            let mut got = vec![i32::MIN; 9];
            k.q8_matvec_i32(&m, &xq, &mut got).unwrap();
            assert_eq!(got, want, "{name}");
            assert_eq!(
                k.q8_dot_i32(&xq, &xq),
                ScalarQ8.q8_dot_i32(&xq, &xq),
                "{name}"
            );
            assert_eq!(
                k.q8_dot_i32(&xq, &xq[..69]),
                Err(EncoderError::Shape),
                "{name}"
            );
            let mut out = vec![f32::NAN; 9];
            q8_linear_with(&k, &m, &x, None, &mut out).unwrap();
            assert_eq!(bits(&out), bits(&want_out), "{name}");
            // Every chosen backend checks the host's FP environment on
            // entry: a SIMD backend through its own `enter`, and the scalar
            // oracle, once chosen as `BestQ8`, through the same host check
            // (its bare `ScalarQ8::enter` stays the unchecked oracle).
            let refused = Err(EncoderError::Kernel(Refusal::KernelUnavailable(
                KernelFault::Mxcsr { found: bad },
            )));
            assert_eq!(under(bad, || k.enter()), refused, "{name}");
            if name == "scalar-q8" {
                assert_eq!(under(bad, || ScalarQ8.enter()), Ok(()), "{name}");
            }
        }
    }
}
