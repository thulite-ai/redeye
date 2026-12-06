//! The AVX2 Q8 backend's admission: every AVX2 requirement refused by name
//! when its bit is missing, AVX2 without AVX-512 admitted, each requirement
//! at its architectural bit, the AVX-512 requirements a strict superset, and
//! this host's admission in agreement with the standard library's detection.

use std::vec::Vec;

use redeye_model::refusal::{KernelFault, Refusal};

use super::auto::{named, set, words_with};
use crate::dispatch::{
    AVX2_REQUIREMENTS, AdmittedAvx2, CpuWords, LEAF7, NO_LEAF7, REQUIREMENTS, Word, admit,
    admit_avx2, decide, decide_avx2, has, mxcsr_admits, read_cpu, read_mxcsr, read_mxcsr_avx2,
};

fn missing(feature: &'static str) -> Result<(), Refusal> {
    Err(Refusal::KernelUnavailable(KernelFault::FeatureMissing {
        feature,
    }))
}

#[test]
fn every_avx2_requirement_is_refused_by_name_when_its_bit_is_clear() {
    let complete = words_with(AVX2_REQUIREMENTS);
    assert_eq!(decide_avx2(&complete), Ok(()));
    for r in AVX2_REQUIREMENTS {
        let mut w = complete;
        set(&mut w, *r, false);
        assert!(!has(&w, *r));
        assert_eq!(decide_avx2(&w), missing(r.name), "{}", r.name);
    }
    let mut w = complete;
    w.max_leaf = LEAF7 - 1;
    assert_eq!(decide_avx2(&w), missing(NO_LEAF7));
    assert_eq!(decide_avx2(&CpuWords::default()), missing(NO_LEAF7));
}

#[test]
fn avx2_without_avx512_is_admitted_for_avx2_and_refused_for_avx512() {
    let avx2_only = words_with(AVX2_REQUIREMENTS);
    assert_eq!(decide_avx2(&avx2_only), Ok(()));
    // The first AVX-512 requirement this processor lacks is FMA (checked
    // before AVX-512F): no AVX-512 admission.
    assert_eq!(decide(&avx2_only), missing("fma"));
    // An AVX-512 processor whose operating system has not enabled the ZMM
    // state (XCR0 bits 5-7 clear) is still admitted for AVX2.
    let mut no_zmm = words_with(REQUIREMENTS);
    for name in ["xcr0-opmask", "xcr0-zmm-hi256", "xcr0-hi16-zmm"] {
        set(&mut no_zmm, named(REQUIREMENTS, name), false);
    }
    assert_eq!(decide(&no_zmm), missing("xcr0-opmask"));
    assert_eq!(decide_avx2(&no_zmm), Ok(()));
    // Every AVX-512 processor is an AVX2 one.
    assert_eq!(decide_avx2(&words_with(REQUIREMENTS)), Ok(()));
}

/// Each AVX2 requirement's word and bit as the Intel SDM (volume 2A,
/// CPUID; volume 1, 13.3 for XCR0) and the AMD APM (volume 3, appendix E)
/// give them, written out here independently of `AVX2_REQUIREMENTS`.
const ARCHITECTURAL: &[(&str, Word, u32)] = &[
    ("sse", Word::Leaf1Edx, 25),
    ("sse2", Word::Leaf1Edx, 26),
    ("sse3", Word::Leaf1Ecx, 0),
    ("ssse3", Word::Leaf1Ecx, 9),
    ("sse4.1", Word::Leaf1Ecx, 19),
    ("sse4.2", Word::Leaf1Ecx, 20),
    ("osxsave", Word::Leaf1Ecx, 27),
    ("avx", Word::Leaf1Ecx, 28),
    ("avx2", Word::Leaf7Ebx, 5),
    ("xcr0-sse", Word::Xcr0, 1),
    ("xcr0-avx", Word::Xcr0, 2),
];

#[test]
fn each_avx2_requirement_is_at_its_architectural_bit() {
    assert_eq!(AVX2_REQUIREMENTS.len(), ARCHITECTURAL.len());
    for (name, word, bit) in ARCHITECTURAL {
        let r = named(AVX2_REQUIREMENTS, name);
        assert_eq!((r.word, r.bit), (*word, *bit), "{name}");
    }
}

#[test]
fn the_avx512_requirements_are_a_strict_superset_of_the_avx2_requirements() {
    for r in AVX2_REQUIREMENTS {
        assert!(
            REQUIREMENTS.contains(r),
            "{} is not an AVX-512 requirement",
            r.name
        );
    }
    assert!(REQUIREMENTS.len() > AVX2_REQUIREMENTS.len());
    // Exactly these are AVX-512's alone.
    let extra: Vec<&str> = REQUIREMENTS
        .iter()
        .filter(|r| !AVX2_REQUIREMENTS.contains(r))
        .map(|r| r.name)
        .collect();
    assert_eq!(
        extra,
        [
            "fma",
            "f16c",
            "avx512f",
            "avx512bw",
            "xcr0-opmask",
            "xcr0-zmm-hi256",
            "xcr0-hi16-zmm"
        ]
    );
    // So any words `decide` admits, `decide_avx2` admits:
    // `AdmittedAvx2::from_avx512` is sound.
    let full = words_with(REQUIREMENTS);
    for r in REQUIREMENTS {
        let mut w = full;
        set(&mut w, *r, false);
        if decide_avx2(&w).is_err() {
            assert!(decide(&w).is_err(), "{}", r.name);
        }
    }
}

#[test]
fn the_avx2_requirements_are_what_rust_implies_by_avx2_and_the_ymm_state() {
    let names: Vec<&str> = AVX2_REQUIREMENTS.iter().map(|r| r.name).collect();
    assert_eq!(
        names,
        [
            "sse", "sse2", "sse3", "ssse3", "sse4.1", "sse4.2", "osxsave", "avx", "avx2",
            "xcr0-sse", "xcr0-avx"
        ]
    );
    // XCR0's SSE and AVX bits are 1 and 2; nothing of the ZMM state.
    let xcr0: u64 = AVX2_REQUIREMENTS
        .iter()
        .filter(|r| r.word == Word::Xcr0)
        .map(|r| 1_u64 << r.bit)
        .sum();
    assert_eq!(xcr0, 0x6);
}

#[test]
fn this_hosts_avx2_admission_agrees_with_the_standard_librarys_detection() {
    // std's detection of AVX2 also requires the operating system's YMM state
    // (OSXSAVE and XCR0's SSE and AVX bits), as `decide_avx2` does.
    let detected = std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("avx")
        && std::arch::is_x86_feature_detected!("sse4.2");
    let words = read_cpu();
    match admit_avx2() {
        Ok(a) => {
            assert!(detected, "admitted where std detects no AVX2");
            assert_eq!(words.xcr0 & 0x6, 0x6);
            assert_eq!(
                mxcsr_admits(read_mxcsr_avx2(a)),
                Ok(()),
                "the test thread's MXCSR"
            );
            std::println!("admitted for AVX2: {words:x?}");
        }
        Err(refusal) => {
            assert!(!detected, "refused ({refusal:?}) where std detects AVX2");
            std::println!("refused for AVX2: {refusal:?}; the AVX2 row is skipped here");
        }
    }
    // An AVX-512 admission implies the AVX2 one, and both read one MXCSR.
    if let Ok(a) = admit() {
        let b = AdmittedAvx2::from_avx512(a);
        assert_eq!(admit_avx2(), Ok(b));
        assert_eq!(read_mxcsr_avx2(b), read_mxcsr(a));
    }
}
