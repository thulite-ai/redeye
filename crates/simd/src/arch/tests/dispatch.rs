//! Dispatch: every feature refused by name when its bit is missing, MXCSR's
//! control bits each refused and its sticky flags ignored, and this host's
//! admission in agreement with the standard library's detection.

use std::vec::Vec;

use redeye_model::encoder::EncoderError;
use redeye_model::profile::MXCSR;
use redeye_model::quant_i8::Q8Kernels;
use redeye_model::refusal::{KernelFault, Refusal};

use crate::Avx512Q8;
use crate::dispatch::{
    CpuWords, LEAF7, MXCSR_STICKY, NO_LEAF7, REQUIREMENTS, VNNI_REQUIREMENTS, Word, admit,
    admit_vnni, decide, decide_vnni, has, mxcsr_admits, read_cpu, read_mxcsr,
};

/// Words with every requirement's bit set.
fn complete() -> CpuWords {
    let mut w = CpuWords {
        max_leaf: LEAF7,
        ..CpuWords::default()
    };
    for r in REQUIREMENTS {
        match r.word {
            Word::Leaf1Ecx => w.leaf1_ecx |= 1 << r.bit,
            Word::Leaf1Edx => w.leaf1_edx |= 1 << r.bit,
            Word::Leaf7Ebx => w.leaf7_ebx |= 1 << r.bit,
            Word::Leaf7Ecx => w.leaf7_ecx |= 1 << r.bit,
            Word::Xcr0 => w.xcr0 |= 1 << r.bit,
        }
    }
    w
}

fn missing(feature: &'static str) -> Result<(), Refusal> {
    Err(Refusal::KernelUnavailable(KernelFault::FeatureMissing {
        feature,
    }))
}

#[test]
fn every_requirement_is_refused_by_name_when_its_bit_is_clear() {
    assert_eq!(decide(&complete()), Ok(()));
    for r in REQUIREMENTS {
        let mut w = complete();
        match r.word {
            Word::Leaf1Ecx => w.leaf1_ecx &= !(1 << r.bit),
            Word::Leaf1Edx => w.leaf1_edx &= !(1 << r.bit),
            Word::Leaf7Ebx => w.leaf7_ebx &= !(1 << r.bit),
            Word::Leaf7Ecx => w.leaf7_ecx &= !(1 << r.bit),
            Word::Xcr0 => w.xcr0 &= !(1 << r.bit),
        }
        assert!(!has(&w, *r));
        assert_eq!(decide(&w), missing(r.name), "{}", r.name);
    }
    let mut w = complete();
    w.max_leaf = LEAF7 - 1;
    assert_eq!(decide(&w), missing(NO_LEAF7));
    assert_eq!(decide(&CpuWords::default()), missing(NO_LEAF7));
}

#[test]
fn every_vnni_requirement_is_refused_by_name_when_its_bit_is_clear() {
    let mut full = complete();
    full.leaf7_ecx |= 1 << 11;
    assert_eq!(decide_vnni(&full), Ok(()));
    for r in VNNI_REQUIREMENTS {
        let mut w = full;
        match r.word {
            Word::Leaf1Ecx => w.leaf1_ecx &= !(1 << r.bit),
            Word::Leaf1Edx => w.leaf1_edx &= !(1 << r.bit),
            Word::Leaf7Ebx => w.leaf7_ebx &= !(1 << r.bit),
            Word::Leaf7Ecx => w.leaf7_ecx &= !(1 << r.bit),
            Word::Xcr0 => w.xcr0 &= !(1 << r.bit),
        }
        assert!(!has(&w, *r));
        assert_eq!(decide_vnni(&w), missing(r.name), "{}", r.name);
    }
    let mut w = full;
    w.max_leaf = LEAF7 - 1;
    assert_eq!(decide_vnni(&w), missing(NO_LEAF7));
}

/// Each requirement's word and bit as the Intel SDM (volume 2A, CPUID; and
/// volume 1, 13.3 for XCR0) and the AMD APM (volume 3, appendix E) give
/// them, written out here independently of `REQUIREMENTS`.
const ARCHITECTURAL: &[(&str, Word, u32)] = &[
    ("sse", Word::Leaf1Edx, 25),
    ("sse2", Word::Leaf1Edx, 26),
    ("sse3", Word::Leaf1Ecx, 0),
    ("ssse3", Word::Leaf1Ecx, 9),
    ("fma", Word::Leaf1Ecx, 12),
    ("sse4.1", Word::Leaf1Ecx, 19),
    ("sse4.2", Word::Leaf1Ecx, 20),
    ("osxsave", Word::Leaf1Ecx, 27),
    ("avx", Word::Leaf1Ecx, 28),
    ("f16c", Word::Leaf1Ecx, 29),
    ("avx2", Word::Leaf7Ebx, 5),
    ("avx512f", Word::Leaf7Ebx, 16),
    ("avx512bw", Word::Leaf7Ebx, 30),
    ("xcr0-sse", Word::Xcr0, 1),
    ("xcr0-avx", Word::Xcr0, 2),
    ("xcr0-opmask", Word::Xcr0, 5),
    ("xcr0-zmm-hi256", Word::Xcr0, 6),
    ("xcr0-hi16-zmm", Word::Xcr0, 7),
];

#[test]
fn each_requirement_is_at_its_architectural_bit() {
    assert_eq!(REQUIREMENTS.len(), ARCHITECTURAL.len());
    for (name, word, bit) in ARCHITECTURAL {
        let r = REQUIREMENTS
            .iter()
            .find(|r| r.name == *name)
            .unwrap_or_else(|| panic!("{name} is not required"));
        assert_eq!((r.word, r.bit), (*word, *bit), "{name}");
    }
}

#[test]
fn the_requirements_are_the_compiled_features_and_the_register_state() {
    let names: Vec<&str> = REQUIREMENTS.iter().map(|r| r.name).collect();
    for name in [
        "avx512f",
        "avx512bw",
        "avx2",
        "avx",
        "fma",
        "f16c",
        "sse4.2",
        "osxsave",
        "xcr0-opmask",
        "xcr0-zmm-hi256",
        "xcr0-hi16-zmm",
        "xcr0-avx",
        "xcr0-sse",
    ] {
        assert!(names.contains(&name), "{name}");
    }
    // XCR0's opmask, ZMM_Hi256 and Hi16_ZMM bits are 5, 6 and 7.
    let xcr0: u64 = REQUIREMENTS
        .iter()
        .filter(|r| r.word == Word::Xcr0)
        .map(|r| 1_u64 << r.bit)
        .sum();
    assert_eq!(xcr0, 0xe6);
    // Only the features the kernels' `target_feature` names, and what Rust
    // implies by them, are compiled in: the source says so.
    let source = include_str!("../q8_avx512.rs");
    assert_eq!(
        source
            .matches("#[target_feature(enable = \"avx512f,avx512bw\")]")
            .count(),
        1,
        "one macro carries the one feature list"
    );
    assert!(!source.contains("fmadd"), "no fused multiply-add");
    assert!(!source.contains("rsqrt14") && !source.contains("rcp14"));
}

#[test]
fn mxcsr_control_bits_are_each_refused_and_sticky_flags_ignored() {
    assert_eq!(MXCSR, 0x1f80);
    assert_eq!(mxcsr_admits(MXCSR), Ok(()));
    for sticky in 0..=MXCSR_STICKY {
        assert_eq!(mxcsr_admits(MXCSR | sticky), Ok(()), "{sticky:#x}");
    }
    // DAZ (6), each exception mask (7-12), rounding control (13-14), FTZ
    // (15), and a reserved bit.
    for bit in [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] {
        let found = MXCSR ^ (1 << bit);
        assert_eq!(
            mxcsr_admits(found),
            Err(Refusal::KernelUnavailable(KernelFault::Mxcsr { found })),
            "bit {bit}"
        );
    }
}

#[test]
fn this_hosts_admission_agrees_with_the_standard_librarys_detection() {
    let detected = std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c");
    let detected_vnni = detected && std::arch::is_x86_feature_detected!("avx512vnni");
    let words = read_cpu();
    match admit() {
        Ok(a) => {
            assert!(detected, "admitted where std detects no AVX-512");
            assert_eq!(words.xcr0 & 0xe6, 0xe6);
            assert_eq!(
                mxcsr_admits(read_mxcsr(a)),
                Ok(()),
                "the test thread's MXCSR"
            );
            std::println!("admitted: {words:x?}");
        }
        Err(refusal) => {
            assert!(!detected, "refused ({refusal:?}) where std detects AVX-512");
            std::println!("refused: {refusal:?}; the SIMD row is skipped here");
        }
    }
    assert_eq!(admit_vnni().is_ok(), detected_vnni);
}

/// Run `f` with MXCSR set to `value`, then restore it.
pub(crate) fn with_mxcsr<T>(value: u32, f: impl FnOnce() -> T) -> T {
    let saved = read_mxcsr(super::admitted());
    let load = |v: u32| {
        // SAFETY: admission (above) proved SSE; LDMXCSR reads 4 bytes from
        // `v`, a live local, and the values loaded have no reserved bit set.
        unsafe {
            core::arch::asm!("ldmxcsr [{}]", in(reg) &raw const v, options(nostack, readonly));
        }
    };
    load(value);
    let out = f();
    load(saved);
    out
}

#[test]
#[ignore = "AVX-512 row: run with --ignored on an x86-64 AVX-512 host"]
fn a_changed_mxcsr_is_refused_at_entry() {
    let k = Avx512Q8::from_admitted(super::admitted());
    assert_eq!(k.enter(), Ok(()));
    for value in [
        MXCSR | 0x8000,
        MXCSR | 0x0040,
        MXCSR | 0x6000,
        MXCSR & !0x0080,
    ] {
        let got = with_mxcsr(value, || k.enter());
        assert_eq!(
            got,
            Err(EncoderError::Kernel(Refusal::KernelUnavailable(
                KernelFault::Mxcsr { found: value }
            ))),
            "{value:#x}"
        );
    }
    // Sticky flags set by arithmetic are not a refusal.
    let got = with_mxcsr(MXCSR | MXCSR_STICKY, || k.enter());
    assert_eq!(got, Ok(()));
    assert_eq!(k.enter(), Ok(()));
}
