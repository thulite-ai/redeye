//! FPCR, the NEON Q8 backend's floating-point environment: the pure rule on
//! every host. A clean FPCR is admitted; every named control, each rounding
//! mode and every single bit of the register is refused with
//! `KernelFault::Fpcr` carrying all 64 bits as found.

use redeye_model::refusal::{KernelFault, Refusal};

use crate::dispatch::{
    FPCR_AARCH32_ONLY, FPCR_AH, FPCR_AHP, FPCR_CHECK_MASK, FPCR_CONTROLS, FPCR_DN, FPCR_DZE,
    FPCR_EBF, FPCR_FIZ, FPCR_FZ, FPCR_FZ16, FPCR_IDE, FPCR_IOE, FPCR_IXE, FPCR_NEP, FPCR_OFE,
    FPCR_RES0, FPCR_RMODE, FPCR_UFE, fpcr_admits,
};

fn refused(found: u64) -> Result<(), Refusal> {
    Err(Refusal::KernelUnavailable(KernelFault::Fpcr { found }))
}

/// Each named control's bits as the Arm ARM (DDI 0487, FPCR) gives them,
/// written out here independently of the constants.
const ARCHITECTURAL: &[(&str, u64)] = &[
    ("FIZ", 1 << 0),
    ("AH", 1 << 1),
    ("NEP", 1 << 2),
    ("IOE", 1 << 8),
    ("DZE", 1 << 9),
    ("OFE", 1 << 10),
    ("UFE", 1 << 11),
    ("IXE", 1 << 12),
    ("EBF", 1 << 13),
    ("IDE", 1 << 15),
    ("FZ16", 1 << 19),
    ("RMode", 0b11 << 22),
    ("FZ", 1 << 24),
    ("DN", 1 << 25),
    ("AHP", 1 << 26),
];

#[test]
fn a_clean_fpcr_is_admitted() {
    assert_eq!(fpcr_admits(0), Ok(()));
}

#[test]
fn each_fpcr_control_is_at_its_architectural_bits() {
    let constants = [
        ("FIZ", FPCR_FIZ),
        ("AH", FPCR_AH),
        ("NEP", FPCR_NEP),
        ("IOE", FPCR_IOE),
        ("DZE", FPCR_DZE),
        ("OFE", FPCR_OFE),
        ("UFE", FPCR_UFE),
        ("IXE", FPCR_IXE),
        ("EBF", FPCR_EBF),
        ("IDE", FPCR_IDE),
        ("FZ16", FPCR_FZ16),
        ("RMode", FPCR_RMODE),
        ("FZ", FPCR_FZ),
        ("DN", FPCR_DN),
        ("AHP", FPCR_AHP),
    ];
    assert_eq!(constants.len(), ARCHITECTURAL.len());
    for ((name, value), (arch_name, arch)) in constants.iter().zip(ARCHITECTURAL) {
        assert_eq!((name, value), (arch_name, arch));
    }
    let all: u64 = ARCHITECTURAL.iter().map(|(_, v)| v).fold(0, |a, v| a | v);
    assert_eq!(FPCR_CONTROLS, all);
    assert_eq!(FPCR_CONTROLS, 0x07c8_bf07);
}

#[test]
fn every_named_fpcr_control_is_refused_alone() {
    for (name, bits) in ARCHITECTURAL {
        // Every bit of the field alone, and the whole field.
        for bit in 0..64 {
            let one = 1_u64 << bit;
            if bits & one != 0 {
                assert_eq!(fpcr_admits(one), refused(one), "{name} bit {bit}");
            }
        }
        assert_eq!(fpcr_admits(*bits), refused(*bits), "{name}");
    }
    // Every rounding mode but to nearest even: toward +inf, -inf and zero.
    for mode in 1..=3_u64 {
        let found = mode << 22;
        assert_eq!(fpcr_admits(found), refused(found), "RMode {mode:#b}");
    }
    // The trap enables together (the counterpart of an unmasked MXCSR).
    let traps = FPCR_IOE | FPCR_DZE | FPCR_OFE | FPCR_UFE | FPCR_IXE | FPCR_IDE;
    assert_eq!(traps, 0x9f00);
    assert_eq!(fpcr_admits(traps), refused(0x9f00));
}

#[test]
fn every_bit_of_fpcr_is_checked() {
    assert_eq!(FPCR_CHECK_MASK, u64::MAX);
    for bit in 0..64 {
        let found = 1_u64 << bit;
        // FPCR as found, whole: a bit above 31 (RES0) is carried too.
        assert_eq!(fpcr_admits(found), refused(found), "bit {bit}");
    }
    assert_eq!(fpcr_admits(u64::MAX), refused(u64::MAX));
    assert_eq!(fpcr_admits(1 << 32 | 1), refused(1 << 32 | 1));
    // Never the x86 fault, whatever the value.
    for found in [1, 0x9f00, 1 << 40, u64::MAX] {
        assert!(!matches!(
            fpcr_admits(found),
            Err(Refusal::KernelUnavailable(KernelFault::Mxcsr { .. }))
        ));
    }
}

#[test]
fn the_fpcr_fields_partition_the_register() {
    assert_eq!(FPCR_CONTROLS & FPCR_AARCH32_ONLY, 0);
    assert_eq!(FPCR_CONTROLS & FPCR_RES0, 0);
    assert_eq!(FPCR_AARCH32_ONLY & FPCR_RES0, 0);
    assert_eq!(FPCR_CONTROLS | FPCR_AARCH32_ONLY | FPCR_RES0, u64::MAX);
    // Len (16-18) and Stride (20-21).
    assert_eq!(FPCR_AARCH32_ONLY, 0x0037_0000);
    // RES0: 3-7, 14 and 27-63.
    assert_eq!(FPCR_RES0, 0xffff_ffff_f800_40f8);
}
