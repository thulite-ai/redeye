//! Dispatch validation: the kernels run only where the processor and its
//! operating system provide every feature they are compiled with, and only
//! under the profile's floating-point environment.
//!
//! The decision is a pure function of the raw words ([`CpuWords`]), so each
//! missing feature is tested by name on any host; [`read_cpu`] reads the
//! words from the processor. A brand name, AVX-512F alone, or a kernel's
//! register capacity proves nothing: each subset the kernels are compiled
//! with is checked, together with the XSAVE state the operating system has
//! enabled in XCR0 (SSE, AVX, the opmask registers, the upper halves of
//! ZMM0-15 and ZMM16-31). XGETBV runs only when CPUID reports OSXSAVE.
//!
//! The AVX-512BW kernels are compiled with `avx512f,avx512bw`, which Rust
//! extends to AVX2, FMA, F16C, AVX and SSE through SSE4.2; every one of those
//! is checked, although the kernels use no FMA (the profile forbids it) and
//! the compiler contracts nothing. The AVX-512 VNNI kernels additionally
//! require `avx512vnni` (CPUID leaf 7, subleaf 0, ECX bit 11).
//!
//! MXCSR is checked at every floating-point entry: its control bits must be
//! the profile's 0x1f80 (every exception masked, round to nearest, FTZ and
//! DAZ off); the six sticky exception flags are ignored, since ordinary
//! arithmetic sets them.
//!
//! # The AVX2 and NEON Q8 backends
//!
//! [`AVX2_REQUIREMENTS`] admits the AVX2 Q8 backend (`crate::Avx2Q8`):
//! its kernels are compiled with `avx2` alone, which Rust extends to AVX and
//! SSE through SSE4.2 and nothing more (no FMA, F16C, XSAVE or AVX-512), and
//! it needs XCR0's SSE and AVX state only. Every AVX2 requirement is also in
//! [`REQUIREMENTS`], so an AVX-512 admission implies an AVX2 one
//! ([`AdmittedAvx2::from_avx512`]). The AVX2 backend checks MXCSR at every
//! entry by the same rule ([`mxcsr_admits`]).
//!
//! The arm64 NEON Q8 backend (`crate::NeonQ8`) needs no feature check:
//! it is compiled only where the target itself enables NEON. At every entry
//! it checks FPCR ([`fpcr_admits`], [`FPCR_CHECK_MASK`]): the profile's FPCR
//! is zero in every bit, the arm64 counterpart of MXCSR 0x1f80 (round to
//! nearest even, subnormals kept, NaNs propagated, IEEE half precision, no
//! alternate handling, every exception trap disabled). FPCR has no sticky
//! flags (they are in FPSR, which is not checked).

use redeye_model::profile::{FPCR, MXCSR};
use redeye_model::refusal::{KernelFault, Refusal};

/// The raw processor words dispatch decides from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuWords {
    /// CPUID leaf 0's EAX: the highest standard leaf.
    pub max_leaf: u32,
    /// CPUID leaf 1's ECX.
    pub leaf1_ecx: u32,
    /// CPUID leaf 1's EDX.
    pub leaf1_edx: u32,
    /// CPUID leaf 7, subleaf 0's EBX (zero when the highest leaf is below 7).
    pub leaf7_ebx: u32,
    /// CPUID leaf 7, subleaf 0's ECX (zero when the highest leaf is below 7).
    pub leaf7_ecx: u32,
    /// XCR0 (zero when CPUID does not report OSXSAVE: XGETBV is not run).
    pub xcr0: u64,
}

/// Which word a requirement's bit is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Word {
    /// CPUID leaf 1's ECX.
    Leaf1Ecx,
    /// CPUID leaf 1's EDX.
    Leaf1Edx,
    /// CPUID leaf 7's EBX.
    Leaf7Ebx,
    /// CPUID leaf 7's ECX.
    Leaf7Ecx,
    /// XCR0.
    Xcr0,
}

/// One feature the kernels need: its name and its bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Requirement {
    /// The name a refusal carries.
    pub name: &'static str,
    /// The word.
    pub word: Word,
    /// The bit.
    pub bit: u32,
}

const fn need(name: &'static str, word: Word, bit: u32) -> Requirement {
    Requirement { name, word, bit }
}

/// CPUID leaf 1's ECX bit for OSXSAVE: the operating system has enabled
/// XSAVE, so XGETBV may run.
pub const OSXSAVE_BIT: u32 = 27;

/// The lowest highest-leaf at which leaf 7 exists.
pub const LEAF7: u32 = 7;

/// The name of the refusal when CPUID has no leaf 7.
pub const NO_LEAF7: &str = "cpuid-leaf-7";

/// Every feature checked for AVX-512BW, in the order checked: the first
/// missing one is the one refused.
pub const REQUIREMENTS: &[Requirement] = &[
    need("sse", Word::Leaf1Edx, 25),
    need("sse2", Word::Leaf1Edx, 26),
    need("sse3", Word::Leaf1Ecx, 0),
    need("ssse3", Word::Leaf1Ecx, 9),
    need("sse4.1", Word::Leaf1Ecx, 19),
    need("sse4.2", Word::Leaf1Ecx, 20),
    need("fma", Word::Leaf1Ecx, 12),
    need("osxsave", Word::Leaf1Ecx, OSXSAVE_BIT),
    need("avx", Word::Leaf1Ecx, 28),
    need("f16c", Word::Leaf1Ecx, 29),
    need("avx2", Word::Leaf7Ebx, 5),
    need("avx512f", Word::Leaf7Ebx, 16),
    need("avx512bw", Word::Leaf7Ebx, 30),
    need("xcr0-sse", Word::Xcr0, 1),
    need("xcr0-avx", Word::Xcr0, 2),
    need("xcr0-opmask", Word::Xcr0, 5),
    need("xcr0-zmm-hi256", Word::Xcr0, 6),
    need("xcr0-hi16-zmm", Word::Xcr0, 7),
];

/// MXCSR's six sticky exception flags, which the check ignores.
pub const MXCSR_STICKY: u32 = 0x3f;

/// Proof that dispatch admitted the processor this code runs on for AVX-512BW:
/// made only by [`admit`], from words read from the processor itself, never
/// from words a caller supplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Admitted(());

impl Admitted {
    /// Construct a static admission token after runtime admission has already
    /// succeeded on this processor.
    ///
    /// # Safety
    ///
    /// The caller must have already verified `admit().is_ok()` on this
    /// processor during the current process.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    pub(super) const unsafe fn assume_admitted() -> Self {
        Self(())
    }
}

/// Whether `words` has the requirement's bit.
#[must_use]
pub fn has(words: &CpuWords, r: Requirement) -> bool {
    let value = match r.word {
        Word::Leaf1Ecx => u64::from(words.leaf1_ecx),
        Word::Leaf1Edx => u64::from(words.leaf1_edx),
        Word::Leaf7Ebx => u64::from(words.leaf7_ebx),
        Word::Leaf7Ecx => u64::from(words.leaf7_ecx),
        Word::Xcr0 => words.xcr0,
    };
    value.checked_shr(r.bit).is_some_and(|v| v & 1 == 1)
}

/// Decide whether a processor with these words runs the AVX-512BW kernels:
/// refuse naming the first missing feature.
///
/// # Errors
///
/// `KernelUnavailable(FeatureMissing)`.
pub fn decide(words: &CpuWords) -> Result<(), Refusal> {
    let missing = |feature| Refusal::KernelUnavailable(KernelFault::FeatureMissing { feature });
    if words.max_leaf < LEAF7 {
        return Err(missing(NO_LEAF7));
    }
    for r in REQUIREMENTS {
        if !has(words, *r) {
            return Err(missing(r.name));
        }
    }
    Ok(())
}

/// Admit the processor this code runs on for AVX-512BW: [`decide`] over
/// [`read_cpu`].
///
/// # Errors
///
/// As [`decide`].
#[cfg(target_arch = "x86_64")]
pub fn admit() -> Result<Admitted, Refusal> {
    decide(&read_cpu())?;
    Ok(Admitted(()))
}

/// Check MXCSR's control bits against the profile's.
///
/// # Errors
///
/// `KernelUnavailable(Mxcsr)` with the value found.
pub fn mxcsr_admits(found: u32) -> Result<(), Refusal> {
    if found & !MXCSR_STICKY == MXCSR {
        Ok(())
    } else {
        Err(Refusal::KernelUnavailable(KernelFault::Mxcsr { found }))
    }
}

/// The processor's words.
#[cfg(target_arch = "x86_64")]
#[must_use]
pub fn read_cpu() -> CpuWords {
    use core::arch::x86_64::__cpuid_count;
    let max_leaf = __cpuid_count(0, 0).eax;
    let leaf1 = __cpuid_count(1, 0);
    let leaf7 = (max_leaf >= LEAF7).then(|| __cpuid_count(LEAF7, 0));
    let xcr0 = if leaf1
        .ecx
        .checked_shr(OSXSAVE_BIT)
        .is_some_and(|v| v & 1 == 1)
    {
        let (low, high): (u32, u32);
        // SAFETY: CPUID reports OSXSAVE, so the operating system has set
        // CR4.OSXSAVE and XGETBV with ECX = 0 (XCR0) cannot fault; it reads
        // no memory and writes only EAX and EDX.
        unsafe {
            core::arch::asm!(
                "xgetbv",
                in("ecx") 0_u32,
                out("eax") low,
                out("edx") high,
                options(nomem, nostack, preserves_flags),
            );
        }
        (u64::from(high) << 32) | u64::from(low)
    } else {
        0
    };
    CpuWords {
        max_leaf,
        leaf1_ecx: leaf1.ecx,
        leaf1_edx: leaf1.edx,
        leaf7_ebx: leaf7.map_or(0, |r| r.ebx),
        leaf7_ecx: leaf7.map_or(0, |r| r.ecx),
        xcr0,
    }
}

/// MXCSR as it is now, on an admitted processor.
#[cfg(target_arch = "x86_64")]
#[must_use]
pub fn read_mxcsr(_admitted: Admitted) -> u32 {
    let mut value = 0_u32;
    // SAFETY: admission proved SSE and XCR0's SSE state, so STMXCSR cannot
    // fault; it stores the 4-byte MXCSR at `value`, a live, aligned local,
    // and changes no register or flag.
    unsafe {
        core::arch::asm!(
            "stmxcsr [{}]",
            in(reg) &raw mut value,
            options(nostack, preserves_flags),
        );
    }
    value
}

/// MXCSR as it is now, on any x86-64 target compiled with SSE2 (every
/// x86-64 target: SSE2 is part of the x86-64 baseline and its ABI), with no
/// backend admitted: the floating-point environment the scalar backend's
/// binary32 arithmetic runs in.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[must_use]
pub fn read_mxcsr_baseline() -> u32 {
    let mut value = 0_u32;
    // SAFETY: this code is compiled with SSE2 enabled, and on x86-64 the
    // operating system must enable SSE state for the ABI's own binary32
    // arithmetic, so STMXCSR cannot fault; it stores the 4-byte MXCSR at
    // `value`, a live, aligned local, and changes no register or flag.
    unsafe {
        core::arch::asm!(
            "stmxcsr [{}]",
            in(reg) &raw mut value,
            options(nostack, preserves_flags),
        );
    }
    value
}

/// The host's floating-point environment checked against the profile with
/// no backend admitted: MXCSR's control bits ([`mxcsr_admits`]) on x86-64,
/// FPCR ([`fpcr_admits`]) on arm64 with NEON, and nothing to check on any
/// other target (whose binary32 arithmetic has no such control register the
/// compiler leaves to the program). The scalar backend's entry
/// ([`crate::BestQ8`]) calls it, so a worker thread computing on the scalar
/// oracle checks its environment as every SIMD backend's does.
///
/// # Errors
///
/// `KernelUnavailable(Mxcsr)` or `KernelUnavailable(Fpcr)` with the value
/// found.
pub fn host_fp_env() -> Result<(), Refusal> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        mxcsr_admits(read_mxcsr_baseline())
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        fpcr_admits(read_fpcr())
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The AVX-512 VNNI Q8 backend's admission.
// ---------------------------------------------------------------------------

/// Every feature the AVX-512 VNNI Q8 backend needs: [`REQUIREMENTS`] plus
/// `avx512vnni` (CPUID leaf 7, subleaf 0, ECX bit 11).
pub const VNNI_REQUIREMENTS: &[Requirement] = &[
    need("sse", Word::Leaf1Edx, 25),
    need("sse2", Word::Leaf1Edx, 26),
    need("sse3", Word::Leaf1Ecx, 0),
    need("ssse3", Word::Leaf1Ecx, 9),
    need("sse4.1", Word::Leaf1Ecx, 19),
    need("sse4.2", Word::Leaf1Ecx, 20),
    need("fma", Word::Leaf1Ecx, 12),
    need("osxsave", Word::Leaf1Ecx, OSXSAVE_BIT),
    need("avx", Word::Leaf1Ecx, 28),
    need("f16c", Word::Leaf1Ecx, 29),
    need("avx2", Word::Leaf7Ebx, 5),
    need("avx512f", Word::Leaf7Ebx, 16),
    need("avx512bw", Word::Leaf7Ebx, 30),
    need("avx512vnni", Word::Leaf7Ecx, 11),
    need("xcr0-sse", Word::Xcr0, 1),
    need("xcr0-avx", Word::Xcr0, 2),
    need("xcr0-opmask", Word::Xcr0, 5),
    need("xcr0-zmm-hi256", Word::Xcr0, 6),
    need("xcr0-hi16-zmm", Word::Xcr0, 7),
];

/// Proof that dispatch admitted this processor for AVX-512 VNNI Q8 kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmittedVnni(());

impl AdmittedVnni {
    /// Every VNNI admission is a strict superset of [`REQUIREMENTS`].
    #[must_use]
    pub fn as_avx512(self) -> Admitted {
        Admitted(())
    }

    /// Construct a static VNNI admission token after runtime admission has
    /// already succeeded on this processor.
    ///
    /// # Safety
    ///
    /// The caller must have already verified `admit_vnni().is_ok()` on this
    /// processor during the current process.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    pub(super) const unsafe fn assume_admitted() -> Self {
        Self(())
    }
}

/// Decide whether a processor with these words runs the AVX-512 VNNI Q8
/// backend.
///
/// # Errors
///
/// `KernelUnavailable(FeatureMissing)`.
pub fn decide_vnni(words: &CpuWords) -> Result<(), Refusal> {
    let missing = |feature| Refusal::KernelUnavailable(KernelFault::FeatureMissing { feature });
    if words.max_leaf < LEAF7 {
        return Err(missing(NO_LEAF7));
    }
    for r in VNNI_REQUIREMENTS {
        if !has(words, *r) {
            return Err(missing(r.name));
        }
    }
    Ok(())
}

/// Admit this processor for AVX-512 VNNI Q8 kernels: [`decide_vnni`] over
/// [`read_cpu`].
///
/// # Errors
///
/// As [`decide_vnni`].
#[cfg(target_arch = "x86_64")]
pub fn admit_vnni() -> Result<AdmittedVnni, Refusal> {
    decide_vnni(&read_cpu())?;
    Ok(AdmittedVnni(()))
}

// ---------------------------------------------------------------------------
// The AVX2 Q8 backend's admission.
// ---------------------------------------------------------------------------

/// Every feature the AVX2 Q8 backend needs, in the order checked: what Rust
/// compiles `#[target_feature(enable = "avx2")]` with (AVX2, AVX and SSE
/// through SSE4.2), and the XSAVE state the operating system must have
/// enabled for the YMM registers (OSXSAVE, then XCR0's SSE and AVX bits). No
/// AVX-512 feature or state, no FMA and no F16C: the kernels are not compiled
/// with them. Each entry is also in [`REQUIREMENTS`] at the same word and bit.
pub const AVX2_REQUIREMENTS: &[Requirement] = &[
    need("sse", Word::Leaf1Edx, 25),
    need("sse2", Word::Leaf1Edx, 26),
    need("sse3", Word::Leaf1Ecx, 0),
    need("ssse3", Word::Leaf1Ecx, 9),
    need("sse4.1", Word::Leaf1Ecx, 19),
    need("sse4.2", Word::Leaf1Ecx, 20),
    need("osxsave", Word::Leaf1Ecx, OSXSAVE_BIT),
    need("avx", Word::Leaf1Ecx, 28),
    need("avx2", Word::Leaf7Ebx, 5),
    need("xcr0-sse", Word::Xcr0, 1),
    need("xcr0-avx", Word::Xcr0, 2),
];

/// Proof that dispatch admitted the processor this code runs on for the
/// AVX2 Q8 backend: made only by [`admit_avx2`], from words read from the
/// processor itself, or from an AVX-512 [`Admitted`], never from words a
/// caller supplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmittedAvx2(());

impl AdmittedAvx2 {
    /// The AVX2 admission an AVX-512 admission implies: [`decide`] checks
    /// leaf 7 and every requirement in [`AVX2_REQUIREMENTS`] at the same
    /// word and bit ([`REQUIREMENTS`] is a strict superset), so a processor
    /// [`admit`] admitted has every AVX2 requirement.
    #[must_use]
    pub fn from_avx512(_admitted: Admitted) -> AdmittedAvx2 {
        AdmittedAvx2(())
    }

    /// Construct a static AVX2 admission token after runtime admission has
    /// already succeeded on this processor.
    ///
    /// # Safety
    ///
    /// The caller must have already verified `admit_avx2().is_ok()` on this
    /// processor during the current process.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    pub(super) const unsafe fn assume_admitted() -> Self {
        Self(())
    }
}

/// Decide whether a processor with these words runs the AVX2 Q8 backend:
/// refuse naming the first missing feature of [`AVX2_REQUIREMENTS`].
///
/// # Errors
///
/// `KernelUnavailable(FeatureMissing)`, naming [`NO_LEAF7`] when CPUID has
/// no leaf 7 (where AVX2's bit is).
pub fn decide_avx2(words: &CpuWords) -> Result<(), Refusal> {
    let missing = |feature| Refusal::KernelUnavailable(KernelFault::FeatureMissing { feature });
    if words.max_leaf < LEAF7 {
        return Err(missing(NO_LEAF7));
    }
    for r in AVX2_REQUIREMENTS {
        if !has(words, *r) {
            return Err(missing(r.name));
        }
    }
    Ok(())
}

/// Admit the processor this code runs on for the AVX2 Q8 backend:
/// [`decide_avx2`] over [`read_cpu`].
///
/// # Errors
///
/// As [`decide_avx2`].
#[cfg(target_arch = "x86_64")]
pub fn admit_avx2() -> Result<AdmittedAvx2, Refusal> {
    decide_avx2(&read_cpu())?;
    Ok(AdmittedAvx2(()))
}

/// MXCSR as it is now, on a processor admitted for AVX2.
#[cfg(target_arch = "x86_64")]
#[must_use]
pub fn read_mxcsr_avx2(_admitted: AdmittedAvx2) -> u32 {
    let mut value = 0_u32;
    // SAFETY: admission proved SSE and XCR0's SSE state, so STMXCSR cannot
    // fault; it stores the 4-byte MXCSR at `value`, a live, aligned local,
    // and changes no register or flag.
    unsafe {
        core::arch::asm!(
            "stmxcsr [{}]",
            in(reg) &raw mut value,
            options(nostack, preserves_flags),
        );
    }
    value
}

// ---------------------------------------------------------------------------
// FPCR, the NEON Q8 backend's floating-point environment.
// Every bit of the AArch64 FPCR (Arm ARM, DDI 0487, FPCR):
//
//   bit  0     FIZ   flush subnormal inputs to zero (FEAT_AFP)
//   bit  1     AH    alternate floating-point handling (FEAT_AFP)
//   bit  2     NEP   scalar results keep the vector's other elements
//                    (FEAT_AFP)
//   bits 3-7   RES0
//   bit  8     IOE   invalid-operation trap enable
//   bit  9     DZE   divide-by-zero trap enable
//   bit  10    OFE   overflow trap enable
//   bit  11    UFE   underflow trap enable
//   bit  12    IXE   inexact trap enable
//   bit  13    EBF   extended BFloat16 behaviour (FEAT_EBF16)
//   bit  14    RES0
//   bit  15    IDE   input-denormal trap enable
//   bits 16-18 Len   AArch32 only: no function in AArch64 state
//   bit  19    FZ16  flush half-precision subnormals to zero (FEAT_FP16)
//   bits 20-21 Stride AArch32 only: no function in AArch64 state
//   bits 22-23 RMode rounding: 0b00 to nearest even, 0b01 toward +inf,
//                    0b10 toward -inf, 0b11 toward zero
//   bit  24    FZ    flush binary32 and binary64 subnormals to zero
//   bit  25    DN    default NaN
//   bit  26    AHP   alternative (non-IEEE) half precision
//   bits 27-63 RES0
//
// The profile needs every one of them zero: RMode 0b00 and FZ, DN, AHP, FZ16,
// FIZ and AH clear give IEEE binary32 with round to nearest even, gradual
// underflow and propagated NaNs; trap enables clear are MXCSR's masked
// exceptions; NEP clear keeps the scalar instructions the compiler emits
// as it assumes; EBF and the AArch32 fields do not change binary32
// arithmetic but have no reason to be set; a RES0 bit that a later
// architecture defines is refused until it is read. So the check is the
// whole register: zero.
// ---------------------------------------------------------------------------

/// FPCR.FIZ (bit 0, `FEAT_AFP`): flush subnormal inputs to zero.
pub const FPCR_FIZ: u64 = 1 << 0;
/// FPCR.AH (bit 1, `FEAT_AFP`): alternate floating-point handling.
pub const FPCR_AH: u64 = 1 << 1;
/// FPCR.NEP (bit 2, `FEAT_AFP`): scalar results keep the other elements of
/// the destination vector.
pub const FPCR_NEP: u64 = 1 << 2;
/// FPCR.IOE (bit 8): the invalid-operation trap enable.
pub const FPCR_IOE: u64 = 1 << 8;
/// FPCR.DZE (bit 9): the divide-by-zero trap enable.
pub const FPCR_DZE: u64 = 1 << 9;
/// FPCR.OFE (bit 10): the overflow trap enable.
pub const FPCR_OFE: u64 = 1 << 10;
/// FPCR.UFE (bit 11): the underflow trap enable.
pub const FPCR_UFE: u64 = 1 << 11;
/// FPCR.IXE (bit 12): the inexact trap enable.
pub const FPCR_IXE: u64 = 1 << 12;
/// FPCR.EBF (bit 13, `FEAT_EBF16`): extended `BFloat16` behaviour.
pub const FPCR_EBF: u64 = 1 << 13;
/// FPCR.IDE (bit 15): the input-denormal trap enable.
pub const FPCR_IDE: u64 = 1 << 15;
/// FPCR.FZ16 (bit 19, `FEAT_FP16`): flush half-precision subnormals to zero.
pub const FPCR_FZ16: u64 = 1 << 19;
/// `FPCR.RMode` (bits 22-23): the rounding mode; the profile's is 0b00, to
/// nearest with ties to even.
pub const FPCR_RMODE: u64 = 0b11 << 22;
/// FPCR.FZ (bit 24): flush binary32 and binary64 subnormals to zero.
pub const FPCR_FZ: u64 = 1 << 24;
/// FPCR.DN (bit 25): default NaN instead of propagating the operand's.
pub const FPCR_DN: u64 = 1 << 25;
/// FPCR.AHP (bit 26): the alternative, non-IEEE half-precision format.
pub const FPCR_AHP: u64 = 1 << 26;

/// Every FPCR control arm64 defines.
pub const FPCR_CONTROLS: u64 = FPCR_FIZ
    | FPCR_AH
    | FPCR_NEP
    | FPCR_IOE
    | FPCR_DZE
    | FPCR_OFE
    | FPCR_UFE
    | FPCR_IXE
    | FPCR_EBF
    | FPCR_IDE
    | FPCR_FZ16
    | FPCR_RMODE
    | FPCR_FZ
    | FPCR_DN
    | FPCR_AHP;

/// FPCR.Len (bits 16-18) and FPCR.Stride (bits 20-21): `AArch32` vector
/// fields with no function in arm64 state, kept for context switches.
pub const FPCR_AARCH32_ONLY: u64 = (0b111 << 16) | (0b11 << 20);

/// FPCR's RES0 bits: 3-7, 14 and 27-63.
pub const FPCR_RES0: u64 = (0b1_1111 << 3) | (1 << 14) | (u64::MAX << 27);

/// The FPCR bits [`fpcr_admits`] requires clear: every bit, the controls,
/// the `AArch32` fields and RES0 (the three partition the register).
pub const FPCR_CHECK_MASK: u64 = FPCR_CONTROLS | FPCR_AARCH32_ONLY | FPCR_RES0;

/// Check FPCR against the profile: every bit of [`FPCR_CHECK_MASK`] clear.
/// A pure function, compiled and tested on every target.
///
/// # Errors
///
/// `KernelUnavailable(Fpcr)` with FPCR as found, all 64 bits.
pub fn fpcr_admits(found: u64) -> Result<(), Refusal> {
    if found & FPCR_CHECK_MASK == FPCR {
        Ok(())
    } else {
        Err(Refusal::KernelUnavailable(KernelFault::Fpcr { found }))
    }
}

/// FPCR as it is now. Compiled only for an arm64 target with NEON, where
/// the floating-point and SIMD unit is part of the target's ABI.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[must_use]
pub fn read_fpcr() -> u64 {
    let value: u64;
    // SAFETY: on a target compiled with NEON the floating-point and SIMD
    // unit is enabled for this code (the hard-float ABI passes floats in its
    // registers), so MRS of FPCR cannot trap; it reads no memory, writes one
    // general register and changes no flag.
    unsafe {
        core::arch::asm!(
            "mrs {}, fpcr",
            out(reg) value,
            options(nomem, nostack, preserves_flags),
        );
    }
    value
}
