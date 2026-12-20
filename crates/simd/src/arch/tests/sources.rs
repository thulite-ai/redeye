//! Static source audits of the AVX2 and NEON Q8 kernels, read as text on
//! every host: each compiled with its one feature and nothing more, no
//! instruction outside its integer set named by the integer kernels, every
//! vector load in one place over whole `chunks_exact` chunks or whole arrays,
//! and attention kernels naming only unfused binary32 load, store, broadcast,
//! multiply and add.

use std::borrow::ToOwned;
use std::string::String;
use std::vec::Vec;

/// The end of the attention kernels' banner line in each backend file.
const ATTENTION: &str = "independent binary32 outputs per register.";

/// The code of a source file: every line that is not a comment.
fn code(source: &str) -> String {
    source
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The integer kernels' code (from the `kernel!` macro to the attention
/// section) and the attention kernels' code (from there to the end).
fn parts(source: &str) -> (String, String) {
    let (before, attention) = source.split_once(ATTENTION).expect("the attention section");
    let (_, integer) = before
        .split_once("macro_rules! kernel")
        .expect("the kernel macro");
    (code(integer), code(attention))
}

/// Every identifier in `code` ending with `suffix`.
fn names_ending(code: &str, suffix: &str) -> Vec<String> {
    code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|w| w.ends_with(suffix))
        .map(ToOwned::to_owned)
        .collect()
}

#[test]
fn the_avx2_kernels_are_compiled_with_avx2_alone_and_name_only_integer_instructions() {
    let source = include_str!("../q8_avx2.rs");
    let code = code(source);
    assert_eq!(
        code.matches("#[target_feature(enable = \"avx2\")]").count(),
        1,
        "one macro carries the one feature"
    );
    assert_eq!(code.matches("target_feature").count(), 1);
    for banned in [
        "_mm512", "avx512", "fma", "vnni", "dpbusd", "dpwssd", "cvtepu8", "maskload", "_pd", "_ss",
        "_sd", "f64",
    ] {
        assert!(!code.contains(banned), "q8_avx2.rs names {banned}");
    }
    let (integer, attention) = parts(source);
    for banned in ["_ps", "f32"] {
        assert!(
            !integer.contains(banned),
            "q8_avx2.rs's integer kernels name {banned}"
        );
    }
    // The attention kernels' binary32 instructions: these six, and every add
    // the one inside the multiply-then-add.
    for name in names_ending(&attention, "_ps") {
        assert!(
            [
                "_mm256_loadu_ps",
                "_mm256_storeu_ps",
                "_mm256_set1_ps",
                "_mm256_setzero_ps",
                "_mm256_mul_ps",
                "_mm256_add_ps",
            ]
            .contains(&name.as_str()),
            "q8_avx2.rs's attention names {name}"
        );
    }
    assert!(attention.contains("_mm256_add_ps(acc, _mm256_mul_ps(a, b))"));
    assert_eq!(attention.matches("_mm256_add_ps(").count(), 1);
    assert_eq!(attention.matches("_mm256_loadu_ps(").count(), 1);
    assert_eq!(attention.matches("_mm256_storeu_ps(").count(), 1);
    for needed in [
        "_mm256_loadu_si256",
        "_mm256_cvtepi8_epi16",
        "_mm256_extracti128_si256::<1>",
        "_mm256_madd_epi16",
        "_mm256_add_epi32",
        "pub(crate) const CHUNK: usize = 32;",
        "pub(crate) const TILE: usize = 4;",
    ] {
        assert!(code.contains(needed), "q8_avx2.rs lacks {needed}");
    }
    // The one integer load, inside `load`, which every caller feeds a whole
    // chunk; the one binary32 load and store, inside `load8` and `store8`,
    // which take whole eight-value arrays.
    assert_eq!(code.matches("_mm256_loadu_si256(").count(), 1);
    assert_eq!(integer.matches(".as_ptr()").count(), 1);
    assert_eq!(attention.matches(".as_ptr()").count(), 1);
    assert_eq!(attention.matches(".as_mut_ptr()").count(), 1);
    assert!(attention.contains("fn load8(c: &[f32; LANES])"));
    assert!(attention.contains("fn store8(c: &mut [f32; LANES], v: __m256)"));
    assert!(!code.contains(".chunks(CHUNK)"));
}

#[test]
fn the_neon_kernels_are_compiled_with_neon_alone_and_name_only_baseline_integer_instructions() {
    let source = include_str!("../q8_neon.rs");
    let code = code(source);
    assert_eq!(
        code.matches("#[target_feature(enable = \"neon\")]").count(),
        1,
        "one macro carries the one feature"
    );
    assert_eq!(code.matches("target_feature").count(), 1);
    for banned in [
        "vdot", "dotprod", "i8mm", "mmla", "sdot", "usdot", "_f64", "vcvt", "vfma", "vfms", "vmla",
        "vmls", "fmla", "f64",
    ] {
        assert!(!code.contains(banned), "q8_neon.rs names {banned}");
    }
    let (integer, attention) = parts(source);
    for banned in ["_f32", "f32"] {
        assert!(
            !integer.contains(banned),
            "q8_neon.rs's integer kernels name {banned}"
        );
    }
    // The attention kernels' binary32 instructions: these five, and every
    // add the one inside the multiply-then-add.
    for name in names_ending(&attention, "_f32") {
        assert!(
            [
                "vld1q_f32",
                "vst1q_f32",
                "vdupq_n_f32",
                "vmulq_f32",
                "vaddq_f32"
            ]
            .contains(&name.as_str()),
            "q8_neon.rs's attention names {name}"
        );
    }
    assert!(attention.contains("vaddq_f32(acc, vmulq_f32(a, b))"));
    assert_eq!(attention.matches("vaddq_f32(").count(), 1);
    assert_eq!(attention.matches("vld1q_f32(").count(), 1);
    assert_eq!(attention.matches("vst1q_f32(").count(), 1);
    for needed in [
        "vld1q_s8",
        "vmull_s8(vget_low_s8(x), vget_low_s8(w))",
        "vmull_high_s8(x, w)",
        "vpadalq_s16(vpadalq_s16(acc, lo), hi)",
        "vaddvq_s32",
        "pub(crate) const CHUNK: usize = 16;",
        "pub(crate) const TILE: usize = 4;",
    ] {
        assert!(code.contains(needed), "q8_neon.rs lacks {needed}");
    }
    assert_eq!(code.matches("vld1q_s8(").count(), 1);
    assert_eq!(integer.matches(".as_ptr()").count(), 1);
    assert_eq!(attention.matches(".as_ptr()").count(), 1);
    assert_eq!(attention.matches(".as_mut_ptr()").count(), 1);
    assert!(attention.contains("fn load4(c: &[f32; LANES])"));
    assert!(attention.contains("fn store4(c: &mut [f32; LANES], v: float32x4_t)"));
    assert!(!code.contains(".chunks(CHUNK)"));
}

#[test]
fn the_neon_dotprod_kernels_are_compiled_with_neon_dotprod_and_name_only_sdot_integer_instructions()
{
    let source = include_str!("../q8_neon_dotprod.rs");
    let code = code(source);
    assert_eq!(
        code.matches("#[target_feature(enable = \"neon,dotprod\")]")
            .count(),
        1,
        "one macro carries the exact neon,dotprod feature pair"
    );
    assert_eq!(code.matches("target_feature").count(), 1);
    for banned in [
        "i8mm", "mmla", "usdot", "_f64", "vcvt", "vfma", "vfms", "vmla", "vmls", "fmla", "f64",
        "_f32",
    ] {
        assert!(!code.contains(banned), "q8_neon_dotprod.rs names {banned}");
    }
    for needed in [
        "sdot {acc:v}.4s, {x:v}.16b, {w:v}.16b",
        "vld1q_s8",
        "vaddvq_s32",
    ] {
        assert!(code.contains(needed), "q8_neon_dotprod.rs lacks {needed}");
    }
    assert_eq!(code.matches("vld1q_s8(").count(), 1);
    assert_eq!(code.matches(".as_ptr()").count(), 1);
    assert!(!code.contains(".chunks(CHUNK)"));
}
