//! Redeye's encoder runtime and annotator contract.
//!
//! # Interface (frozen)
//!
//! [`quant_i8`] is the exact Q8 seam: the [`quant_i8::Q8Kernels`] trait
//! every SIMD backend implements, its scalar oracle [`quant_i8::ScalarQ8`],
//! [`quant_i8::Q8Matrix`] and the linear layers. It is complete, and a
//! backend built against it today is the backend the encoder runs.
//!
//! [`encoder::EncoderError`], [`refusal::Refusal`] and
//! [`refusal::KernelFault`] are the errors it names; they are
//! `#[non_exhaustive]` so the encoder port adds variants without breaking a
//! backend. The certified primitives in [`prim`] are named and typed but
//! refuse every argument until they are ported, so the seam's binary32
//! `silu` and `softmax` defaults fail closed rather than compute with a
//! stand-in.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod encoder;
pub mod ops;
pub mod prim;
pub mod profile;
pub mod quant_i8;
pub mod refusal;
