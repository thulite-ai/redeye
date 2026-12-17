//! Redeye's encoder runtime and annotator contract.
//!
//! Includes the exact Q8 scalar reference ([`quant_i8`]), certified binary32
//! primitives ([`prim`]), safetensors loader ([`safetensors`]), multi-head
//! encoder and X-Ray span attribution runtime ([`encoder`],
//! [`encoder_bundle`], [`xray`]), and the model card / identity / framing /
//! cascade / annotator contract.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod appa;
pub mod bf16;
pub mod card;
pub mod cascade;
pub mod dd;
pub mod decide_lora;
pub mod encoder;
pub mod encoder_annotate;
pub mod encoder_bundle;
pub mod encoder_config;
pub mod encoder_joint;
pub mod encoder_runner;
pub mod encoder_text;
pub mod exec;
pub mod framing;
pub mod head_primitives;
pub mod identity;
pub mod joint_head;
pub mod layout;
pub mod ops;
pub mod option_text;
pub mod prim;
pub mod profile;
pub mod quant_i8;
pub mod question;
pub mod refusal;
pub mod safetensors;
pub mod scratch;
pub mod tier;
pub mod window;
pub mod xray;
