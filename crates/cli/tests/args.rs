//! The built `redeye` binary given arguments the operating system allows
//! but Unicode does not: each is refused with status 2, never a panic.
#![forbid(unsafe_code)]
#![cfg(unix)]
#![allow(
    clippy::expect_used,
    reason = "a test: a binary that will not start fails it"
)]

use std::ffi::OsString;
use std::os::unix::ffi::OsStringExt as _;
use std::process::{Command, Output};

/// `redeye` run with `args`.
fn redeye(args: &[OsString]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_redeye"))
        .args(args)
        .output()
        .expect("the redeye binary runs")
}

/// An argument that is not UTF-8: a lone continuation byte and a byte no
/// UTF-8 sequence holds.
fn not_utf8() -> OsString {
    OsString::from_vec(b"scan\x80\xff".to_vec())
}

#[test]
fn a_non_utf8_argument_is_refused_with_status_2_and_no_panic() {
    for (args, at) in [
        (vec![not_utf8()], 1),
        (vec![OsString::from("scan"), not_utf8()], 2),
        // `--version` alone exits 0; the bad trailing argument still refuses.
        (vec![OsString::from("--version"), not_utf8()], 2),
    ] {
        let out = redeye(&args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(out.stdout.is_empty(), "{args:?}");
        assert!(!stderr.contains("panicked"), "{args:?}: {stderr}");
        assert_eq!(
            stderr,
            format!("redeye: argument {at} is not valid UTF-8; refusing\n"),
            "{args:?}"
        );
    }
}

#[test]
fn utf8_arguments_still_reach_the_commands() {
    let version = redeye(&[OsString::from("--version")]);
    assert_eq!(version.status.code(), Some(0));
    let scan = redeye(&[OsString::from("scan"), OsString::from("ünïcödé")]);
    assert_eq!(scan.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&scan.stderr).contains("not built in this version"));
}
