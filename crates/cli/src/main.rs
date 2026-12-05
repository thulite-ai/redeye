//! `redeye`: one binary for pipes, hooks and MCP servers.
//!
//! # Interface (frozen)
//!
//! Subcommands: `scan`, `xray`, `mcp-proxy`, `hook`, `bench`, `kit`,
//! `policy`. Exit codes: [`Exit::Clean`] 0, [`Exit::Flagged`] 1,
//! [`Exit::Refused`] 2 (refused or unknown; fail closed), [`Exit::Usage`] 64.
//! Each subcommand is filled by a later slice; until then it refuses with 2,
//! never a silent clean. Arguments are read as the operating system gives
//! them; one that is not UTF-8, wherever it stands, is refused with 2 before
//! anything else is read.
#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::io::Write as _;
use std::process::ExitCode;

/// The process's exit status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Exit {
    /// Nothing flagged.
    Clean = 0,
    /// Something flagged (watch mode exits clean unless `--fail-on-flag`).
    #[allow(dead_code, reason = "frozen code, used once scan lands")]
    Flagged = 1,
    /// Refused or unknown: over-limit input, a kit that failed admission, a
    /// policy refusal, or a subcommand not yet built.
    Refused = 2,
    /// The command line is wrong.
    Usage = 64,
}

impl From<Exit> for ExitCode {
    fn from(exit: Exit) -> Self {
        Self::from(exit as u8)
    }
}

/// The subcommands, by name.
const SUBCOMMANDS: [&str; 7] = [
    "scan",
    "xray",
    "mcp-proxy",
    "hook",
    "bench",
    "kit",
    "policy",
];

const USAGE: &str = "usage: redeye <scan|xray|mcp-proxy|hook|bench|kit|policy> [args]\n";

fn run(args: &[String]) -> Exit {
    let mut err = std::io::stderr().lock();
    match args.first().map(String::as_str) {
        Some("--version") => {
            let _ = writeln!(std::io::stdout(), "redeye {}", env!("CARGO_PKG_VERSION"));
            Exit::Clean
        }
        Some("--help" | "-h") => {
            let _ = write!(std::io::stdout(), "{USAGE}");
            Exit::Clean
        }
        Some(name) if SUBCOMMANDS.contains(&name) => {
            let _ = writeln!(err, "redeye {name}: not built in this version; refusing");
            Exit::Refused
        }
        _ => {
            let _ = write!(err, "{USAGE}");
            Exit::Usage
        }
    }
}

/// The arguments as UTF-8, or the 1-based position of the first that is
/// not.
fn utf8_args(os: impl IntoIterator<Item = OsString>) -> Result<Vec<String>, usize> {
    os.into_iter()
        .enumerate()
        .map(|(at, arg)| arg.into_string().map_err(|_| at.saturating_add(1)))
        .collect()
}

/// [`run`] on the operating system's arguments: one that is not UTF-8 is
/// refused (status 2) without a panic.
fn dispatch(os: impl IntoIterator<Item = OsString>) -> Exit {
    match utf8_args(os) {
        Ok(args) => run(&args),
        Err(at) => {
            let _ = writeln!(
                std::io::stderr().lock(),
                "redeye: argument {at} is not valid UTF-8; refusing"
            );
            Exit::Refused
        }
    }
}

fn main() -> ExitCode {
    dispatch(std::env::args_os().skip(1)).into()
}

#[cfg(test)]
mod tests {
    use super::{Exit, SUBCOMMANDS, dispatch, run, utf8_args};
    use std::ffi::OsString;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn exit_codes_are_frozen() {
        assert_eq!(Exit::Clean as u8, 0);
        assert_eq!(Exit::Flagged as u8, 1);
        assert_eq!(Exit::Refused as u8, 2);
        assert_eq!(Exit::Usage as u8, 64);
    }

    #[test]
    fn unbuilt_subcommands_refuse_and_unknown_is_usage() {
        for name in SUBCOMMANDS {
            assert_eq!(run(&args(&[name])), Exit::Refused, "{name}");
        }
        assert_eq!(run(&args(&[])), Exit::Usage);
        assert_eq!(run(&args(&["frobnicate"])), Exit::Usage);
        assert_eq!(run(&args(&["--version"])), Exit::Clean);
    }

    #[test]
    fn utf8_arguments_pass_through_to_run() {
        let os = ["--version", "x"].map(OsString::from);
        assert_eq!(utf8_args(os.clone()), Ok(args(&["--version", "x"])));
        assert_eq!(dispatch(os), Exit::Clean);
        assert_eq!(dispatch(Vec::new()), Exit::Usage);
    }

    #[cfg(unix)]
    #[test]
    fn a_non_utf8_argument_anywhere_is_refused() {
        use std::os::unix::ffi::OsStringExt as _;
        let bad = || OsString::from_vec(vec![b'a', 0xff, 0xfe]);
        assert_eq!(utf8_args([bad()]), Err(1));
        assert_eq!(utf8_args([OsString::from("scan"), bad()]), Err(2));
        // Refused before dispatch, even where the stub ignores the argument.
        assert_eq!(
            dispatch([OsString::from("--version"), bad()]),
            Exit::Refused
        );
        assert_eq!(dispatch([bad()]), Exit::Refused);
    }
}
