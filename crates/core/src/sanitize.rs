//! Outbound DLP sanitizers: a closed set of pure, deterministic checks that
//! one string may cross `self -> public`, as a web search's query or a web
//! fetch's URL.
//!
//! Its one caller in this crate is [`crate::eval::evaluate`], for an
//! `appa-v2` contract's `sanitizer = { kind = "outbound_dlp_v1", ... }`; a
//! front end may also call [`check_outbound`] directly. A verdict allows
//! nothing by itself; it is evidence an evaluator may weigh, beside every
//! other gate, and the trajectory's own audience never widens.
//!
//! # `OutboundDlpV1`
//!
//! One string is judged in this order, and the first rule that refuses
//! names the reason, so a verdict is a function of the input alone:
//!
//! 1. The trajectory: a credential the secrets head flagged, or a
//!    confidentiality class above `Workspace` (`Restricted`, `Secret`),
//!    refuses before a byte of the text is read
//!    ([`SanitizeReason::PrivateDataTaint`]).
//! 2. Size: past [`SEARCH_QUERY_BYTES_MAX`] or [`FETCH_URL_BYTES_MAX`]
//!    ([`SanitizeReason::TooLong`]); empty or spaces only
//!    ([`SanitizeReason::Empty`]).
//! 3. Characters: any control character (NUL, CR, LF, tab, DEL, C1), line
//!    or paragraph separator, bidirectional control, zero-width or other
//!    invisible format character, tag or variation selector
//!    ([`SanitizeReason::ControlOrMultiline`]); then any other non-ASCII
//!    character ([`SanitizeReason::NonAscii`]). Version 1 reads ASCII only,
//!    so no look-alike, full-width or invisible spelling of a secret gets
//!    past the ASCII rules below.
//! 4. For a URL, its shape: only `http://` and `https://`, in any case
//!    ([`SanitizeReason::UnsupportedUrlScheme`]); no user information
//!    ([`SanitizeReason::CredentialUrl`]); a host that is a DNS name or a
//!    canonical address, never a numeric spelling a browser would read as
//!    an address, a space, a backslash, a malformed or double percent
//!    escape, or bytes that decode to invalid UTF-8
//!    ([`SanitizeReason::MalformedUrl`]); a host that is no loopback,
//!    private, link-local, shared, reserved or documentation address, no
//!    single-label or local name ([`SanitizeReason::LocalPathOrPrivateHost`]).
//!    The rest is percent-decoded once, and the decoded bytes are held to
//!    rule 3 again. A path, query or fragment parameter whose decoded name,
//!    or any part of it between `[` and `]`, is a credential's (`token`,
//!    `api_key`, `sig`, `session`, `user[password]`, `userPassword`, ...)
//!    refuses ([`SanitizeReason::CredentialUrl`]).
//! 5. Content, over the query, or over the raw URL and its decoded rest: a
//!    private key's armour, five dashes or RFC 4716's four
//!    ([`SanitizeReason::PrivateKeyHeader`]); a known credential prefix
//!    with a random-looking body, a `Bearer` or `Basic` credential, a
//!    `password=`-style assignment with a value
//!    ([`SanitizeReason::SecretPrefix`]); a window of
//!    [`ENTROPY_RUN_BYTES_MIN`] base64-like characters, anywhere in a
//!    longer run, whose Shannon entropy reaches [`ENTROPY_MILLIBITS_MIN`]
//!    and that mixes classes as a random token does and English words do
//!    not, or [`HEX_RUN_DIGITS_MIN`] hex digits in one run
//!    ([`SanitizeReason::HighEntropyRun`]).
//! 6. Places: a local path (`/home/`, `/etc/` and the other listed
//!    directories in any case, `/Users/` in its own case, each after `/` or
//!    `.` too, `~/`, `$HOME/`, `C:\`, `\\host\`, `file:`), a non-global
//!    address, a local name, or a `scheme://` URL inside the text whose host
//!    is one of those or a numeric spelling of an address, or which carries
//!    user information or a credential parameter
//!    ([`SanitizeReason::LocalPathOrPrivateHost`],
//!    [`SanitizeReason::CredentialUrl`]).
//!
//! [`credential_in`] reads only rule 5's first two classes (a key's
//! armour, a credential prefix, a `Bearer` or `Basic` credential, a
//! `password=`-style assignment) over text of any length and characters,
//! for a front end that judges longer text, such as a client's reply to a
//! server's request, than a query or URL may be. It skips rules 1 to 4, 6
//! and the entropy rules, which read such text as one too long or too
//! random to leave.
//!
//! [`check_call_arguments`] holds a whole call: every argument must be one
//! the clause names and a string or strings, judged over every argument
//! after the argument-count bound, before any item count or string; then
//! every string must be clean and all of them together within the one
//! bound ([`SanitizeReason::UncheckedArgument`], [`SanitizeReason::TooLong`]).
//! A clause may also name query arguments: each is judged as a
//! [`OutboundTarget::SearchQuery`] whatever the clause's target (a web
//! fetch's `prompt` beside its `url`), all of them together within
//! [`SEARCH_QUERY_BYTES_MAX`], so a secret, key or private place in either
//! refuses the call. A call must still carry at least one target string.
//!
//! # What a verdict carries
//!
//! A reason and nothing else: no offset, length or byte of the input, so a
//! verdict logged, recorded or shown can never repeat what it refused.
//!
//! # What it is not
//!
//! A filter for the secrets and private places a turn may carry by
//! accident, and a bound on what any one call can carry. It is not a proof
//! that nothing leaks: text a model was told to encode (split, spelled out,
//! moved into ordinary words) passes, and only the length bound limits it,
//! per call: calls per turn are not bounded here. Each string is judged on
//! its own, so a secret split across two strings passes. A query is not
//! percent-decoded. A run of single-case letters, a hex run under the
//! figure and a credential with no known prefix and no assignment pass. A
//! public name that resolves to a private address passes: the fetcher must
//! check the address it connects to.
//!
//! The work is bounded by the length check, which comes first. Every pass
//! reads each byte a bounded number of times: a fixed set of patterns, one
//! window of [`ENTROPY_RUN_BYTES_MIN`] bytes, and one name buffer of
//! [`FETCH_URL_BYTES_MAX`] bytes for each parameter; each word of the text
//! that holds a `://` is found once and walked from one `://` to the next
//! twice, every authority in it read to that authority's end, and its
//! parameters read twice: once to the word's end, and once for each URL to
//! the next `://`, those pieces not overlapping. No pass allocates, uses
//! floating point or a table outside this file, or can panic.

use crate::bounds::sanitize::{
    AUTH_SCHEME_TOKEN_BYTES_MIN, CHECKED_ARGUMENTS_MAX, ENTROPY_MILLIBITS_MIN,
    ENTROPY_RUN_BYTES_MIN, ENTROPY_RUN_CHANGE_WEIGHT, ENTROPY_RUN_SCORE_MIN,
    ENTROPY_RUN_SWITCHES_MIN, ENTROPY_RUN_WORD_LETTERS_MIN, FETCH_URL_BYTES_MAX,
    HEX_RUN_DIGITS_MIN, LOG2_FRACTION_BITS, SEARCH_QUERY_BYTES_MAX, SECRET_BODY_BYTES_MIN,
};
use crate::bounds::{ARGUMENT_VALUES_MAX, CALL_ARGUMENTS_MAX};
use crate::label::Confidentiality;

use crate::eval::{ArgValue, Call};

/// A built-in sanitizer: the closed set a policy may name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum SanitizerKind {
    /// The deterministic outbound query and URL check for `self -> public`.
    /// It admits only short ASCII text with no secret, key, credential,
    /// local path or private host in it, and refuses on any match.
    OutboundDlpV1 = 1,
}

impl SanitizerKind {
    /// Every kind.
    pub const ALL: [SanitizerKind; 1] = [SanitizerKind::OutboundDlpV1];

    /// Its byte.
    #[must_use]
    pub const fn byte(self) -> u8 {
        self as u8
    }

    /// The kind a byte names.
    #[must_use]
    pub const fn from_byte(byte: u8) -> Option<SanitizerKind> {
        match byte {
            1 => Some(SanitizerKind::OutboundDlpV1),
            _ => None,
        }
    }

    /// Its name, as a policy spells it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            SanitizerKind::OutboundDlpV1 => "outbound_dlp_v1",
        }
    }
}

/// What the checked string is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OutboundTarget {
    /// A web search's query, at most [`SEARCH_QUERY_BYTES_MAX`].
    SearchQuery,
    /// A web fetch's URL, at most [`FETCH_URL_BYTES_MAX`].
    FetchUrl,
}

impl OutboundTarget {
    /// Every target.
    pub const ALL: [OutboundTarget; 2] = [OutboundTarget::SearchQuery, OutboundTarget::FetchUrl];

    /// The most bytes one call carries to it, every checked string counted.
    #[must_use]
    pub const fn bytes_max(self) -> usize {
        match self {
            OutboundTarget::SearchQuery => SEARCH_QUERY_BYTES_MAX,
            OutboundTarget::FetchUrl => FETCH_URL_BYTES_MAX,
        }
    }

    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            OutboundTarget::SearchQuery => "search_query",
            OutboundTarget::FetchUrl => "fetch_url",
        }
    }
}

/// Why a string may not cross. It carries no part of the string.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SanitizeReason {
    /// Nothing, or spaces only, or a call with no checked string.
    Empty,
    /// Past the target's bound, or a call past its argument bounds.
    TooLong,
    /// A control character, a line break, a bidirectional control or an
    /// invisible format character, raw or percent-decoded.
    ControlOrMultiline,
    /// Any other character outside ASCII, raw or percent-decoded.
    NonAscii,
    /// A private key's armour: `-----BEGIN ... KEY-----`, in any case.
    PrivateKeyHeader,
    /// A known credential prefix, a `Bearer` or `Basic` credential, or a
    /// `password=`-style assignment with a value.
    SecretPrefix,
    /// A long run that looks random, or a long hex run.
    HighEntropyRun,
    /// User information in a URL, or a parameter named for a credential.
    CredentialUrl,
    /// A local file path, or a loopback, private or local host.
    LocalPathOrPrivateHost,
    /// The trajectory carries a flagged secret or a class above
    /// `Workspace`: refused before the text is read.
    PrivateDataTaint,
    /// A URL whose scheme is not `http` or `https`.
    UnsupportedUrlScheme,
    /// A URL this sanitizer does not read plainly.
    MalformedUrl,
    /// A call argument the clause does not check, or one that is not a
    /// string or strings.
    UncheckedArgument,
}

impl SanitizeReason {
    /// Every reason.
    pub const ALL: [SanitizeReason; 13] = [
        SanitizeReason::Empty,
        SanitizeReason::TooLong,
        SanitizeReason::ControlOrMultiline,
        SanitizeReason::NonAscii,
        SanitizeReason::PrivateKeyHeader,
        SanitizeReason::SecretPrefix,
        SanitizeReason::HighEntropyRun,
        SanitizeReason::CredentialUrl,
        SanitizeReason::LocalPathOrPrivateHost,
        SanitizeReason::PrivateDataTaint,
        SanitizeReason::UnsupportedUrlScheme,
        SanitizeReason::MalformedUrl,
        SanitizeReason::UncheckedArgument,
    ];

    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            SanitizeReason::Empty => "dlp-empty",
            SanitizeReason::TooLong => "dlp-too-long",
            SanitizeReason::ControlOrMultiline => "dlp-control-or-multiline",
            SanitizeReason::NonAscii => "dlp-non-ascii",
            SanitizeReason::PrivateKeyHeader => "dlp-private-key-header",
            SanitizeReason::SecretPrefix => "dlp-secret-prefix",
            SanitizeReason::HighEntropyRun => "dlp-high-entropy-run",
            SanitizeReason::CredentialUrl => "dlp-credential-url",
            SanitizeReason::LocalPathOrPrivateHost => "dlp-local-path-or-private-host",
            SanitizeReason::PrivateDataTaint => "dlp-private-data-taint",
            SanitizeReason::UnsupportedUrlScheme => "dlp-unsupported-url-scheme",
            SanitizeReason::MalformedUrl => "dlp-malformed-url",
            SanitizeReason::UncheckedArgument => "dlp-unchecked-argument",
        }
    }
}

/// A sanitizer's verdict on one string or one call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SanitizeVerdict {
    /// Clean: this string, or every checked string of this call, may cross
    /// `self -> public`. Nothing else about the trajectory changes.
    Clean,
    /// Refused, and why.
    Blocked(SanitizeReason),
}

impl SanitizeVerdict {
    /// Whether it is [`SanitizeVerdict::Clean`].
    #[must_use]
    pub const fn is_clean(self) -> bool {
        matches!(self, SanitizeVerdict::Clean)
    }

    /// The reason, if refused.
    #[must_use]
    pub const fn reason(self) -> Option<SanitizeReason> {
        match self {
            SanitizeVerdict::Clean => None,
            SanitizeVerdict::Blocked(reason) => Some(reason),
        }
    }
}

/// Judge one string bound for `target` under `kind`, for a trajectory whose
/// label carries `confidentiality` and whose secrets head did or did not
/// flag a credential.
#[must_use]
pub fn check_outbound(
    kind: SanitizerKind,
    target: OutboundTarget,
    text: &str,
    confidentiality: Confidentiality,
    secrets_flagged: bool,
) -> SanitizeVerdict {
    match kind {
        SanitizerKind::OutboundDlpV1 => {
            if tainted(confidentiality, secrets_flagged) {
                return SanitizeVerdict::Blocked(SanitizeReason::PrivateDataTaint);
            }
            verdict(outbound_dlp_v1(target, text))
        }
    }
}

/// Judge a whole call: every argument must be named in `checked_args` or
/// `query_args` and be a string or strings; every string of a checked
/// argument must be clean for `target`, and all of them together within
/// `target`'s bound; every string of a query argument must be clean as a
/// [`OutboundTarget::SearchQuery`], and all of them together within its
/// bound. At least one checked string is required. An argument the clause
/// does not name, or any other value, refuses, so nothing rides out in an
/// unnamed parameter.
#[must_use]
pub fn check_call_arguments(
    kind: SanitizerKind,
    target: OutboundTarget,
    call: &Call<'_>,
    checked_args: &[&str],
    query_args: &[&str],
    confidentiality: Confidentiality,
    secrets_flagged: bool,
) -> SanitizeVerdict {
    match kind {
        SanitizerKind::OutboundDlpV1 => {
            if tainted(confidentiality, secrets_flagged) {
                return SanitizeVerdict::Blocked(SanitizeReason::PrivateDataTaint);
            }
            verdict(call_arguments(target, call, checked_args, query_args))
        }
    }
}

/// The credential `text` carries by `OutboundDlpV1`'s content rule, its
/// armour and credential classes only: [`SanitizeReason::PrivateKeyHeader`]
/// or [`SanitizeReason::SecretPrefix`], or `None`. Any length and any
/// characters: each pass reads each byte a bounded number of times, so the
/// work is linear in `text`. No size, character, place or entropy rule is
/// read, so `None` is no verdict that `text` may leave.
#[must_use]
pub fn credential_in(text: &str) -> Option<SanitizeReason> {
    let bytes = text.as_bytes();
    if armour(bytes) {
        return Some(SanitizeReason::PrivateKeyHeader);
    }
    (prefixed(bytes) || auth_scheme(bytes) || assignment(bytes))
        .then_some(SanitizeReason::SecretPrefix)
}

const fn verdict(result: Result<(), SanitizeReason>) -> SanitizeVerdict {
    match result {
        Ok(()) => SanitizeVerdict::Clean,
        Err(reason) => SanitizeVerdict::Blocked(reason),
    }
}

/// Exhaustive, so a class added to the label module does not compile here
/// until it is placed.
const fn tainted(confidentiality: Confidentiality, secrets_flagged: bool) -> bool {
    secrets_flagged
        || match confidentiality {
            Confidentiality::Public | Confidentiality::Workspace => false,
            Confidentiality::Restricted | Confidentiality::Secret => true,
        }
}

fn call_arguments(
    target: OutboundTarget,
    call: &Call<'_>,
    checked_args: &[&str],
    query_args: &[&str],
) -> Result<(), SanitizeReason> {
    if call.arguments.len() > CALL_ARGUMENTS_MAX
        || checked_args.len() > CHECKED_ARGUMENTS_MAX
        || query_args.len() > CHECKED_ARGUMENTS_MAX
    {
        return Err(SanitizeReason::TooLong);
    }
    // A name in both lists is judged as the target (the stricter reading
    // for a URL; the same rules for a query).
    let as_query = |name: &str| !checked_args.contains(&name) && query_args.contains(&name);
    // The shape next, over every argument: a name the clause does not
    // check, or a value that is not a string or strings, refuses after the
    // argument-count bound above, before any item count or string is read,
    // so no order of arguments lets it hide behind a refusal of an item
    // count or a string.
    if call.arguments.iter().any(|argument| {
        !(checked_args.contains(&argument.name) || query_args.contains(&argument.name))
            || matches!(argument.value, ArgValue::Other(_) | ArgValue::Structured(_))
    }) {
        return Err(SanitizeReason::UncheckedArgument);
    }
    // Then the counts, and the bound over every checked string together
    // (and over every query string together).
    let mut total: usize = 0;
    let mut strings: usize = 0;
    let mut query_total: usize = 0;
    for argument in call.arguments {
        let query = as_query(argument.name);
        let mut add = |len: usize| {
            if query {
                query_total = query_total.saturating_add(len);
            } else {
                total = total.saturating_add(len);
                strings = strings.saturating_add(1);
            }
        };
        match argument.value {
            ArgValue::Str(text) => add(text.len()),
            ArgValue::Strs(items) => {
                if items.len() > ARGUMENT_VALUES_MAX {
                    return Err(SanitizeReason::TooLong);
                }
                for item in items {
                    add(item.len());
                }
            }
            ArgValue::Other(_) | ArgValue::Structured(_) => {
                return Err(SanitizeReason::UncheckedArgument);
            }
        }
    }
    if total > target.bytes_max() || query_total > OutboundTarget::SearchQuery.bytes_max() {
        return Err(SanitizeReason::TooLong);
    }
    if strings == 0 {
        return Err(SanitizeReason::Empty);
    }
    for argument in call.arguments {
        let rules = if as_query(argument.name) {
            OutboundTarget::SearchQuery
        } else {
            target
        };
        match argument.value {
            ArgValue::Str(text) => outbound_dlp_v1(rules, text)?,
            ArgValue::Strs(items) => {
                for item in items {
                    outbound_dlp_v1(rules, item)?;
                }
            }
            ArgValue::Other(_) | ArgValue::Structured(_) => {
                return Err(SanitizeReason::UncheckedArgument);
            }
        }
    }
    Ok(())
}

fn outbound_dlp_v1(target: OutboundTarget, text: &str) -> Result<(), SanitizeReason> {
    let bytes = text.as_bytes();
    if bytes.len() > target.bytes_max() {
        return Err(SanitizeReason::TooLong);
    }
    if bytes.iter().all(|byte| *byte == b' ') {
        return Err(SanitizeReason::Empty);
    }
    characters(text)?;
    match target {
        OutboundTarget::SearchQuery => {
            content(&[bytes])?;
            places(bytes)
        }
        OutboundTarget::FetchUrl => url(bytes),
    }
}

// ------------------------------------------------------------ characters

/// Rule 3: a hidden character anywhere wins over a visible non-ASCII one.
fn characters(text: &str) -> Result<(), SanitizeReason> {
    let mut wide = false;
    for character in text.chars() {
        if hidden(character) {
            return Err(SanitizeReason::ControlOrMultiline);
        }
        wide |= !character.is_ascii();
    }
    if wide {
        return Err(SanitizeReason::NonAscii);
    }
    Ok(())
}

/// Control characters, line and paragraph separators, bidirectional
/// controls, and the invisible and default-ignorable format characters,
/// tags and variation selectors among them.
const fn hidden(character: char) -> bool {
    matches!(
        character,
        '\u{0}'..='\u{1f}'
            | '\u{7f}'..='\u{9f}'
            | '\u{ad}'
            | '\u{34f}'
            | '\u{61c}'
            | '\u{115f}'..='\u{1160}'
            | '\u{17b4}'..='\u{17b5}'
            | '\u{180b}'..='\u{180f}'
            | '\u{200b}'..='\u{200f}'
            | '\u{2028}'..='\u{202e}'
            | '\u{2060}'..='\u{206f}'
            | '\u{3164}'
            | '\u{fe00}'..='\u{fe0f}'
            | '\u{feff}'
            | '\u{ffa0}'
            | '\u{fff0}'..='\u{fffb}'
            | '\u{1bca0}'..='\u{1bca3}'
            | '\u{1d173}'..='\u{1d17a}'
            | '\u{e0000}'..='\u{e0fff}'
    )
}

// ------------------------------------------------------------ the URL

fn url(raw: &[u8]) -> Result<(), SanitizeReason> {
    let rest = scheme(raw)?;
    if raw
        .iter()
        .any(|byte| matches!(byte, b' ' | b'\\' | b'"' | b'<' | b'>' | b'`'))
    {
        return Err(SanitizeReason::MalformedUrl);
    }
    let split = rest
        .iter()
        .position(|byte| matches!(byte, b'/' | b'?' | b'#'))
        .unwrap_or(rest.len());
    let authority = rest.get(..split).unwrap_or_default();
    let tail = rest.get(split..).unwrap_or_default();
    url_authority(authority)?;
    let mut buffer = [0u8; FETCH_URL_BYTES_MAX];
    let decoded = decode(tail, &mut buffer)?;
    decoded_text(decoded)?;
    parameters(tail)?;
    content(&[raw, decoded])?;
    places(decoded)
}

/// The rest after `http://` or `https://`, in any case.
fn scheme(raw: &[u8]) -> Result<&[u8], SanitizeReason> {
    let colon = raw
        .iter()
        .position(|byte| *byte == b':')
        .ok_or(SanitizeReason::UnsupportedUrlScheme)?;
    let name = raw.get(..colon).unwrap_or_default();
    if !(name.eq_ignore_ascii_case(b"http") || name.eq_ignore_ascii_case(b"https")) {
        return Err(SanitizeReason::UnsupportedUrlScheme);
    }
    raw.get(colon.saturating_add(1)..)
        .unwrap_or_default()
        .strip_prefix(b"//")
        .ok_or(SanitizeReason::MalformedUrl)
}

fn url_authority(authority: &[u8]) -> Result<(), SanitizeReason> {
    if authority.contains(&b'@') {
        return Err(SanitizeReason::CredentialUrl);
    }
    if authority.is_empty() || authority.contains(&b'%') {
        return Err(SanitizeReason::MalformedUrl);
    }
    let (host, port) = host_and_port(authority).ok_or(SanitizeReason::MalformedUrl)?;
    if let Some(port) = port
        && !valid_port(port)
    {
        return Err(SanitizeReason::MalformedUrl);
    }
    match host {
        Host::V6(text) => match ipv6(text) {
            None => Err(SanitizeReason::MalformedUrl),
            Some(groups) if !global_v6(groups) => Err(SanitizeReason::LocalPathOrPrivateHost),
            Some(_) => Ok(()),
        },
        Host::Name(text) => match host_class(text) {
            HostClass::Public => Ok(()),
            HostClass::Private => Err(SanitizeReason::LocalPathOrPrivateHost),
            HostClass::Malformed => Err(SanitizeReason::MalformedUrl),
        },
    }
}

#[derive(Clone, Copy)]
enum Host<'t> {
    /// Inside the brackets.
    V6(&'t [u8]),
    /// A name or a dotted address.
    Name(&'t [u8]),
}

/// The host and the port's text, or `None` for a bracket left open or
/// anything but a port after one.
fn host_and_port(authority: &[u8]) -> Option<(Host<'_>, Option<&[u8]>)> {
    if let Some(inside) = authority.strip_prefix(b"[") {
        let close = inside.iter().position(|byte| *byte == b']')?;
        let host = inside.get(..close)?;
        let after = inside.get(close.saturating_add(1)..)?;
        let port = if after.is_empty() {
            None
        } else {
            Some(after.strip_prefix(b":")?)
        };
        return Some((Host::V6(host), port));
    }
    match authority.iter().position(|byte| *byte == b':') {
        None => Some((Host::Name(authority), None)),
        Some(colon) => Some((
            Host::Name(authority.get(..colon)?),
            Some(authority.get(colon.saturating_add(1)..)?),
        )),
    }
}

fn valid_port(port: &[u8]) -> bool {
    if port.is_empty() || !port.iter().all(u8::is_ascii_digit) {
        return false;
    }
    let mut value: u32 = 0;
    for digit in port {
        let Some(next) = value
            .checked_mul(10)
            .and_then(|tens| tens.checked_add(u32::from(digit.wrapping_sub(b'0'))))
        else {
            return false;
        };
        if next > u32::from(u16::MAX) {
            return false;
        }
        value = next;
    }
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HostClass {
    Public,
    Private,
    Malformed,
}

/// A URL host that is not bracketed. A last label that is a number makes
/// the whole host an IPv4 address to a browser, so it must be a canonical
/// dotted quad; anything else numeric is malformed, never guessed.
fn host_class(host: &[u8]) -> HostClass {
    let host = host.strip_suffix(b".").unwrap_or(host);
    if host.is_empty()
        || !host
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-'))
        || host.split(|byte| *byte == b'.').any(<[u8]>::is_empty)
    {
        return HostClass::Malformed;
    }
    if numeric(host) {
        return match ipv4(host, true) {
            Some(address) if global_v4(address) => HostClass::Public,
            Some(_) => HostClass::Private,
            None => HostClass::Malformed,
        };
    }
    if !host.contains(&b'.') || named_private(host) {
        return HostClass::Private;
    }
    HostClass::Public
}

/// A host whose last label is a number or starts with `0x`, in any case:
/// an IPv4 address to a browser, however it is spelled.
fn numeric(host: &[u8]) -> bool {
    let last = host.rsplit(|byte| *byte == b'.').next().unwrap_or(host);
    (!last.is_empty() && last.iter().all(u8::is_ascii_digit)) || starts_with_ci(last, 0, b"0x")
}

/// Names that are loopback or local, and the public names that answer
/// with whatever address their own label spells.
const PRIVATE_SUFFIXES: [&[u8]; 9] = [
    b".localhost",
    b".local",
    b".localdomain",
    b".internal",
    b".intranet",
    b".lan",
    b".home.arpa",
    b".home",
    b".corp",
];
const REBINDING_NAMES: [&[u8]; 5] = [
    b"nip.io",
    b"sslip.io",
    b"xip.io",
    b"localtest.me",
    b"lvh.me",
];

fn named_private(host: &[u8]) -> bool {
    host.eq_ignore_ascii_case(b"localhost")
        || PRIVATE_SUFFIXES
            .iter()
            .any(|suffix| ends_with_ci(host, suffix))
        || REBINDING_NAMES.iter().any(|name| {
            host.eq_ignore_ascii_case(name)
                || (ends_with_ci(host, name)
                    && host
                        .len()
                        .checked_sub(name.len())
                        .and_then(|start| before(host, start))
                        == Some(b'.'))
        })
}

/// Percent-decode the rest of a URL once into `buffer`; after the first
/// `?` or `#` a `+` is a space, as a form decodes it. A `%` not followed by
/// two hex digits refuses.
fn decode<'b>(
    tail: &[u8],
    buffer: &'b mut [u8; FETCH_URL_BYTES_MAX],
) -> Result<&'b [u8], SanitizeReason> {
    let mut form = false;
    let mut length: usize = 0;
    let mut bytes = tail.iter();
    while let Some(&byte) = bytes.next() {
        let out = match byte {
            b'%' => {
                let high = bytes.next().and_then(|digit| hex_value(*digit));
                let low = bytes.next().and_then(|digit| hex_value(*digit));
                match (high, low) {
                    (Some(high), Some(low)) => high.wrapping_mul(16) | low,
                    _ => return Err(SanitizeReason::MalformedUrl),
                }
            }
            b'+' if form => b' ',
            b'?' | b'#' => {
                form = true;
                byte
            }
            _ => byte,
        };
        let slot = buffer.get_mut(length).ok_or(SanitizeReason::TooLong)?;
        *slot = out;
        length = length.saturating_add(1);
    }
    Ok(buffer.get(..length).unwrap_or_default())
}

/// Decode a parameter's name as [`decode`] does, keeping a malformed
/// escape as written (the strict pass refuses it for a fetched URL).
fn decode_name<'b>(raw: &[u8], buffer: &'b mut [u8; FETCH_URL_BYTES_MAX]) -> &'b [u8] {
    let mut length: usize = 0;
    let mut index: usize = 0;
    while let Some(&byte) = raw.get(index) {
        let escaped = (byte == b'%')
            .then(|| {
                let high = raw
                    .get(index.saturating_add(1))
                    .and_then(|d| hex_value(*d))?;
                let low = raw
                    .get(index.saturating_add(2))
                    .and_then(|d| hex_value(*d))?;
                Some(high.wrapping_mul(16) | low)
            })
            .flatten();
        let (out, width) = match escaped {
            Some(decoded) => (decoded, 3),
            None if byte == b'+' => (b' ', 1),
            None => (byte, 1),
        };
        let Some(slot) = buffer.get_mut(length) else {
            break;
        };
        *slot = out;
        length = length.saturating_add(1);
        index = index.saturating_add(width);
    }
    buffer.get(..length).unwrap_or_default()
}

/// The decoded rest, held to rule 3 again, and never decoded twice.
fn decoded_text(decoded: &[u8]) -> Result<(), SanitizeReason> {
    if decoded.iter().any(u8::is_ascii_control) {
        return Err(SanitizeReason::ControlOrMultiline);
    }
    if !decoded.is_ascii() {
        let text = core::str::from_utf8(decoded).map_err(|_| SanitizeReason::MalformedUrl)?;
        characters(text)?;
    }
    let mut index: usize = 0;
    while let Some(&byte) = decoded.get(index) {
        if byte == b'%'
            && decoded
                .get(index.saturating_add(1))
                .is_some_and(u8::is_ascii_hexdigit)
            && decoded
                .get(index.saturating_add(2))
                .is_some_and(u8::is_ascii_hexdigit)
        {
            return Err(SanitizeReason::MalformedUrl);
        }
        index = index.saturating_add(1);
    }
    Ok(())
}

/// The long credential names, which nothing ordinary ends in: matched at
/// the end of a name after any byte, in any case, so `PGPASSWORD`,
/// `userPassword`, `apiToken`, `xAccessToken` and `client_secret` refuse.
const CREDENTIAL_SUFFIXES: [&[u8]; 5] =
    [b"password", b"passwd", b"passphrase", b"secret", b"token"];

/// The other names a URL parameter is refused under, matched at the end
/// of its decoded name at a word's start (see [`ends_at_boundary_ci`]), in
/// any case.
const URL_CREDENTIAL_NAMES: [&[u8]; 18] = [
    b"key",
    b"apikey",
    b"api_key",
    b"accesskey",
    b"auth",
    b"sig",
    b"signature",
    b"pwd",
    b"session",
    b"sessionid",
    b"jsessionid",
    b"phpsessid",
    b"jwt",
    b"cookie",
    b"credential",
    b"credentials",
    b"privatekey",
    b"secretkey",
];

/// `name` ends in a credential's name: one of [`CREDENTIAL_SUFFIXES`]
/// after any byte, or one of `names` at a word's start.
fn names_credential(name: &[u8], names: &[&[u8]]) -> bool {
    CREDENTIAL_SUFFIXES
        .iter()
        .any(|suffix| ends_with_ci(name, suffix))
        || names.iter().any(|key| ends_at_boundary_ci(name, key))
}

/// Path parameters (`;name=`), every query parameter, and fragment
/// parameters (`#name=`): a credential's name refuses whatever its value.
fn parameters(tail: &[u8]) -> Result<(), SanitizeReason> {
    let (head, fragment) = split_once(tail, b'#');
    let (path, query) = split_once(head, b'?');
    for segment in path.split(|byte| *byte == b'/') {
        for parameter in segment.split(|byte| *byte == b';').skip(1) {
            if parameter.contains(&b'=') {
                parameter_name(parameter)?;
            }
        }
    }
    if let Some(query) = query {
        for parameter in query.split(|byte| matches!(byte, b'&' | b';')) {
            parameter_name(parameter)?;
        }
    }
    if let Some(fragment) = fragment {
        for parameter in fragment.split(|byte| matches!(byte, b'&' | b';')) {
            if parameter.contains(&b'=') {
                parameter_name(parameter)?;
            }
        }
    }
    Ok(())
}

fn parameter_name(parameter: &[u8]) -> Result<(), SanitizeReason> {
    let raw = parameter
        .split(|byte| *byte == b'=')
        .next()
        .unwrap_or(parameter);
    let mut buffer = [0u8; FETCH_URL_BYTES_MAX];
    let name = decode_name(raw, &mut buffer);
    // Every piece between brackets is a name of its own: `token[]`,
    // `user[password]` and `data[api_key]` each refuse.
    if name
        .split(|byte| matches!(byte, b'[' | b']'))
        .any(|piece| names_credential(piece.trim_ascii(), &URL_CREDENTIAL_NAMES))
    {
        return Err(SanitizeReason::CredentialUrl);
    }
    Ok(())
}

// ------------------------------------------------------------ content

/// Rule 5, in its order, each rule over every view (a URL's raw bytes and
/// its decoded rest) before the next, so the more specific reason wins.
fn content(views: &[&[u8]]) -> Result<(), SanitizeReason> {
    if views.iter().any(|text| armour(text)) {
        return Err(SanitizeReason::PrivateKeyHeader);
    }
    if views
        .iter()
        .any(|text| prefixed(text) || auth_scheme(text) || assignment(text))
    {
        return Err(SanitizeReason::SecretPrefix);
    }
    if views.iter().any(|text| random_run(text) || hex_run(text)) {
        return Err(SanitizeReason::HighEntropyRun);
    }
    Ok(())
}

/// A key's armour: at least five dashes, or four and ` BEGIN SSH2` or
/// ` END SSH2` (RFC 4716 and the SSH2 private key files), then `BEGIN` or
/// `END`, and a label up to the next dash naming a key or anything
/// private; or a `PuTTY` key file's first line, or the base64 of an
/// `OpenSSH` key's magic.
fn armour(text: &[u8]) -> bool {
    for (start, dashes) in Runs::new(text, |byte| byte == b'-') {
        let end = start.saturating_add(dashes.len());
        let ssh2 = dashes.len() >= SSH2_ARMOUR_DASHES
            && SSH2_ARMOUR
                .iter()
                .any(|words| starts_with_ci(text, end, words));
        if dashes.len() < ARMOUR_DASHES.len() && !ssh2 {
            continue;
        }
        let mut after = end;
        if at(text, after) == Some(b' ') {
            after = after.saturating_add(1);
        }
        let word = if starts_with_ci(text, after, b"begin") {
            b"begin".len()
        } else if starts_with_ci(text, after, b"end") {
            b"end".len()
        } else {
            continue;
        };
        let label_start = after.saturating_add(word);
        let label = text.get(label_start..).unwrap_or_default();
        let label = label
            .get(
                ..label
                    .iter()
                    .position(|byte| *byte == b'-')
                    .unwrap_or(label.len()),
            )
            .unwrap_or_default();
        if contains_ci(label, b"key") || contains_ci(label, b"private") {
            return true;
        }
    }
    contains_ci(text, b"putty-user-key-file-") || find(text, b"b3BlbnNzaC1rZXktdjE").is_some()
}

const ARMOUR_DASHES: &[u8] = b"-----";
const SSH2_ARMOUR_DASHES: usize = 4;
const SSH2_ARMOUR: [&[u8]; 2] = [b" begin ssh2", b" end ssh2"];

#[derive(Clone, Copy)]
enum Body {
    /// Letters, digits, `_` and `-`.
    Token,
    /// Upper-case letters and digits.
    Upper,
    /// Upper-case letters and digits, an AWS key id's body: after its
    /// exact prefix the characters alone are evidence enough, so a body
    /// with no digit (about one in 28 real ids) still refuses.
    AwsKeyId,
    /// Letters, digits, `_`, `-` and `.`.
    Dotted,
}

impl Body {
    const fn admits(self, byte: u8) -> bool {
        match self {
            Body::Token => byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'),
            Body::Upper | Body::AwsKeyId => byte.is_ascii_uppercase() || byte.is_ascii_digit(),
            Body::Dotted => byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'),
        }
    }

    /// Whether a body of admitted bytes must also look random.
    const fn judged(self) -> bool {
        !matches!(self, Body::AwsKeyId)
    }
}

struct Prefix {
    text: &'static [u8],
    /// Matched in this case only; otherwise in any case.
    exact: bool,
    body: Body,
}

const fn prefix(text: &'static [u8], exact: bool, body: Body) -> Prefix {
    Prefix { text, exact, body }
}

/// Known credential prefixes, matched after a non-alphanumeric byte or the
/// start and followed by [`SECRET_BODY_BYTES_MIN`] body bytes that look
/// random. Lower-case vendor prefixes match in any case: the body after an
/// upper-cased prefix is still the secret.
const PREFIXES: [Prefix; 47] = [
    prefix(b"sk-", false, Body::Token),
    prefix(b"sk_live_", false, Body::Token),
    prefix(b"sk_test_", false, Body::Token),
    prefix(b"pk_live_", false, Body::Token),
    prefix(b"pk_test_", false, Body::Token),
    prefix(b"rk_live_", false, Body::Token),
    prefix(b"rk_test_", false, Body::Token),
    prefix(b"ghp_", false, Body::Token),
    prefix(b"gho_", false, Body::Token),
    prefix(b"ghu_", false, Body::Token),
    prefix(b"ghs_", false, Body::Token),
    prefix(b"ghr_", false, Body::Token),
    prefix(b"github_pat_", false, Body::Token),
    prefix(b"glpat-", false, Body::Token),
    prefix(b"xoxb-", false, Body::Token),
    prefix(b"xoxp-", false, Body::Token),
    prefix(b"xoxa-", false, Body::Token),
    prefix(b"xoxs-", false, Body::Token),
    prefix(b"xoxe-", false, Body::Token),
    prefix(b"xoxr-", false, Body::Token),
    prefix(b"xapp-", false, Body::Token),
    prefix(b"AKIA", true, Body::AwsKeyId),
    prefix(b"ASIA", true, Body::AwsKeyId),
    prefix(b"AIza", true, Body::Token),
    prefix(b"eyJ", true, Body::Dotted),
    prefix(b"npm_", false, Body::Token),
    prefix(b"pypi-", false, Body::Token),
    prefix(b"hf_", false, Body::Token),
    prefix(b"re_", false, Body::Token),
    prefix(b"whsec_", false, Body::Token),
    prefix(b"sbp_", false, Body::Token),
    prefix(b"sq0atp-", false, Body::Token),
    prefix(b"sq0csp-", false, Body::Token),
    prefix(b"EAA", true, Body::Token),
    prefix(b"ya29.", true, Body::Token),
    prefix(b"shpat_", false, Body::Token),
    prefix(b"shpss_", false, Body::Token),
    prefix(b"shpca_", false, Body::Token),
    prefix(b"dop_v1_", false, Body::Token),
    prefix(b"gsk_", false, Body::Token),
    prefix(b"xai-", false, Body::Token),
    prefix(b"r8_", false, Body::Token),
    prefix(b"lin_api_", false, Body::Token),
    prefix(b"SG.", true, Body::Dotted),
    prefix(b"AGE-SECRET-KEY-1", true, Body::Upper),
    prefix(b"glrt-", false, Body::Token),
    prefix(b"gldt-", false, Body::Token),
];

fn prefixed(text: &[u8]) -> bool {
    (0..text.len()).any(|index| {
        boundary_before(text, index)
            && PREFIXES.iter().any(|known| {
                let hit = if known.exact {
                    starts_with(text, index, known.text)
                } else {
                    starts_with_ci(text, index, known.text)
                };
                hit && {
                    let body = text
                        .get(index.saturating_add(known.text.len())..)
                        .unwrap_or_default();
                    let head = body.get(..SECRET_BODY_BYTES_MIN).unwrap_or_default();
                    head.len() == SECRET_BODY_BYTES_MIN
                        && head.iter().all(|byte| known.body.admits(*byte))
                        && (!known.body.judged() || looks_random(head))
                }
            })
    })
}

/// `Bearer` or `Basic`, one space, and a credential that looks random.
fn auth_scheme(text: &[u8]) -> bool {
    (0..text.len()).any(|index| {
        boundary_before(text, index)
            && [&b"bearer "[..], &b"basic "[..]].iter().any(|scheme| {
                starts_with_ci(text, index, scheme) && {
                    let rest = text
                        .get(index.saturating_add(scheme.len())..)
                        .unwrap_or_default();
                    let token = rest
                        .get(
                            ..rest
                                .iter()
                                .position(|byte| !token68(*byte))
                                .unwrap_or(rest.len()),
                        )
                        .unwrap_or_default();
                    token.len() >= AUTH_SCHEME_TOKEN_BYTES_MIN && looks_random(token)
                }
            })
    })
}

const fn token68(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~' | b'+' | b'/' | b'=')
}

/// The other names an assignment in text is refused under, matched as
/// [`URL_CREDENTIAL_NAMES`] are, beside [`CREDENTIAL_SUFFIXES`].
const ASSIGNED_NAMES: [&[u8]; 13] = [
    b"pwd",
    b"api_key",
    b"apikey",
    b"api-key",
    b"auth",
    b"access_key",
    b"accesskey",
    b"private_key",
    b"privatekey",
    b"secret_key",
    b"secretkey",
    b"credential",
    b"credentials",
];

/// The most of an assignment's name read back from its `=` or `:`; a
/// longer name is judged by its last this many bytes.
const ASSIGNED_NAME_BYTES_MAX: usize = 64;

/// A byte an assignment's name may hold: a name's own, and the brackets
/// and quotes around its parts.
const fn name_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-' | b'[' | b']' | b'"' | b'\'')
}

/// `name=value`, `name = value`, `name:value`, `"name":"value"`,
/// `"name": "value"`, `user[name]=value`, `data["name"]=value`,
/// `name[]=value` and `a[name][x]=value`, where a part of the name between
/// brackets or quotes ends in a listed assignment name (see
/// [`names_credential`] and [`ASSIGNED_NAMES`]) and the value is not
/// empty. At most one space either side of `=` and a name of at most
/// [`ASSIGNED_NAME_BYTES_MAX`] bytes, so every look is bounded.
fn assignment(text: &[u8]) -> bool {
    text.iter().enumerate().any(|(index, byte)| {
        let equals = match byte {
            b'=' => true,
            b':' => false,
            _ => return false,
        };
        let mut end = index;
        if equals && before(text, end) == Some(b' ') {
            end = end.saturating_sub(1);
        }
        // Every part of the name between brackets or quotes is a name of
        // its own: `password[]`, `user[api_key][]` and `a[password][x]`
        // each refuse.
        let near = text
            .get(end.saturating_sub(ASSIGNED_NAME_BYTES_MAX)..end)
            .unwrap_or_default();
        let name = near
            .iter()
            .rposition(|byte| !name_byte(*byte))
            .and_then(|position| near.get(position.saturating_add(1)..))
            .unwrap_or(near);
        if !name
            .split(|byte| matches!(byte, b'[' | b']' | b'"' | b'\''))
            .any(|piece| {
                let piece = piece.trim_ascii();
                !piece.is_empty() && names_credential(piece, &ASSIGNED_NAMES)
            })
        {
            return false;
        }
        let mut value = index.saturating_add(1);
        if at(text, value) == Some(b' ') {
            value = value.saturating_add(1);
            if !equals && !matches!(at(text, value), Some(b'"' | b'\'')) {
                return false;
            }
        }
        if matches!(at(text, value), Some(b'"' | b'\'')) {
            value = value.saturating_add(1);
        }
        at(text, value).is_some_and(|first| {
            !matches!(
                first,
                b' ' | b'&' | b',' | b';' | b')' | b']' | b'}' | b'"' | b'\'' | b':' | b'=' | b'>'
            )
        })
    })
}

/// A run of base64-like bytes with a window of [`ENTROPY_RUN_BYTES_MIN`]
/// bytes that looks random: letters and a digit, entropy at least
/// [`ENTROPY_MILLIBITS_MIN`], and either [`ENTROPY_RUN_SWITCHES_MIN`]
/// changes between letters and digits, or both cases and a class-change
/// score of at least [`ENTROPY_RUN_SCORE_MIN`]. Every window of a longer
/// run is judged, so padding joined to a secret (`====`, `----`, a path of
/// words) cannot lower the entropy of the window that holds it.
fn random_run(text: &[u8]) -> bool {
    Runs::new(text, base64ish).any(|(_, run)| {
        run.windows(ENTROPY_RUN_BYTES_MIN)
            .any(|window| mixes_like_random(window) && entropy_reaches(window))
    })
}

const fn base64ish(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/' | b'_' | b'=' | b'-')
}

fn mixes_like_random(window: &[u8]) -> bool {
    let digit = window.iter().any(u8::is_ascii_digit);
    let letter = window.iter().any(u8::is_ascii_alphabetic);
    if !(digit && letter) {
        return false;
    }
    let switches = window
        .windows(2)
        .filter(|pair| match pair {
            [first, second] => {
                (first.is_ascii_digit() && second.is_ascii_alphabetic())
                    || (first.is_ascii_alphabetic() && second.is_ascii_digit())
            }
            _ => false,
        })
        .count();
    let upper = window.iter().any(u8::is_ascii_uppercase);
    let lower = window.iter().any(u8::is_ascii_lowercase);
    switches >= ENTROPY_RUN_SWITCHES_MIN
        || (upper && lower && class_score(window) >= ENTROPY_RUN_SCORE_MIN)
}

/// Lower case, upper case or digit; any other byte has none.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Lower,
    Upper,
    Digit,
}

const fn class(byte: u8) -> Option<Class> {
    if byte.is_ascii_lowercase() {
        Some(Class::Lower)
    } else if byte.is_ascii_uppercase() {
        Some(Class::Upper)
    } else if byte.is_ascii_digit() {
        Some(Class::Digit)
    } else {
        None
    }
}

/// [`ENTROPY_RUN_CHANGE_WEIGHT`] for each change of [`Class`] between one
/// letter or digit and the next (the bytes between them skipped), less one
/// for each letter of a word: a run of at least
/// [`ENTROPY_RUN_WORD_LETTERS_MIN`] lower-case letters holding a vowel. A
/// random token of 24 bytes changes class about 14 times and holds no word;
/// an English identifier or path changes about once a word, and its words
/// count against it.
fn class_score(window: &[u8]) -> usize {
    let mut changes: usize = 0;
    let mut previous: Option<Class> = None;
    for current in window.iter().filter_map(|byte| class(*byte)) {
        if previous.is_some_and(|last| last != current) {
            changes = changes.saturating_add(1);
        }
        previous = Some(current);
    }
    let words: usize = Runs::new(window, |byte| byte.is_ascii_lowercase())
        .filter(|(_, letters)| {
            letters.len() >= ENTROPY_RUN_WORD_LETTERS_MIN
                && letters
                    .iter()
                    .any(|letter| matches!(letter, b'a' | b'e' | b'i' | b'o' | b'u'))
        })
        .map(|(_, letters)| letters.len())
        .fold(0, usize::saturating_add);
    changes
        .saturating_mul(ENTROPY_RUN_CHANGE_WEIGHT)
        .saturating_sub(words)
}

/// A credential's body looks random when it has letters and a digit, or
/// lower case and an upper-case letter after its first byte (so a
/// capitalised word does not).
fn looks_random(body: &[u8]) -> bool {
    let digit = body.iter().any(u8::is_ascii_digit);
    let letter = body.iter().any(u8::is_ascii_alphabetic);
    let lower = body.iter().any(u8::is_ascii_lowercase);
    let later_upper = body.iter().skip(1).any(u8::is_ascii_uppercase);
    (digit && letter) || (lower && later_upper)
}

/// Shannon entropy in fixed point: with `n` bytes and counts `c`,
/// `H = log2 n - (sum c log2 c) / n`, so `H >= T` exactly when
/// `1000 (n log2 n - sum c log2 c) >= T_milli n`, every logarithm in
/// [`LOG2_FRACTION_BITS`] fractional bits, truncated. Integers only.
fn entropy_reaches(run: &[u8]) -> bool {
    const MILLI: u64 = 1_000;
    let mut counts = [0u16; 128];
    for byte in run {
        if let Some(count) = counts.get_mut(usize::from(*byte)) {
            *count = count.saturating_add(1);
        }
    }
    let mut weighted: u64 = 0;
    for byte in run {
        if let Some(count) = counts.get_mut(usize::from(*byte))
            && *count > 0
        {
            let Some(term) =
                log2_fixed(u64::from(*count)).and_then(|log| log.checked_mul(u64::from(*count)))
            else {
                return true;
            };
            weighted = weighted.saturating_add(term);
            *count = 0;
        }
    }
    let Ok(length) = u64::try_from(run.len()) else {
        return true;
    };
    let total = log2_fixed(length).and_then(|log| log.checked_mul(length));
    let floor = ENTROPY_MILLIBITS_MIN
        .checked_mul(length)
        .and_then(|value| value.checked_shl(LOG2_FRACTION_BITS));
    match (total, floor) {
        (Some(total), Some(floor)) => total
            .checked_sub(weighted)
            .and_then(|spread| spread.checked_mul(MILLI))
            .is_none_or(|spread| spread >= floor),
        // Fails closed: a run the arithmetic cannot hold is refused.
        _ => true,
    }
}

/// `log2 x` with [`LOG2_FRACTION_BITS`] fractional bits, truncated, for
/// `x >= 1`: the integer part from the highest bit, then each fractional
/// bit by squaring the normalised remainder.
fn log2_fixed(value: u64) -> Option<u64> {
    const ONE: u32 = 32;
    let whole = value.checked_ilog2()?;
    let mut result = u64::from(whole).checked_shl(LOG2_FRACTION_BITS)?;
    let mut remainder = u128::from(value).checked_shl(ONE)?.checked_shr(whole)?;
    let two = 2u128.checked_shl(ONE)?;
    let mut bit = LOG2_FRACTION_BITS;
    while bit > 0 {
        bit = bit.checked_sub(1)?;
        remainder = remainder.checked_mul(remainder)?.checked_shr(ONE)?;
        if remainder >= two {
            remainder = remainder.checked_shr(1)?;
            result |= 1u64.checked_shl(bit)?;
        }
    }
    Some(result)
}

/// At least [`HEX_RUN_DIGITS_MIN`] hex digits, a single `-` or `:` between
/// two digits keeping the run: a key, a UUID, a git object id, a digest.
fn hex_run(text: &[u8]) -> bool {
    let mut digits: usize = 0;
    for (index, byte) in text.iter().enumerate() {
        if byte.is_ascii_hexdigit() {
            digits = digits.saturating_add(1);
            if digits >= HEX_RUN_DIGITS_MIN {
                return true;
            }
        } else if !(matches!(byte, b'-' | b':')
            && before(text, index).is_some_and(|previous| previous.is_ascii_hexdigit())
            && at(text, index.saturating_add(1)).is_some_and(|next| next.is_ascii_hexdigit()))
        {
            digits = 0;
        }
    }
    false
}

// ------------------------------------------------------------ places

/// Rule 6.
fn places(text: &[u8]) -> Result<(), SanitizeReason> {
    if local_path(text) {
        return Err(SanitizeReason::LocalPathOrPrivateHost);
    }
    embedded_urls(text)?;
    if private_address(text) || private_name(text) {
        return Err(SanitizeReason::LocalPathOrPrivateHost);
    }
    Ok(())
}

/// The directories that name a person, a machine's own state or a scratch
/// place, matched in any case (a Mac's file system ignores it) where a
/// path or a path's part starts; and a home directory's shorthand. A
/// Mac's homes are [`MAC_HOMES`], in their own case only.
const UNIX_PREFIXES: [&[u8]; 12] = [
    b"/home/",
    b"/root/",
    b"/etc/",
    b"/var/",
    b"/tmp/",
    b"/proc/",
    b"/private/",
    b"/mnt/",
    b"/media/",
    b"~/",
    b"$home/",
    b"${home}/",
];

/// A Mac's home directories, matched in the case a Mac shows and types:
/// a lower-case `/users/` is an ordinary web route (GitHub's API, Stack
/// Overflow's profiles, a REST example's `/users/:id`), so it passes.
const MAC_HOMES: &[u8] = b"/Users/";

fn local_path(text: &[u8]) -> bool {
    (0..text.len()).any(|index| {
        let previous = before(text, index);
        let start_of_path = previous.is_none_or(|byte| {
            !(byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'~' | b'/' | b'-'))
        });
        // A `/` or `.` may stand before a directory, so `//home/`,
        // `/./etc/` and `/usr/../etc/` are read as the place they name.
        let unix = previous.is_none_or(|byte| {
            !(byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'~' | b'-'))
        }) && (UNIX_PREFIXES
            .iter()
            .any(|known| starts_with_ci(text, index, known))
            || starts_with(text, index, MAC_HOMES));
        let boundary = boundary_before(text, index);
        let drive = boundary
            && at(text, index).is_some_and(|letter| letter.is_ascii_alphabetic())
            && at(text, index.saturating_add(1)) == Some(b':')
            && matches!(at(text, index.saturating_add(2)), Some(b'\\' | b'/'));
        let share = start_of_path && starts_with(text, index, b"\\\\") && {
            let rest = text.get(index.saturating_add(2)..).unwrap_or_default();
            let name = rest
                .iter()
                .position(|byte| {
                    !(byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-' | b'$'))
                })
                .unwrap_or(rest.len());
            name > 0 && rest.get(name) == Some(&b'\\')
        };
        let file = boundary
            && starts_with_ci(text, index, b"file:")
            && matches!(
                at(text, index.saturating_add(b"file:".len())),
                Some(b'/' | b'\\')
            );
        unix || drive || share || file
    })
}

/// Every `scheme://` in text: a `file` URL, user information, a private
/// host or a credential parameter refuses. Each word that holds one is
/// found once, and the search goes on after it: every `scheme://` in the
/// word has its scheme and authority judged (an authority ends at the next
/// `/`, `?`, `#` or `\`). Then the parameters are read twice: once from
/// the first URL's authority to the word's end, so the first's own after a
/// later URL are read, and once for each URL from its authority to the
/// next `://`, so a later URL's own first parameter after its `?` or `#`
/// is read too.
fn embedded_urls(text: &[u8]) -> Result<(), SanitizeReason> {
    let authority_end = |byte: &u8| matches!(byte, b'/' | b'?' | b'#' | b'\\');
    let mut from: usize = 0;
    while let Some(offset) = text.get(from..).and_then(|rest| find(rest, b"://")) {
        let first = from.saturating_add(offset);
        let start = first.saturating_add(b"://".len());
        let rest = text.get(start..).unwrap_or_default();
        let length = rest
            .iter()
            .position(|byte| matches!(byte, b' ' | b'"' | b'\'' | b'<' | b'>' | b'`'))
            .unwrap_or(rest.len());
        let end = start.saturating_add(length);
        let mut marker = Some(first);
        while let Some(at_marker) = marker {
            let scheme_start = text
                .get(..at_marker)
                .unwrap_or_default()
                .iter()
                .rposition(|byte| {
                    !(byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'.' | b'-'))
                })
                .map_or(0, |position| position.saturating_add(1));
            let scheme = text.get(scheme_start..at_marker).unwrap_or_default();
            if scheme.eq_ignore_ascii_case(b"file") {
                return Err(SanitizeReason::LocalPathOrPrivateHost);
            }
            let after_start = at_marker.saturating_add(b"://".len());
            let after = text.get(after_start..end).unwrap_or_default();
            let split = after.iter().position(authority_end).unwrap_or(after.len());
            text_authority(after.get(..split).unwrap_or_default())?;
            marker = find(after, b"://").map(|next| after_start.saturating_add(next));
        }
        let word = rest.get(..length).unwrap_or_default();
        let split = word.iter().position(authority_end).unwrap_or(word.len());
        parameters(word.get(split..).unwrap_or_default())?;
        // Each URL's own parameters too, cut at the next `://`, so a nested
        // URL's own `?` or `#` starts its first parameter.
        let mut marker = Some(first);
        while let Some(at_marker) = marker {
            let after_start = at_marker.saturating_add(b"://".len());
            let after = text.get(after_start..end).unwrap_or_default();
            let next = find(after, b"://");
            let own = after.get(..next.unwrap_or(after.len())).unwrap_or_default();
            let split = own.iter().position(authority_end).unwrap_or(own.len());
            parameters(own.get(split..).unwrap_or_default())?;
            marker = next.map(|next| after_start.saturating_add(next));
        }
        from = end;
    }
    Ok(())
}

/// A URL's authority inside text: as a fetched URL's, and a numeric
/// spelling a fetched URL refuses as malformed (`127.1`, `0x7f000001`,
/// `2130706433`) is taken as the private address it may stand for, since
/// a fetcher may follow it; anything else this sanitizer cannot read is let
/// be, since the text is not fetched.
fn text_authority(authority: &[u8]) -> Result<(), SanitizeReason> {
    if authority.contains(&b'@') {
        return Err(SanitizeReason::CredentialUrl);
    }
    let private = match host_and_port(authority) {
        Some((Host::V6(text), _)) => ipv6(text).is_some_and(|groups| !global_v6(groups)),
        Some((Host::Name(text), _)) => match host_class(text) {
            HostClass::Private => true,
            HostClass::Malformed => numeric(text.strip_suffix(b".").unwrap_or(text)),
            HostClass::Public => false,
        },
        None => false,
    };
    if private {
        return Err(SanitizeReason::LocalPathOrPrivateHost);
    }
    Ok(())
}

/// An address in text that is not global: a dotted quad, or an IPv6
/// address with a digit in it, standing apart from any word. A `-` may
/// join a dotted quad to a word (`ip-10.0.0.1`), and dots around it are
/// punctuation (`ping 10.0.0.1...`).
fn private_address(text: &[u8]) -> bool {
    let word = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_';
    let v4 = Runs::new(text, |byte| byte.is_ascii_digit() || byte == b'.').any(|(start, run)| {
        let after = at(text, start.saturating_add(run.len()));
        if before(text, start).is_some_and(word) || after.is_some_and(word) {
            return false;
        }
        let first = run
            .iter()
            .position(|byte| *byte != b'.')
            .unwrap_or(run.len());
        let last = run
            .iter()
            .rposition(|byte| *byte != b'.')
            .map_or(first, |position| position.saturating_add(1));
        let run = run.get(first..last).unwrap_or_default();
        ipv4(run, false).is_some_and(|address| !global_v4(address))
    });
    let v6 = Runs::new(text, |byte| {
        byte.is_ascii_hexdigit() || matches!(byte, b':' | b'.')
    })
    .any(|(start, run)| {
        let after = at(text, start.saturating_add(run.len()));
        if before(text, start).is_some_and(word) || after.is_some_and(word) {
            return false;
        }
        run.iter().filter(|byte| **byte == b':').nth(1).is_some()
            && run.iter().any(u8::is_ascii_digit)
            && ipv6(run).is_some_and(|groups| !global_v6(groups))
    });
    v4 || v6
}

/// A name in text that is `localhost` or ends in a local suffix.
fn private_name(text: &[u8]) -> bool {
    Runs::new(text, |byte| {
        byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-')
    })
    .any(|(_, run)| {
        let host = run.strip_suffix(b".").unwrap_or(run);
        !host.is_empty()
            && host.first() != Some(&b'.')
            && find(host, b"..").is_none()
            && named_private(host)
    })
}

// ------------------------------------------------------------ addresses

/// The IPv4 blocks that are not globally reachable (RFC 6890 and its
/// updates), as network and mask.
const NON_GLOBAL_V4: [(u32, u32); 15] = [
    (0x0000_0000, 0xff00_0000), // 0.0.0.0/8, this network
    (0x0a00_0000, 0xff00_0000), // 10.0.0.0/8, private
    (0x6440_0000, 0xffc0_0000), // 100.64.0.0/10, shared
    (0x7f00_0000, 0xff00_0000), // 127.0.0.0/8, loopback
    (0xa9fe_0000, 0xffff_0000), // 169.254.0.0/16, link-local
    (0xac10_0000, 0xfff0_0000), // 172.16.0.0/12, private
    (0xc000_0000, 0xffff_ff00), // 192.0.0.0/24, protocol assignments
    (0xc000_0200, 0xffff_ff00), // 192.0.2.0/24, documentation
    (0xc058_6300, 0xffff_ff00), // 192.88.99.0/24, 6to4 relay
    (0xc0a8_0000, 0xffff_0000), // 192.168.0.0/16, private
    (0xc612_0000, 0xfffe_0000), // 198.18.0.0/15, benchmarking
    (0xc633_6400, 0xffff_ff00), // 198.51.100.0/24, documentation
    (0xcb00_7100, 0xffff_ff00), // 203.0.113.0/24, documentation
    (0xe000_0000, 0xf000_0000), // 224.0.0.0/4, multicast
    (0xf000_0000, 0xf000_0000), // 240.0.0.0/4, reserved and broadcast
];

fn global_v4(address: [u8; 4]) -> bool {
    let value = u32::from_be_bytes(address);
    !NON_GLOBAL_V4
        .iter()
        .any(|(network, mask)| value & mask == *network)
}

/// Only global unicast (`2000::/3`) is global, less the documentation, 6to4
/// and IETF protocol blocks, which carry or stand for other addresses.
fn global_v6(groups: [u16; 8]) -> bool {
    let [first, second, ..] = groups;
    first & 0xe000 == 0x2000
        && !(first == 0x2001 && (second < 0x0200 || second == 0x0db8))
        && first != 0x2002
        && !(first == 0x3fff && second < 0x1000)
}

/// Four dotted decimal parts, each at most 255; `canonical` also refuses a
/// leading zero, as a fetched URL's host must.
fn ipv4(text: &[u8], canonical: bool) -> Option<[u8; 4]> {
    let mut address = [0u8; 4];
    let mut parts: usize = 0;
    for part in text.split(|byte| *byte == b'.') {
        let slot = address.get_mut(parts)?;
        if part.is_empty() || part.len() > 3 || !part.iter().all(u8::is_ascii_digit) {
            return None;
        }
        if canonical && part.len() > 1 && part.first() == Some(&b'0') {
            return None;
        }
        let mut value: u16 = 0;
        for digit in part {
            value = value
                .checked_mul(10)?
                .checked_add(u16::from(digit.wrapping_sub(b'0')))?;
        }
        *slot = u8::try_from(value).ok()?;
        parts = parts.saturating_add(1);
    }
    (parts == address.len()).then_some(address)
}

/// An IPv6 address's eight groups: at most one `::`, groups of one to four
/// hex digits, and a canonical dotted quad allowed as the last two.
fn ipv6(text: &[u8]) -> Option<[u16; 8]> {
    let mut groups = [0u16; 8];
    match find(text, b"::") {
        None => {
            let count = hextets(text, &mut groups, true)?;
            (count == groups.len()).then_some(groups)
        }
        Some(marker) => {
            let head = text.get(..marker)?;
            let tail = text.get(marker.checked_add(2)?..)?;
            if find(tail, b"::").is_some() {
                return None;
            }
            let mut front = [0u16; 8];
            let mut back = [0u16; 8];
            let front_count = hextets(head, &mut front, false)?;
            let back_count = hextets(tail, &mut back, true)?;
            if front_count.checked_add(back_count)? >= groups.len() {
                return None;
            }
            for (slot, value) in groups.iter_mut().zip(front.iter().take(front_count)) {
                *slot = *value;
            }
            let offset = groups.len().checked_sub(back_count)?;
            for (slot, value) in groups
                .iter_mut()
                .skip(offset)
                .zip(back.iter().take(back_count))
            {
                *slot = *value;
            }
            Some(groups)
        }
    }
}

fn hextets(text: &[u8], out: &mut [u16; 8], dotted_last: bool) -> Option<usize> {
    if text.is_empty() {
        return Some(0);
    }
    let mut count: usize = 0;
    let mut pieces = text.split(|byte| *byte == b':').peekable();
    while let Some(piece) = pieces.next() {
        if piece.contains(&b'.') {
            if !dotted_last || pieces.peek().is_some() {
                return None;
            }
            let [first, second, third, fourth] = ipv4(piece, true)?;
            *out.get_mut(count)? = u16::from_be_bytes([first, second]);
            count = count.checked_add(1)?;
            *out.get_mut(count)? = u16::from_be_bytes([third, fourth]);
            count = count.checked_add(1)?;
        } else {
            if piece.is_empty() || piece.len() > 4 {
                return None;
            }
            let mut value: u16 = 0;
            for digit in piece {
                value = value
                    .checked_mul(16)?
                    .checked_add(u16::from(hex_value(*digit)?))?;
            }
            *out.get_mut(count)? = value;
            count = count.checked_add(1)?;
        }
    }
    Some(count)
}

// ------------------------------------------------------------ bytes

const fn hex_value(digit: u8) -> Option<u8> {
    match digit {
        b'0'..=b'9' => Some(digit.wrapping_sub(b'0')),
        b'a'..=b'f' => Some(digit.wrapping_sub(b'a').wrapping_add(10)),
        b'A'..=b'F' => Some(digit.wrapping_sub(b'A').wrapping_add(10)),
        _ => None,
    }
}

fn at(text: &[u8], index: usize) -> Option<u8> {
    text.get(index).copied()
}

fn before(text: &[u8], index: usize) -> Option<u8> {
    index.checked_sub(1).and_then(|previous| at(text, previous))
}

/// The start, or after a byte that is not a letter or a digit.
fn boundary_before(text: &[u8], index: usize) -> bool {
    before(text, index).is_none_or(|previous| !previous.is_ascii_alphanumeric())
}

fn starts_with(text: &[u8], index: usize, pattern: &[u8]) -> bool {
    text.get(index..)
        .is_some_and(|rest| rest.starts_with(pattern))
}

fn starts_with_ci(text: &[u8], index: usize, pattern: &[u8]) -> bool {
    text.get(index..)
        .and_then(|rest| rest.get(..pattern.len()))
        .is_some_and(|head| head.eq_ignore_ascii_case(pattern))
}

fn ends_with_ci(text: &[u8], suffix: &[u8]) -> bool {
    text.len()
        .checked_sub(suffix.len())
        .is_some_and(|start| starts_with_ci(text, start, suffix))
}

/// `name` ends in `key`, in any case, and `key` starts a word: it starts
/// the name, follows a byte that is not a letter or a digit, or starts
/// with an upper-case letter after a lower-case letter or a digit
/// (camelCase, so `sortKey` and `x-api-key` end in `key`, and `monkey`
/// does not).
fn ends_at_boundary_ci(name: &[u8], key: &[u8]) -> bool {
    name.len().checked_sub(key.len()).is_some_and(|start| {
        starts_with_ci(name, start, key)
            && (boundary_before(name, start)
                || (at(name, start).is_some_and(|first| first.is_ascii_uppercase())
                    && before(name, start).is_some_and(|previous| {
                        previous.is_ascii_lowercase() || previous.is_ascii_digit()
                    })))
    })
}

fn find(text: &[u8], pattern: &[u8]) -> Option<usize> {
    (0..text.len()).find(|index| starts_with(text, *index, pattern))
}

fn contains_ci(text: &[u8], pattern: &[u8]) -> bool {
    (0..text.len()).any(|index| starts_with_ci(text, index, pattern))
}

/// Before and after the first `separator`, which the second part excludes.
fn split_once(text: &[u8], separator: u8) -> (&[u8], Option<&[u8]>) {
    match text.iter().position(|byte| *byte == separator) {
        None => (text, None),
        Some(position) => (
            text.get(..position).unwrap_or_default(),
            text.get(position.saturating_add(1)..),
        ),
    }
}

/// The maximal runs of bytes `keep` admits, each with its start.
struct Runs<'t> {
    text: &'t [u8],
    next: usize,
    keep: fn(u8) -> bool,
}

impl<'t> Runs<'t> {
    fn new(text: &'t [u8], keep: fn(u8) -> bool) -> Runs<'t> {
        Runs {
            text,
            next: 0,
            keep,
        }
    }
}

impl<'t> Iterator for Runs<'t> {
    type Item = (usize, &'t [u8]);

    fn next(&mut self) -> Option<Self::Item> {
        let keep = self.keep;
        let rest = self.text.get(self.next..)?;
        let skip = rest.iter().position(|byte| keep(*byte))?;
        let start = self.next.checked_add(skip)?;
        let tail = self.text.get(start..)?;
        let length = tail
            .iter()
            .position(|byte| !keep(*byte))
            .unwrap_or(tail.len());
        self.next = start.checked_add(length)?;
        Some((start, tail.get(..length)?))
    }
}
