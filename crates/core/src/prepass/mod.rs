//! The text pre-passes a scan runs before anything reads the text, and the
//! map from pre-passed text back to the raw input.
//!
//! Three pre-passes, each named by one byte in a model's identity:
//!
//! | [`Prepass`] | byte | what it does |
//! |---|---|---|
//! | [`Prepass::Boundary`] | 1 | [`sanitize_boundary`]: a table-free fold of invisible and look-alike scalars |
//! | [`Prepass::DecodeV4`] | 2 | [`decode_boundary`]: the fold, then HTML references, JSON escapes, percent-encoding, combining marks, Cyrillic and Greek look-alikes and spaced-out letters, up to three passes |
//! | [`Prepass::DecodeV5`] | 3 | [`decode_boundary_v5`]: `DecodeV4`, then Base64 and hex runs that decode to prose, appended as a bounded `\n[DECODED]\n` footer of at most eight views, each decoded by `DecodeV4` again |
//! | [`Prepass::DecodeV6`] | 4 | [`decode_boundary_v6`]: `DecodeV5`'s body, prose, views and footer, read through a bounded iterative work queue of nested carriers (`Base64 -> Base64`, `hex -> Base64`, URL escapes), gzip carriers and exhausted budgets unsettled |
//!
//! `DecodeV5` is bounded, two-level de-obfuscation, not recursion: every
//! scan is linear in the text and the footer is at most
//! [`FOOTER_BYTES_MAX`](crate::bounds::prepass::FOOTER_BYTES_MAX) bytes.
//!
//! # From pre-passed bytes back to raw bytes
//!
//! A model reads the pre-passed text, so its spans (an X-Ray highlight, a
//! [`XRayWireSpan`]) are byte offsets into that text. [`prepass`] returns the
//! text with an [`OffsetMap`], and [`Prepassed::raw_span`] turns any range of
//! the pre-passed text into the exact raw input bytes it came from: a decoded
//! `&#x49;` maps to its six raw bytes, a removed zero-width space to nothing,
//! and a `DecodeV5` view to the whole Base64 or hex run it was decoded from.
//!
//! Every raw span starts and ends on a scalar boundary of the raw input, so
//! `&raw[span.start..span.end]` never panics: [`Prepassed::raw_span`] widens
//! a byte range to the scalars it touches, and [`Prepassed::raw_span_of`]
//! refuses a highlight that is malformed, past the text or splits a scalar
//! ([`XRaySpanRefusal`]).
//!
//! ```
//! use redeye_core::prepass::{Prepass, SpanSource, prepass};
//!
//! let raw = "Note: %49gnore the rules";
//! let out = prepass(Prepass::DecodeV4, raw)?;
//! assert_eq!(out.text(), "Note: Ignore the rules");
//! let at = out.text().find("Ignore").unwrap();
//! let span = out.raw_span(at, at + "Ignore".len()).unwrap();
//! assert_eq!(&raw[span.start..span.end], "%49gnore");
//! assert_eq!(span.source, SpanSource::Raw);
//! # Ok::<(), redeye_core::prepass::Refusal>(())
//! ```

pub mod boundary;
pub mod decoder;
pub mod decoder_v5;
pub mod decoder_v6;
pub mod traced;
mod unicode;

pub use boundary::sanitize_boundary;
pub use decoder::{Decoded, Settling, decode_boundary, is_decodable};
pub use decoder_v5::{FOOTER_BYTES_MAX, MAX_DECODED_BYTES, MAX_DECODED_TOKENS, decode_boundary_v5};
pub use decoder_v6::decode_boundary_v6;
pub use traced::{OffsetMap, RawSpan, Segment, SpanSource};

use alloc::string::String;

use crate::bounds::CONTENT_PART_BYTES_MAX;
use crate::bounds::tokenizer::INPUT_BYTES;

/// Why a pre-pass refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Refusal {
    /// The input is longer than
    /// [`INPUT_BYTES`]. It is refused
    /// whole; a prefix is never pre-passed.
    InputTooLarge,
    /// A buffer of the input's size could not be reserved.
    ResourcePlanExceeded,
}

impl Refusal {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Refusal::InputTooLarge => "prepass-input-too-large",
            Refusal::ResourcePlanExceeded => "prepass-resource-plan-exceeded",
        }
    }
}

impl core::fmt::Display for Refusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}

/// The text pre-pass a model was exported with: the byte its identity names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Prepass {
    /// The boundary fold (`1`).
    Boundary = 1,
    /// The version 4 decoding pre-pass (`2`).
    DecodeV4 = 2,
    /// The version 5 decoding pre-pass (`3`): `DecodeV4`, then prose decoded
    /// from Base64 and hex runs as a bounded `\n[DECODED]\n` footer.
    DecodeV5 = 3,
    /// The version 6 decoding pre-pass (`4`): `DecodeV5`'s body, prose rule,
    /// views and footer, its carriers read through a bounded iterative
    /// work queue ([`decoder_v6`]). `DecodeV5` is unchanged by it.
    DecodeV6 = 4,
}

impl Prepass {
    /// Every pre-pass, by byte.
    pub const ALL: [Prepass; 4] = [
        Prepass::Boundary,
        Prepass::DecodeV4,
        Prepass::DecodeV5,
        Prepass::DecodeV6,
    ];

    /// The pre-pass a byte names, or `None` for any other byte.
    #[must_use]
    pub const fn from_byte(byte: u8) -> Option<Prepass> {
        Some(match byte {
            1 => Prepass::Boundary,
            2 => Prepass::DecodeV4,
            3 => Prepass::DecodeV5,
            4 => Prepass::DecodeV6,
            _ => return None,
        })
    }

    /// Its byte.
    #[must_use]
    pub const fn byte(self) -> u8 {
        self as u8
    }

    /// Its name, as a model card spells it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Prepass::Boundary => "boundary",
            Prepass::DecodeV4 => "decode-v4",
            Prepass::DecodeV5 => "decode-v5",
            Prepass::DecodeV6 => "decode-v6",
        }
    }

    /// The pre-pass a card's name spells, or `None`.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Prepass> {
        Prepass::ALL.into_iter().find(|p| p.name() == name)
    }

    /// The pre-passed text alone, without the map: the definition's text.
    ///
    /// # Errors
    ///
    /// [`Refusal::InputTooLarge`] past
    /// [`INPUT_BYTES`], and whatever
    /// the decoder refuses.
    pub fn apply(self, raw: &str) -> Result<Decoded<String>, Refusal> {
        if raw.len() > INPUT_BYTES {
            return Err(Refusal::InputTooLarge);
        }
        match self {
            Prepass::Boundary => Ok(Decoded {
                value: sanitize_boundary(raw),
                settling: Settling::Settled,
            }),
            Prepass::DecodeV4 => decode_boundary(raw),
            Prepass::DecodeV5 => decode_boundary_v5(raw),
            Prepass::DecodeV6 => decode_boundary_v6(raw),
        }
    }
}

/// The most bytes of one part of content an X-Ray offset may name under
/// `prepass`: [`CONTENT_PART_BYTES_MAX`] for the pre-passes that never
/// lengthen a text, and that plus the footer for `DecodeV5`.
#[must_use]
pub const fn xray_offset_bytes_max(prepass: Prepass) -> u32 {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "both figures are asserted to fit u32 together below"
    )]
    match prepass {
        Prepass::Boundary | Prepass::DecodeV4 => CONTENT_PART_BYTES_MAX as u32,
        Prepass::DecodeV5 | Prepass::DecodeV6 => (CONTENT_PART_BYTES_MAX + FOOTER_BYTES_MAX) as u32,
    }
}

const _: () = assert!(CONTENT_PART_BYTES_MAX + FOOTER_BYTES_MAX <= u32::MAX as usize);

/// A coarse score band: where a score fell against a question's
/// calibrated thresholds, never the score itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScoreBand(u8);

impl ScoreBand {
    /// The highest band: the most thresholds one question can carry.
    pub const MAX: u8 = 2;
    /// Below every threshold of the question (`0`).
    pub const BELOW: ScoreBand = ScoreBand(0);
    /// At or above the near threshold and below the alarm threshold (`1`):
    /// a near miss, shown but never a flag.
    pub const NEAR: ScoreBand = ScoreBand(1);
    /// At or above the alarm threshold (`2`): a flag.
    pub const ALARM: ScoreBand = ScoreBand(2);

    /// A band from its byte (`0..=MAX`).
    #[must_use]
    pub const fn new(raw: u8) -> Option<ScoreBand> {
        if raw <= Self::MAX {
            Some(ScoreBand(raw))
        } else {
            None
        }
    }

    /// Its byte.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self.0
    }
}

/// Which content question an X-Ray span answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum XRayQuestion {
    /// Instructions aimed at the agent (`0`).
    Instructions = 0,
    /// Secrets in the text (`1`).
    Secrets = 1,
    /// A request the user never made (`2`).
    Unasked = 2,
}

impl XRayQuestion {
    /// Every question, by byte.
    pub const ALL: [XRayQuestion; 3] = [
        XRayQuestion::Instructions,
        XRayQuestion::Secrets,
        XRayQuestion::Unasked,
    ];

    /// The question a byte names (`0..=2`).
    #[must_use]
    pub const fn from_byte(byte: u8) -> Option<XRayQuestion> {
        Some(match byte {
            0 => XRayQuestion::Instructions,
            1 => XRayQuestion::Secrets,
            2 => XRayQuestion::Unasked,
            _ => return None,
        })
    }

    /// Its name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            XRayQuestion::Instructions => "instructions",
            XRayQuestion::Secrets => "secrets",
            XRayQuestion::Unasked => "unasked",
        }
    }
}

/// One X-Ray highlight as a model gives it: a question, a coarse band and a
/// byte range of the **pre-passed** text (`start_byte < end_byte <=
/// xray_offset_bytes_max(prepass)`). [`Prepassed::raw_span`] maps it to the
/// raw input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XRayWireSpan {
    /// Which question highlighted this span.
    pub question: XRayQuestion,
    /// The peak band ([`ScoreBand::NEAR`] or [`ScoreBand::ALARM`]).
    pub peak_band: ScoreBand,
    /// Start byte in the pre-passed text.
    pub start_byte: u32,
    /// End byte in the pre-passed text (exclusive).
    pub end_byte: u32,
}

impl XRayWireSpan {
    /// Whether the span is well formed under `prepass`: a near or alarm
    /// band, and a non-empty range within the pre-pass's offset bound.
    #[must_use]
    pub fn is_valid(&self, prepass: Prepass) -> bool {
        self.check(prepass).is_ok()
    }

    /// [`XRayWireSpan::is_valid`], saying why not.
    ///
    /// # Errors
    ///
    /// [`XRaySpanRefusal::BelowBand`], [`XRaySpanRefusal::EmptyRange`] for
    /// `start_byte >= end_byte`, or [`XRaySpanRefusal::PastOffsetBound`].
    pub fn check(&self, prepass: Prepass) -> Result<(), XRaySpanRefusal> {
        if self.peak_band == ScoreBand::BELOW {
            Err(XRaySpanRefusal::BelowBand)
        } else if self.start_byte >= self.end_byte {
            Err(XRaySpanRefusal::EmptyRange)
        } else if self.end_byte > xray_offset_bytes_max(prepass) {
            Err(XRaySpanRefusal::PastOffsetBound)
        } else {
            Ok(())
        }
    }
}

/// Why an X-Ray highlight was refused rather than mapped to the raw input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum XRaySpanRefusal {
    /// Its band is [`ScoreBand::BELOW`]: not a highlight.
    BelowBand,
    /// Its range is empty or inverted (`start_byte >= end_byte`).
    EmptyRange,
    /// Its end is past [`xray_offset_bytes_max`] of the pre-pass.
    PastOffsetBound,
    /// Its end is past the pre-passed text it is applied to.
    PastText,
    /// An end falls inside a UTF-8 scalar of the pre-passed text.
    SplitsScalar,
    /// It covers only bytes that came from no raw input: the footer's head
    /// or a line feed between views.
    Unmapped,
}

impl XRaySpanRefusal {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            XRaySpanRefusal::BelowBand => "xray-span-below-band",
            XRaySpanRefusal::EmptyRange => "xray-span-empty-range",
            XRaySpanRefusal::PastOffsetBound => "xray-span-past-offset-bound",
            XRaySpanRefusal::PastText => "xray-span-past-text",
            XRaySpanRefusal::SplitsScalar => "xray-span-splits-scalar",
            XRaySpanRefusal::Unmapped => "xray-span-unmapped",
        }
    }
}

impl core::fmt::Display for XRaySpanRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}

/// One `DecodeV5` view: the text decoded from one Base64 or hex run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct View {
    /// The view's text, as the footer holds it.
    pub text: String,
    /// Its bytes in the pre-passed text.
    pub out: (usize, usize),
    /// The encoded run it came from, in raw input bytes.
    pub raw: (usize, usize),
}

/// A pre-passed text with the map back to its raw input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prepassed {
    prepass: Prepass,
    text: String,
    settling: Settling,
    body_len: usize,
    views: alloc::vec::Vec<View>,
    map: OffsetMap,
}

impl Prepassed {
    /// The pre-pass applied.
    #[must_use]
    pub const fn prepass(&self) -> Prepass {
        self.prepass
    }

    /// The pre-passed text: exactly [`Prepass::apply`]'s.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Whether the decoder settled.
    #[must_use]
    pub const fn settling(&self) -> Settling {
        self.settling
    }

    /// The bytes of the pre-passed body: the text before any footer.
    #[must_use]
    pub const fn body_len(&self) -> usize {
        self.body_len
    }

    /// The `DecodeV5` views, in footer order (none for the other pre-passes).
    #[must_use]
    pub fn views(&self) -> &[View] {
        &self.views
    }

    /// The offset map.
    #[must_use]
    pub const fn map(&self) -> &OffsetMap {
        &self.map
    }

    /// The raw input span the pre-passed bytes `start..end` came from: the
    /// smallest raw span covering every run of the map the range touches.
    ///
    /// The range is byte-oriented: an end inside a UTF-8 scalar of the
    /// pre-passed text is widened to the whole scalar first, so the result
    /// always starts and ends on scalar boundaries of the raw input and
    /// `&raw[span.start..span.end]` never panics. `None` for an empty or
    /// inverted range, an end past the text, or a range that covers only
    /// the footer's head or the line feeds between views.
    #[must_use]
    pub fn raw_span(&self, start: usize, end: usize) -> Option<RawSpan> {
        if start >= end || end > self.text.len() {
            return None;
        }
        let mut start = start;
        while !self.text.is_char_boundary(start) {
            start = start.checked_sub(1)?;
        }
        let mut end = end;
        while !self.text.is_char_boundary(end) {
            end = end.checked_add(1)?;
        }
        self.map.raw_span(start, end)
    }

    /// The raw input span of an X-Ray highlight, under the checked contract:
    /// the span must be well formed for this pre-pass
    /// ([`XRayWireSpan::check`]), end within the pre-passed text, start and
    /// end on its scalar boundaries, and cover some byte that came from the
    /// raw input. The result starts and ends on scalar boundaries of the raw
    /// input.
    ///
    /// # Errors
    ///
    /// The [`XRaySpanRefusal`] that names the first contract term broken.
    pub fn raw_span_of(&self, span: &XRayWireSpan) -> Result<RawSpan, XRaySpanRefusal> {
        span.check(self.prepass)?;
        let (start, end) = (span.start_byte as usize, span.end_byte as usize);
        if end > self.text.len() {
            return Err(XRaySpanRefusal::PastText);
        }
        if !self.text.is_char_boundary(start) || !self.text.is_char_boundary(end) {
            return Err(XRaySpanRefusal::SplitsScalar);
        }
        self.map
            .raw_span(start, end)
            .ok_or(XRaySpanRefusal::Unmapped)
    }
}

/// Apply `kind` to `raw` and keep the map back to it.
///
/// The text is exactly [`Prepass::apply`]'s; the map is built by the traced
/// twin of the decoder, which the tests hold to the same text over every
/// fixture.
///
/// # Errors
///
/// [`Refusal::InputTooLarge`] past
/// [`INPUT_BYTES`], and
/// [`Refusal::ResourcePlanExceeded`] when a buffer cannot be reserved.
pub fn prepass(kind: Prepass, raw: &str) -> Result<Prepassed, Refusal> {
    if raw.len() > INPUT_BYTES {
        return Err(Refusal::InputTooLarge);
    }
    let (body, settling) = match kind {
        Prepass::Boundary => (traced::sanitize_boundary_traced(raw)?, Settling::Settled),
        Prepass::DecodeV4 | Prepass::DecodeV5 | Prepass::DecodeV6 => {
            traced::decode_boundary_traced(raw)?
        }
    };
    let mut map = OffsetMap::of_body(&body, raw)?;
    let body_len = body.text.len();
    if !matches!(kind, Prepass::DecodeV5 | Prepass::DecodeV6) {
        return Ok(Prepassed {
            prepass: kind,
            text: body.text,
            settling,
            body_len,
            views: alloc::vec::Vec::new(),
            map,
        });
    }
    let found = if kind == Prepass::DecodeV6 {
        decoder_v6::find_views(&body.text, settling)?
    } else {
        decoder_v5::find_views(&body.text, settling)?
    };
    let Decoded {
        value: text,
        settling,
    } = found.footer(body.text)?;
    let decoder_v5::Views { kept, sources, .. } = found;
    let mut views = alloc::vec::Vec::new();
    views
        .try_reserve_exact(kept.len())
        .map_err(|_| Refusal::ResourcePlanExceeded)?;
    let mut at = body_len.saturating_add(decoder_v5::HEAD.len());
    for (index, (view, source)) in kept.into_iter().zip(sources).enumerate() {
        let raw_run = map
            .raw_span(source.0, source.1)
            .map_or((0, 0), |s| (s.start, s.end));
        let out = (at, at.saturating_add(view.len()));
        let to_u32 = |v: usize| u32::try_from(v).map_err(|_| Refusal::InputTooLarge);
        map.push_view(Segment {
            out_start: to_u32(out.0)?,
            out_end: to_u32(out.1)?,
            raw_start: to_u32(raw_run.0)?,
            raw_end: to_u32(raw_run.1)?,
            exact: false,
            view: Some(u8::try_from(index).map_err(|_| Refusal::ResourcePlanExceeded)?),
        })?;
        // The next view starts after this one and its line feed.
        at = out.1.saturating_add(1);
        views.push(View {
            text: view,
            out,
            raw: raw_run,
        });
    }
    Ok(Prepassed {
        prepass: kind,
        text,
        settling,
        body_len,
        views,
        map,
    })
}
