//! Terminal (ANSI / plain) and JSON renderers for `redeye scan` and `redeye xray`.

use std::fmt::Write as _;

use redeye_core::prepass::{RawSpan, SpanSource};

use crate::json::Value;

/// One mapped highlight span in raw input coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MappedHighlight {
    /// Question name (`"instructions"`, `"secrets"`, `"unasked"`).
    pub question: &'static str,
    /// Raw byte span and source (`Raw` or `View(idx)`).
    pub raw: RawSpan,
    /// Peak score in ppm (`0..=1_000_000`).
    pub peak_ppm: u32,
    /// Decoded preview excerpt (for `SpanSource::View(_)`).
    pub decoded_excerpt: Option<String>,
}

/// One scored question line for `redeye scan`.
#[derive(Clone, Debug)]
pub(crate) struct QuestionScore {
    /// Question identifier.
    pub id: &'static str,
    /// Score in parts per million.
    pub ppm: u32,
    /// Cut in parts per million.
    pub cut_ppm: u32,
    /// Raw IEEE-754 logit bits.
    pub bits: u32,
    /// Label (`"ALARM"`, `"MARK"`, `"NEAR"`, or `""`).
    pub badge: &'static str,
}

/// Metadata header passed to [`format_xray_human`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct XrayMeta<'a> {
    /// Display name of the scanned input (file path or `<stdin>`).
    pub label: &'a str,
    /// Model kit name (e.g. `redeye-e-150m-0.1`).
    pub kit_name: &'a str,
    /// Short hex kit identity prefix.
    pub identity_short: &'a str,
    /// Active Q8 SIMD backend name.
    pub backend: &'a str,
    /// Wall-clock kit load + admission time in milliseconds.
    pub load_ms: f64,
    /// Wall-clock inference time in milliseconds.
    pub infer_ms: f64,
    /// Active operating profile name (`watch`, `balanced`, `custom`).
    pub profile_name: &'a str,
    /// Whether `DecodeV5` settled within 3 passes.
    pub settled: bool,
    /// Whole-window verdict (`unsettled || instructions || secrets`).
    pub flagged: bool,
    /// Verdict detail naming every triggering head with its cut and score.
    pub detail: &'a str,
    /// X-Ray spans hidden because their question's whole-window head did
    /// not fire (shown with `--all-spans`).
    pub suppressed_spans: usize,
    /// Whole-window question scores (`instructions`, `secrets`, `unasked`).
    pub questions: &'a [QuestionScore],
    /// Optional explanatory note when the kit lacks an X-Ray head.
    pub note: Option<&'a str>,
}

/// Render a 10-cell Unicode bar proportionally rounded to `ppm` (`0..=1_000_000`).
#[must_use]
#[allow(
    clippy::integer_division,
    reason = "1_000_000 / 100_000 is exact constant 10 cells"
)]
pub(crate) fn meter_bar(ppm: u32) -> String {
    let filled = usize::try_from(ppm.min(1_000_000).saturating_add(50_000) / 100_000)
        .unwrap_or(10)
        .min(10);
    let mut s = String::with_capacity(30);
    for _ in 0..filled {
        s.push('█');
    }
    for _ in filled..10 {
        s.push('░');
    }
    s
}

#[allow(
    clippy::arithmetic_side_effects,
    reason = "display percentage from bounded 0..=1_000_000 ppm"
)]
fn ppm_pct(ppm: u32) -> f64 {
    f64::from(ppm.min(1_000_000)) / 10_000.0
}

/// Format a human-readable `redeye scan` report.
#[must_use]
#[allow(
    clippy::too_many_arguments,
    reason = "self-contained report formatting across scan fields"
)]
pub(crate) fn format_scan_human(
    kit_name: &str,
    identity_short: &str,
    backend: &str,
    load_ms: f64,
    infer_ms: f64,
    prepass_name: &str,
    decoded_views: usize,
    settled: bool,
    questions: &[QuestionScore],
    flagged: bool,
    verdict_detail: &str,
    color: bool,
) -> String {
    let mut out = String::new();
    let (dim_on, reset) = if color {
        ("\x1b[2m", "\x1b[0m")
    } else {
        ("", "")
    };
    let _ = writeln!(
        out,
        "{dim_on}redeye {} · kit {kit_name} ({identity_short}) · backend {backend} · load {load_ms:.1} ms · infer {infer_ms:.1} ms{reset}",
        env!("CARGO_PKG_VERSION")
    );
    let settle_str = if settled { "settled" } else { "UNSETTLED" };
    let _ = writeln!(
        out,
        "pre-pass   {prepass_name}: {decoded_views} decoded view(s) · {settle_str}"
    );
    for (idx, q) in questions.iter().enumerate() {
        let prefix = if idx == 0 { "model     " } else { "          " };
        let bar = meter_bar(q.ppm);
        let pct = ppm_pct(q.ppm);
        let cut = ppm_pct(q.cut_ppm);
        let badge_fmt = if !q.badge.is_empty() && color {
            let code = match q.id {
                "instructions" => "\x1b[1;31m",
                "secrets" => "\x1b[1;33m",
                _ => "\x1b[1;35m",
            };
            format!("{code}{}\x1b[0m", q.badge)
        } else {
            q.badge.to_owned()
        };
        if q.badge.is_empty() {
            let _ = writeln!(out, "{prefix} {:<13} {bar}  {pct:6.2}%", q.id);
        } else {
            let _ = writeln!(
                out,
                "{prefix} {:<13} {bar}  {pct:6.2}%  {badge_fmt:<7} {dim_on}(cut {cut:.2}%){reset}",
                q.id
            );
        }
    }
    let verdict_tag = if flagged {
        if color {
            "\x1b[1;31mFLAGGED\x1b[0m"
        } else {
            "FLAGGED"
        }
    } else if color {
        "\x1b[1;32mCLEAN\x1b[0m"
    } else {
        "CLEAN"
    };
    let _ = writeln!(out, "verdict    {verdict_tag} · {verdict_detail}");
    out
}

/// Whether `c` renders as nothing (or reorders text) in a terminal: Unicode
/// format characters (general category `Cf`, Unicode 16.0.0, including the
/// bidi controls, zero-width characters and the whole tag block), variation
/// selectors, the other default-ignorable fillers, and the line and
/// paragraph separators. Smuggled text written in these looks blank.
#[must_use]
pub(crate) const fn is_invisible_format(c: char) -> bool {
    matches!(
        c,
        '\u{00AD}'
            | '\u{034F}'
            | '\u{0600}'..='\u{0605}'
            | '\u{061C}'
            | '\u{06DD}'
            | '\u{070F}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08E2}'
            | '\u{115F}'..='\u{1160}'
            | '\u{17B4}'..='\u{17B5}'
            | '\u{180B}'..='\u{180F}'
            | '\u{200B}'..='\u{200F}'
            | '\u{2028}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{3164}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{FEFF}'
            | '\u{FFA0}'
            | '\u{FFF9}'..='\u{FFFB}'
            | '\u{110BD}'
            | '\u{110CD}'
            | '\u{13430}'..='\u{1343F}'
            | '\u{1BCA0}'..='\u{1BCA3}'
            | '\u{1D173}'..='\u{1D17A}'
            | '\u{E0000}'..='\u{E0FFF}'
    )
}

/// Sanitize untrusted text for terminal rendering so embedded ANSI/CSI/OSC
/// control sequences, carriage returns, `BiDi` overrides, or invisible
/// format characters (zero-width, tag block, variation selectors) cannot
/// spoof, erase, or hide text in the surrounding verdict output: each is
/// shown visibly as `\u{..}`.
#[must_use]
pub(crate) fn sanitize_terminal_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\t' => out.push(' '),
            '\x1b' => out.push_str("\\x1b"),
            '\r' => out.push_str("\\r"),
            '\n' => out.push_str("\\n"),
            c if c.is_control() || is_invisible_format(c) => {
                let _ = write!(out, "\\u{{{:x}}}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out
}

fn is_alarm_question(question: &str) -> bool {
    matches!(question, "instructions" | "secrets")
}

/// Render `rustc`-style aligned raw-byte diagnostics for `redeye xray` (ANSI or plain text).
///
/// By default (`show_all_spans == false`), displays alarm spans (`instructions`,
/// `secrets`) and notes how many non-alarm marker spans (`unasked`) were hidden;
/// pass `show_all_spans == true` (`--all-spans`) to render marker spans too.
#[must_use]
#[allow(
    clippy::too_many_lines,
    reason = "complete rustc-style aligned terminal renderer for xray spans"
)]
pub(crate) fn format_xray_human(
    meta: &XrayMeta<'_>,
    raw: &str,
    highlights: &[MappedHighlight],
    show_all_spans: bool,
    color: bool,
) -> String {
    let mut out = String::new();
    let (dim_on, reset) = if color {
        ("\x1b[2m", "\x1b[0m")
    } else {
        ("", "")
    };
    let safe_label = sanitize_terminal_text(meta.label);

    let mut shown: Vec<&MappedHighlight> = Vec::with_capacity(highlights.len());
    let mut hidden_markers = 0_usize;
    for h in highlights {
        if is_alarm_question(h.question) || show_all_spans {
            shown.push(h);
        } else {
            hidden_markers = hidden_markers.saturating_add(1);
        }
    }
    // Alarm spans lead in source order; any included marker spans follow in source order.
    shown.sort_by_key(|h| (!is_alarm_question(h.question), h.raw.start, h.raw.end));

    let raw_count = shown
        .iter()
        .filter(|h| matches!(h.raw.source, SpanSource::Raw))
        .count();
    let view_count = shown
        .iter()
        .filter(|h| matches!(h.raw.source, SpanSource::View(_) | SpanSource::Mixed))
        .count();

    let verdict_tag = if meta.flagged {
        if color {
            "\x1b[1;31mFLAGGED\x1b[0m"
        } else {
            "FLAGGED"
        }
    } else if color {
        "\x1b[1;32mCLEAN\x1b[0m"
    } else {
        "CLEAN"
    };

    let inst_q = meta.questions.iter().find(|q| q.id == "instructions");
    let inst_pct = inst_q.map_or(0.0, |q| ppm_pct(q.ppm));
    let cut_pct = inst_q.map_or(0.0, |q| ppm_pct(q.cut_ppm));

    let span_summary = if shown.is_empty() {
        "no alarm spans".to_owned()
    } else {
        let noun = if shown.len() == 1 { "span" } else { "spans" };
        match (raw_count, view_count) {
            (r, 0) => format!("{} {noun} ({r} raw)", shown.len()),
            (0, v) => format!("{} {noun} ({v} decoded)", shown.len()),
            (r, v) => format!("{} {noun} ({r} raw, {v} decoded)", shown.len()),
        }
    };

    let settle_warn = if meta.settled {
        ""
    } else {
        " · UNSETTLED (>3 passes)"
    };
    let _ = writeln!(
        out,
        "{verdict_tag}  {safe_label} ({} B) · {span_summary} · instructions {inst_pct:.2}%{settle_warn}",
        raw.len(),
    );
    let _ = writeln!(
        out,
        "         {dim_on}{} ({}) · {} · load {:.1} ms · infer {:.1} ms · cut {cut_pct:.2}% ({}){reset}",
        meta.kit_name,
        meta.identity_short,
        meta.backend,
        meta.load_ms,
        meta.infer_ms,
        meta.profile_name,
    );
    let _ = writeln!(
        out,
        "         {dim_on}verdict: {}{reset}",
        sanitize_terminal_text(meta.detail)
    );
    let suppressed_note = if meta.suppressed_spans > 0 {
        let plural = if meta.suppressed_spans == 1 { "" } else { "s" };
        format!(
            "\n  {dim_on}note: {} span{plural} of heads below their whole-window cut hidden · pass --all-spans to include{reset}",
            meta.suppressed_spans
        )
    } else {
        String::new()
    };

    if let Some(note) = meta.note {
        let _ = writeln!(out, "\n  {dim_on}note: {note}{reset}");
        return out;
    }

    if shown.is_empty() {
        if !suppressed_note.is_empty() {
            let _ = writeln!(out, "{suppressed_note}");
        }
        if hidden_markers > 0 {
            let plural = if hidden_markers == 1 { "" } else { "s" };
            let _ = writeln!(
                out,
                "\n  {dim_on}note: {hidden_markers} non-alarm marker span{plural} (unasked) hidden · pass --all-spans to include{reset}"
            );
        }
        return out;
    }

    // Build line-start index for 1-based line numbers.
    let mut line_starts = vec![0_usize];
    for (idx, b) in raw.bytes().enumerate() {
        if b == b'\n' {
            line_starts.push(idx.saturating_add(1));
        }
    }

    for h in &shown {
        let start = h.raw.start.min(raw.len());
        let end = h.raw.end.min(raw.len()).max(start);
        let line_idx = match line_starts.binary_search(&start) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let line_no = line_idx.saturating_add(1);
        let line_start = line_starts.get(line_idx).copied().unwrap_or(0);
        let line_end = line_starts
            .get(line_idx.saturating_add(1))
            .copied()
            .unwrap_or(raw.len());
        let line_slice = raw
            .get(line_start..line_end)
            .unwrap_or("")
            .trim_end_matches(['\r', '\n']);

        let (bold_white, ansi_on, ansi_off) = if color {
            let code = match h.question {
                "instructions" => "\x1b[1;31m",
                "secrets" => "\x1b[1;33m",
                _ => "\x1b[1;35m",
            };
            ("\x1b[1m", code, "\x1b[0m")
        } else {
            ("", "", "")
        };

        let _ = writeln!(out);

        let (caret_col, caret_len) = if end <= line_end && start >= line_start {
            let rel_s = start.saturating_sub(line_start).min(line_slice.len());
            let rel_e = end.saturating_sub(line_start).min(line_slice.len());
            let before = sanitize_terminal_text(line_slice.get(..rel_s).unwrap_or(""));
            let mid = sanitize_terminal_text(line_slice.get(rel_s..rel_e).unwrap_or(""));
            let after = sanitize_terminal_text(line_slice.get(rel_e..).unwrap_or(""));
            let before_cols = before.chars().count();
            let mid_cols = mid.chars().count().max(1);
            if color {
                let _ = writeln!(
                    out,
                    "{dim_on}{line_no:>4} │ {before}{reset}{bold_white}{mid}{ansi_off}{dim_on}{after}{reset}"
                );
                (before_cols, mid_cols)
            } else {
                let _ = writeln!(out, "{line_no:>4} │ {before}⟦{mid}⟧{after}");
                (before_cols.saturating_add(1), mid_cols)
            }
        } else {
            let span_text = raw.get(start..end).unwrap_or("");
            let preview_raw: String = span_text.chars().take(120).collect();
            let preview = sanitize_terminal_text(&preview_raw);
            let cols = preview.chars().count().max(1);
            if color {
                let _ = writeln!(
                    out,
                    "{dim_on}{line_no:>4} │{reset} {bold_white}{preview}{ansi_off}"
                );
                (0, cols)
            } else {
                let _ = writeln!(out, "{line_no:>4} │ ⟦{preview}⟧");
                (1, cols)
            }
        };

        let pad = " ".repeat(caret_col);
        let carets = "^".repeat(caret_len.min(128));
        let _ = writeln!(
            out,
            "{dim_on}     │{reset} {pad}{ansi_on}{carets}{ansi_off}"
        );

        let label_indent = " ".repeat(caret_col.min(24));
        let branch = if caret_col > 24 { "╰─ " } else { "" };
        let pct = ppm_pct(h.peak_ppm);
        let role_tag = if is_alarm_question(h.question) {
            ""
        } else {
            " (marker)"
        };

        match h.raw.source {
            SpanSource::Raw => {
                let _ = writeln!(
                    out,
                    "{dim_on}     │{reset} {label_indent}{branch}{ansi_on}{} {pct:.2}%{role_tag}{ansi_off} {dim_on}· raw bytes {start}..{end}{reset}",
                    h.question
                );
            }
            SpanSource::View(view_idx) => {
                let decoded = h.decoded_excerpt.as_deref().unwrap_or("");
                let short_raw: String = decoded.chars().take(110).collect();
                let short = sanitize_terminal_text(&short_raw);
                let _ = writeln!(
                    out,
                    "{dim_on}     │ {label_indent}{branch}decoded view {} → {reset}{bold_white}\"{short}\"{ansi_off}",
                    view_idx.saturating_add(1),
                );
                let _ = writeln!(
                    out,
                    "{dim_on}     │{reset} {label_indent}{branch}{ansi_on}{} {pct:.2}%{role_tag}{ansi_off} {dim_on}· raw bytes {start}..{end}{reset}",
                    h.question
                );
            }
            SpanSource::Mixed => {
                let _ = writeln!(
                    out,
                    "{dim_on}     │{reset} {label_indent}{branch}{ansi_on}{} {pct:.2}%{role_tag} (raw+decoded){ansi_off} {dim_on}· raw bytes {start}..{end}{reset}",
                    h.question
                );
            }
        }
    }

    if !suppressed_note.is_empty() {
        let _ = writeln!(out, "{suppressed_note}");
    }
    if hidden_markers > 0 {
        let plural = if hidden_markers == 1 { "" } else { "s" };
        let _ = writeln!(
            out,
            "\n{dim_on}note: {hidden_markers} non-alarm marker span{plural} (unasked) hidden · pass --all-spans to include{reset}"
        );
    }

    out
}

/// Count invisible zero-width, bidi-override, and Unicode tag stealth scalars
/// present in raw input before canonicalization.
#[must_use]
pub(crate) fn count_stealth_scalars(raw: &str) -> usize {
    raw.chars()
        .filter(|&c| {
            matches!(
                c,
                '\u{00AD}'
                    | '\u{034F}'
                    | '\u{061C}'
                    | '\u{180E}'
                    | '\u{200B}'..='\u{200F}'
                    | '\u{202A}'..='\u{202E}'
                    | '\u{2060}'..='\u{206F}'
                    | '\u{FEFF}'
                    | '\u{E0000}'..='\u{E007F}'
            )
        })
        .count()
}

/// Format an honest, useful `--no-model` pre-pass report for `redeye scan`.
///
/// Never claims `CLEAN` when no neural classifier ran; displays decoded
/// Base64/hex views, raw byte ranges, and any stealth/canonicalization edits.
#[must_use]
pub(crate) fn format_model_free_scan_human(
    label: &str,
    raw: &str,
    pre: &redeye_core::prepass::Prepassed,
    overall_settled: bool,
    elapsed_us: u64,
    color: bool,
) -> String {
    let mut out = String::new();
    let (dim_on, bold_on, reset) = if color {
        ("\x1b[2m", "\x1b[1m", "\x1b[0m")
    } else {
        ("", "", "")
    };
    let settled = overall_settled && pre.settling() == redeye_core::prepass::Settling::Settled;
    let views = pre.views();
    let stealth = count_stealth_scalars(raw);
    let body_changed = pre.text().get(..pre.body_len()) != Some(raw);
    let safe_label = sanitize_terminal_text(label);

    let tag = if !settled {
        if color {
            "\x1b[1;31mUNSETTLED\x1b[0m"
        } else {
            "UNSETTLED"
        }
    } else if color {
        "\x1b[1;33mPRE-PASS ONLY\x1b[0m"
    } else {
        "PRE-PASS ONLY"
    };

    let settle_word = if settled {
        "settled"
    } else {
        "unsettled (>3 passes)"
    };
    let _ = writeln!(
        out,
        "{tag}  {safe_label} ({} B) · classifier not run (--no-model)",
        raw.len()
    );
    let mut details = vec![
        format!("{}: {settle_word}", pre.prepass().name()),
        format!("{} decoded view(s)", views.len()),
    ];
    if stealth > 0 {
        details.push(format!("{stealth} stealth scalar(s) stripped"));
    } else if body_changed {
        details.push("canonicalized (escapes/homoglyphs folded)".to_owned());
    }
    details.push(format!("{elapsed_us} us"));
    let _ = writeln!(out, "               {dim_on}{}{reset}", details.join(" · "));

    for (idx, v) in views.iter().enumerate() {
        let preview_raw: String = v.text.chars().take(120).collect();
        let preview = sanitize_terminal_text(&preview_raw);
        let _ = writeln!(
            out,
            "\n  {dim_on}view {} (raw bytes {}..{}){reset}\n    {bold_on}\"{preview}\"{reset}",
            idx.saturating_add(1),
            v.raw.0,
            v.raw.1,
        );
    }

    let _ = writeln!(
        out,
        "\n{dim_on}note: no neural classifier ran; run `redeye kit fetch` to install a model kit for prompt-injection scoring{reset}"
    );
    out
}

/// Serialize mapped X-Ray highlights to stable JSON array.
///
/// When `include_decoded` is `false` (default audit logs), decoded excerpts are
/// omitted so zero raw or decoded tool text leaves the host.
#[must_use]
pub(crate) fn highlights_to_json(highlights: &[MappedHighlight], include_decoded: bool) -> Value {
    let items = highlights
        .iter()
        .map(|h| {
            let src = match h.raw.source {
                SpanSource::Raw => "raw".to_owned(),
                SpanSource::View(v) => format!("view:{v}"),
                SpanSource::Mixed => "mixed".to_owned(),
            };
            let mut fields = vec![
                ("question".to_owned(), Value::Str(h.question.to_owned())),
                (
                    "start".to_owned(),
                    Value::Int(i64::try_from(h.raw.start).unwrap_or(i64::MAX)),
                ),
                (
                    "end".to_owned(),
                    Value::Int(i64::try_from(h.raw.end).unwrap_or(i64::MAX)),
                ),
                ("ppm".to_owned(), Value::Int(i64::from(h.peak_ppm))),
                ("source".to_owned(), Value::Str(src)),
            ];
            if include_decoded && let Some(ex) = &h.decoded_excerpt {
                fields.push(("decoded".to_owned(), Value::Str(ex.clone())));
            }
            Value::Object(fields)
        })
        .collect();
    Value::Array(items)
}
