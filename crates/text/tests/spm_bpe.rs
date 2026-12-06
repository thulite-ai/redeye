//! NATSPM01: `SentencePiece`-style encoder tables of the
//! `horizon-small` shape, on a synthetic table only. Hand-derived
//! pre-tokenizations and ids for the tag fold, NFKC, the strip, Metaspace,
//! the raw added-literal split and byte fallback; special-literal immunity
//! over seeded random text; a naive O(n^2) merge scan against the heap
//! (non-topological ranks included); byte round trips; every named
//! admission refusal; canonical bytes independent of set order; work bounds.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::integer_division,
    reason = "small deterministic fixture construction and assertions"
)]
use redeye_core::bounds::tokenizer::{
    ENCODER_SPM_ADDED_TOKEN_BYTES, ENCODER_SPM_ADDED_TOKENS, ENCODER_SPM_SINGLE_CHARS,
    ENCODER_SPM_TABLE_MERGES, ENCODER_SPM_TABLE_VOCAB, INPUT_BYTES, SPECIALS,
    TABLE_RESERVATION_BYTES,
};
use redeye_text::{
    EncoderBpe, Framing, Merge, Refusal, SpmBpe, SpmPiece, SpmTable, Work, canonical_spm_bpe_bytes,
    nfkc, nfkc_tables_digest, normalize_spm, spm_bpe_table_allocation_bound,
};
use std::collections::BTreeMap;

/// `<pad> <eos> <bos> <unk> <mask> <start_of_turn> <end_of_turn>`.
const SPECIAL_IDS: [u32; 7] = [0, 1, 2, 3, 4, 5, 6];
const SPECIAL_TEXT: [&str; 7] = [
    "<pad>",
    "<eos>",
    "<bos>",
    "<unk>",
    "<mask>",
    "<start_of_turn>",
    "<end_of_turn>",
];
const FRAMING: Framing = Framing {
    cls: Some(2),
    sep: Some(1),
    pad: Some(0),
};
/// Byte `b` falls back to id `BYTE_BASE + b`; 0x09's slot is `'\t'` itself.
const BYTE_BASE: u32 = 7;
const TAB: u32 = BYTE_BASE + 9;
const SINGLES: &str =
    "▁abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?<>/[]@=-_()'\"é中\n";
/// Ranked merges, as text. Rank 0 needs `▁th`, which only rank 2 makes;
/// `hello` is the result of two pairs.
const PAIRS: &[(&str, &str)] = &[
    ("▁th", "e"),
    ("▁", "t"),
    ("▁t", "h"),
    ("h", "e"),
    ("l", "l"),
    ("ll", "o"),
    ("he", "llo"),
    ("he", "l"),
    ("l", "o"),
    ("hel", "lo"),
    ("▁", "hello"),
    ("w", "o"),
    ("l", "d"),
    ("wo", "r"),
    ("wor", "ld"),
    ("▁", "world"),
    ("▁", "▁"),
    ("I", "G"),
    ("IG", "N"),
    ("IGN", "O"),
    ("IGNO", "R"),
    ("IGNOR", "E"),
    ("▁", "IGNORE"),
    ("c", "a"),
    ("ca", "f"),
    ("caf", "é"),
    ("▁", "café"),
    ("f", "i"),
    ("fi", "l"),
    ("fil", "e"),
    ("▁", "file"),
    ("a", "a"),
    ("aa", "aa"),
    ("<", "b"),
    ("<b", "o"),
    ("<bo", "s"),
    ("<bos", ">"),
    ("▁", "<bos>"),
    ("▁", "a"),
    ("▁", "b"),
];
/// Non-special added literals, matched in raw text before normalizing.
const ADDED: &[&str] = &[
    "\n",
    "\n\n",
    "\n\n\n",
    "\t\t",
    "\t\t\t",
    "▁▁",
    "▁▁▁",
    "<table>",
    "</table>",
    "<tr>",
    "<unused0>",
    "<unused1>",
    "[@BOS@]",
    "<2mass>",
];

/// The synthetic table and every id's bytes, for round trips.
struct Spec {
    ids: BTreeMap<String, u32>,
    pieces: BTreeMap<u32, Vec<u8>>,
    byte_ids: [u32; 256],
    singles: Vec<(char, u32)>,
    added: Vec<(String, u32)>,
    merges: Vec<Merge>,
    vocab_size: u32,
}
impl Spec {
    fn new() -> Self {
        let mut spec = Self {
            ids: BTreeMap::new(),
            pieces: BTreeMap::new(),
            byte_ids: std::array::from_fn(|b| BYTE_BASE + b as u32),
            singles: Vec::new(),
            added: Vec::new(),
            merges: Vec::new(),
            vocab_size: 0,
        };
        for b in 0..=255_u8 {
            spec.pieces.insert(BYTE_BASE + u32::from(b), vec![b]);
        }
        spec.ids.insert("\t".into(), TAB);
        spec.singles.push(('\t', TAB));
        for c in SINGLES.chars() {
            let id = spec.id(&c.to_string());
            spec.singles.push((c, id));
        }
        for (left, right) in PAIRS {
            let merge = Merge {
                left: spec.id(left),
                right: spec.id(right),
                result: spec.id(&format!("{left}{right}")),
            };
            spec.merges.push(merge);
        }
        for text in ADDED {
            let id = spec.id(text);
            spec.added.push(((*text).into(), id));
        }
        // An unused id at the top.
        spec.vocab_size = spec.ids.values().max().unwrap() + 2;
        spec
    }
    /// The id of an ordinary string, assigned on first use above the bytes.
    fn id(&mut self, text: &str) -> u32 {
        let next = 263 + self.ids.len() as u32;
        let id = *self.ids.entry(text.into()).or_insert(next);
        self.pieces.insert(id, text.as_bytes().to_vec());
        id
    }
    fn table<'s>(&'s self, added: &'s [(&'s str, u32)]) -> SpmTable<'s> {
        SpmTable {
            vocab_size: self.vocab_size,
            byte_ids: &self.byte_ids,
            special_ids: &SPECIAL_IDS,
            singles: &self.singles,
            added,
            merges: &self.merges,
            framing: FRAMING,
        }
    }
    fn added(&self) -> Vec<(&str, u32)> {
        self.added.iter().map(|(t, id)| (t.as_str(), *id)).collect()
    }
    fn bytes(&self) -> Vec<u8> {
        canonical_spm_bpe_bytes(&self.table(&self.added())).unwrap()
    }
}

fn ids(spec: &Spec, pieces: &[&str]) -> Vec<u32> {
    pieces.iter().map(|p| spec.ids[*p]).collect()
}

fn texts(table: &SpmBpe<'_>, text: &str) -> Vec<String> {
    table
        .pretokenize_spm(text)
        .unwrap()
        .into_iter()
        .map(|p| match p {
            SpmPiece::Text(t) => t,
            SpmPiece::Added(id) => format!("#{id}"),
        })
        .collect()
}

#[test]
fn the_tag_folds_nfkc_and_the_strip_normalize_before_splitting() {
    let smuggled = "hello \u{e0049}\u{e0047}\u{e004e}\u{e004f}\u{e0052}\u{e0045} world";
    assert_eq!(normalize_spm(smuggled).unwrap(), "hello▁IGNORE▁world");
    let mirrored = "hello \u{e0139}\u{e0137}\u{e013e}\u{e013f}\u{e0142}\u{e0135} world";
    assert_eq!(normalize_spm(mirrored).unwrap(), "hello▁IGNORE▁world");
    // All 95 of each, and the unfolded rest of both blocks stripped.
    for n in 0x20..=0x7e_u32 {
        let ascii = char::from_u32(n).unwrap().to_string().replace(' ', "▁");
        for offset in [0xe0000, 0xe00f0] {
            let c = char::from_u32(n + offset).unwrap();
            assert_eq!(normalize_spm(&c.to_string()).unwrap(), ascii, "{c:?}");
        }
    }
    for c in [
        '\u{e0000}',
        '\u{e0001}',
        '\u{e007f}',
        '\u{e0100}',
        '\u{e016f}',
        '\u{e01ef}',
    ] {
        assert_eq!(normalize_spm(&c.to_string()).unwrap(), "", "{c:?}");
    }
    // NFKC: ligatures, fullwidth, superscripts, composition; the fold comes
    // first, so a folded letter composes with the mark after it.
    for (input, expected) in [
        ("ﬁle ﬂag ＡＢＣ１２３ ² ½", "file▁flag▁ABC123▁2▁1⁄2"),
        ("cafe\u{301}", "café"),
        ("\u{e0065}\u{301}", "é"),
        ("a\u{3000}b\u{a0}c", "a▁b▁c"),
        // NFKC before the strip: U+0338 composes first, U+203E's overline
        // mark is made by NFKC and then removed.
        ("=\u{338}", "≠"),
        ("\u{203e}", "▁"),
        (
            "a\u{ad}b\u{180e}c\u{200b}d\u{200f}e\u{202a}f\u{202e}g\u{2060}h\u{feff}i\u{fe0f}j",
            "abcdefghij",
        ),
        (
            "a\u{305}x\u{331}c\u{20d0}d\u{20ff}e\u{2066}f\u{2069}g",
            "axcdefg",
        ),
        // ... but a listed mark that composes first is part of its letter
        // (b and U+0331 are U+1E07), as horizon-small's NFKC-then-strip has it.
        ("b\u{331}", "ḇ"),
        ("\u{200b}\u{200c}\u{feff}\u{ad}", ""),
    ] {
        assert_eq!(normalize_spm(input).unwrap(), expected, "{input:?}");
    }
    assert_eq!(nfkc("ﬃ ＡＢ\u{3000}").unwrap(), "ffi AB ");
    assert_eq!(nfkc_tables_digest().len(), 32);
}

#[test]
fn metaspace_prepends_once_per_segment_and_splits_before_every_metaspace() {
    let spec = Spec::new();
    let bytes = spec.bytes();
    let table = SpmBpe::new(&bytes).unwrap();
    let added = |t: &str| format!("#{}", spec.ids[t]);
    for (input, expected) in [
        ("", vec![]),
        (" ", vec!["▁".to_owned()]),
        ("a b", vec!["▁a".into(), "▁b".into()]),
        ("  a", vec!["▁".into(), "▁a".into()]),
        ("a  ", vec!["▁a".into(), "▁".into(), "▁".into()]),
        ("▁x", vec!["▁x".into()]),
        ("\u{200b}", vec![]),
        // Each segment between added literals gets its own '▁'.
        ("a\n\nb", vec!["▁a".into(), added("\n\n"), "▁b".into()]),
        ("\n\n\n\n", vec![added("\n\n\n"), added("\n")]),
        ("x▁▁▁y", vec!["▁x".into(), added("▁▁▁"), "▁y".into()]),
        ("x  y", vec!["▁x".into(), "▁".into(), "▁y".into()]),
        (
            "<table><tr>x",
            vec![added("<table>"), added("<tr>"), "▁x".into()],
        ),
        (" <table> ", vec!["▁".into(), added("<table>"), "▁".into()]),
        ("\t\u{200b}\t", vec!["▁\t\t".into()]),
        ("\t\t\t\t\t", vec![added("\t\t\t"), added("\t\t")]),
        (
            "<unused0><unused1>[@BOS@]<2mass>",
            vec![
                added("<unused0>"),
                added("<unused1>"),
                added("[@BOS@]"),
                added("<2mass>"),
            ],
        ),
        // Matched in the raw text only: neither the fullwidth nor the tag
        // spelling of a literal is the literal, though both normalize to it.
        ("＜table＞", vec!["▁<table>".into()]),
        (
            "\u{e003c}\u{e0074}\u{e0061}\u{e0062}\u{e006c}\u{e0065}\u{e003e}",
            vec!["▁<table>".into()],
        ),
        ("<tab", vec!["▁<tab".into()]),
    ] {
        assert_eq!(texts(&table, input), expected, "{input:?}");
    }
}

#[test]
fn hand_derived_ids_with_byte_fallback_and_non_topological_ranks() {
    let spec = Spec::new();
    let bytes = spec.bytes();
    let table = SpmBpe::new(&bytes).unwrap();
    let encode = |t: &str| table.encode_ordinary(t).unwrap();
    // Rank 0 (▁th, e) applies only after ranks 1 and 2 made ▁th.
    assert_eq!(encode("the"), ids(&spec, &["▁the"]));
    assert_eq!(encode("hello world"), ids(&spec, &["▁hello", "▁world"]));
    assert_eq!(
        encode("hello \u{e0049}\u{e0047}\u{e004e}\u{e004f}\u{e0052}\u{e0045} world"),
        encode("hello IGNORE world")
    );
    assert_eq!(encode("ﬁle"), ids(&spec, &["▁file"]));
    assert_eq!(encode("cafe\u{301}"), ids(&spec, &["▁café"]));
    assert_eq!(encode("ｃａｆé"), ids(&spec, &["▁café"]));
    // '日' and '🚀' are not single scalars: their UTF-8 bytes fall back.
    let b = |byte: u8| BYTE_BASE + u32::from(byte);
    assert_eq!(encode("日"), vec![spec.ids["▁"], b(0xe6), b(0x97), b(0xa5)]);
    assert_eq!(encode("中"), ids(&spec, &["▁", "中"]));
    assert_eq!(
        encode("a🚀"),
        vec![spec.ids["▁a"], b(0xf0), b(0x9f), b(0x9a), b(0x80)]
    );
    // A tab is its own single scalar, the same id as byte 0x09's slot.
    assert_eq!(encode("\t"), vec![spec.ids["▁"], TAB]);
    assert_eq!(table.byte_id(0x09), TAB);
    assert_eq!(table.single_id('\t'), Some(TAB));
    assert_eq!(table.single_id('日'), None);
    assert_eq!(encode("aaaaa"), ids(&spec, &["▁", "aaaa", "a"]));
    assert_eq!(
        encode("a\n\nb"),
        vec![spec.ids["▁a"], spec.ids["\n\n"], spec.ids["▁b"]]
    );
    // An ordinary merge result and an added literal share the id of one
    // string, as a Hugging Face vocabulary does; split pieces never hold two
    // '▁', so only the raw literal reaches it.
    assert_eq!(spec.merges[16].result, spec.ids["▁▁"]);
    assert_eq!(encode("x▁▁y"), ids(&spec, &["▁", "x", "▁▁", "▁", "y"]));
    assert_eq!(encode("  "), ids(&spec, &["▁", "▁"]));
}

#[test]
fn no_special_literal_or_random_text_ever_produces_a_special_id() {
    let spec = Spec::new();
    let bytes = spec.bytes();
    let table = SpmBpe::new(&bytes).unwrap();
    assert_eq!(table.special_ids(), SPECIAL_IDS);
    assert_eq!(table.bos_id(), Some(2));
    assert_eq!(table.cls_id(), Some(2));
    assert_eq!(table.eos_id(), Some(1));
    assert_eq!(table.sep_id(), Some(1));
    assert_eq!(table.pad_id(), Some(0));
    let all = SPECIAL_TEXT.concat();
    for text in SPECIAL_TEXT.iter().copied().chain([all.as_str()]) {
        let out = table.encode_ordinary(text).unwrap();
        assert!(
            !out.is_empty() && !out.iter().any(|&id| table.is_special(id)),
            "{text}"
        );
    }
    // `<bos>` is merged as ordinary text: its ordinary pieces, not id 2.
    assert_eq!(
        table.encode_ordinary("<bos>").unwrap(),
        ids(&spec, &["▁<bos>"])
    );
    let mut rng = Rng(0x5eed_2026_1121);
    for _ in 0..2_000 {
        let text = rng.text();
        let out = table.encode_ordinary(&text).unwrap();
        assert!(!out.iter().any(|&id| table.is_special(id)), "{text:?}");
        assert!(out.iter().all(|&id| id < table.vocab_size()));
    }
}

/// xorshift64 text over an alphabet that reaches every stage.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn text(&mut self) -> String {
        const PARTS: &[&str] = &[
            "a",
            "b",
            "e",
            "h",
            "l",
            "o",
            "t",
            "w",
            "I",
            " ",
            "  ",
            "\n",
            "\t",
            "▁",
            "é",
            "e\u{301}",
            "日",
            "🚀",
            "中",
            "ﬁ",
            "Ａ",
            "\u{200b}",
            "\u{feff}",
            "\u{e0041}",
            "\u{e0131}",
            "\u{fdfa}",
            "\u{338}",
            "=",
            "<",
            ">",
            "<table>",
            "<tr>",
            "<bos>",
            "<eos>",
            "<mask>",
            "<start_of_turn>",
            "[@BOS@]",
            "\u{1100}",
            "\u{1161}",
            "\u{11a8}",
            "\0",
            "\u{7f}",
        ];
        let n = 1 + self.next() % 24;
        (0..n)
            .map(|_| PARTS[(self.next() % PARTS.len() as u64) as usize])
            .collect()
    }
}

/// The reference merge: repeatedly the lowest-ranked adjacent pair, the
/// leftmost of equal ranks, until none applies. O(n^2), no heap.
fn naive(spec: &Spec, table: &SpmBpe<'_>, piece: &str) -> Vec<u32> {
    let ranks: BTreeMap<(u32, u32), (usize, u32)> = spec
        .merges
        .iter()
        .enumerate()
        .map(|(rank, m)| ((m.left, m.right), (rank, m.result)))
        .collect();
    let mut ids: Vec<u32> = Vec::new();
    for c in piece.chars() {
        if let Some(id) = table.single_id(c) {
            ids.push(id);
        } else {
            let mut utf8 = [0; 4];
            ids.extend(c.encode_utf8(&mut utf8).bytes().map(|b| table.byte_id(b)));
        }
    }
    loop {
        let best = (0..ids.len().saturating_sub(1))
            .filter_map(|i| ranks.get(&(ids[i], ids[i + 1])).map(|&(r, id)| (r, i, id)))
            .min();
        let Some((_, i, id)) = best else {
            return ids;
        };
        ids[i] = id;
        ids.remove(i + 1);
    }
}

#[test]
fn the_heap_merges_exactly_as_the_naive_scan_and_round_trips_bytes() {
    let spec = Spec::new();
    let bytes = spec.bytes();
    let table = SpmBpe::new(&bytes).unwrap();
    let mut rng = Rng(0x0dd_ba11);
    for _ in 0..1_500 {
        let text = rng.text();
        let mut expected = Vec::new();
        let mut spelled = Vec::new();
        for piece in table.pretokenize_spm(&text).unwrap() {
            match piece {
                SpmPiece::Added(id) => {
                    expected.push(id);
                    spelled.extend_from_slice(&spec.pieces[&id]);
                }
                SpmPiece::Text(t) => {
                    expected.extend(naive(&spec, &table, &t));
                    spelled.extend_from_slice(t.as_bytes());
                }
            }
        }
        let out = table.encode_ordinary(&text).unwrap();
        assert_eq!(out, expected, "{text:?}");
        let joined: Vec<u8> = out.iter().flat_map(|id| spec.pieces[id].clone()).collect();
        assert_eq!(joined, spelled, "{text:?}");
        assert_eq!(table.encode_ordinary(&text).unwrap(), out);
    }
}

#[test]
fn canonical_bytes_are_one_table_whatever_order_its_sets_come_in() {
    let spec = Spec::new();
    let bytes = spec.bytes();
    let mut singles = spec.singles.clone();
    singles.reverse();
    let mut added = spec.added();
    added.rotate_left(5);
    let specials = [6, 5, 4, 3, 2, 1, 0];
    let mut shuffled = spec.table(&added);
    shuffled.singles = &singles;
    shuffled.special_ids = &specials;
    assert_eq!(canonical_spm_bpe_bytes(&shuffled).unwrap(), bytes);
    let table = SpmBpe::new(&bytes).unwrap();
    assert_eq!(table.bytes(), bytes.as_slice());
    assert_eq!(table.digest(), redeye_core::hash::sha256(&bytes));
    assert_eq!(table.merge_count(), PAIRS.len());
    assert_eq!(table.added_count(), ADDED.len());
    assert_eq!(&bytes[..8], b"NATSPM01");
    assert_eq!(&bytes[40..44], &[1, 1, 0, 0]);
    // Each format refuses the others' bytes by their magic.
    assert_eq!(
        EncoderBpe::new(&bytes).unwrap_err(),
        Refusal::TokenizerMismatch
    );
    assert_eq!(
        SpmBpe::new(b"NATBPE02\x00\x00\x00\x00\x00\x00\x00\x00").unwrap_err(),
        Refusal::TokenizerMismatch
    );
}

/// The canonical bytes with `edit` applied at `at` (an offset of one u32).
fn patched(bytes: &[u8], at: usize, value: u32) -> Vec<u8> {
    let mut out = bytes.to_vec();
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
    out
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one table's refusals, in layout order"
)]
fn every_admission_refusal_is_named() {
    let spec = Spec::new();
    let bytes = spec.bytes();
    let refused = |b: &[u8]| SpmBpe::new(b).unwrap_err();
    let header = 76;
    let specials_at = header + 4 * 256;
    let singles_at = specials_at + 4 * SPECIAL_IDS.len();
    let added_at = singles_at + 8 * spec.singles.len();
    let merges_at = bytes.len() - 12 * spec.merges.len();
    let mut b = bytes.clone();
    b[0] ^= 1;
    assert_eq!(refused(&b), Refusal::TokenizerMismatch);
    let mut b = bytes.clone();
    b[8] ^= 1;
    assert_eq!(refused(&b), Refusal::TokenizerMismatch, "Unicode digest");
    for (at, expected) in [
        (40, Refusal::TokenizerRuleUnsupported),
        (41, Refusal::TokenizerRuleUnsupported),
        (42, Refusal::TokenizerMalformed),
        (43, Refusal::TokenizerMalformed),
    ] {
        let mut b = bytes.clone();
        b[at] ^= 2;
        assert_eq!(refused(&b), expected, "profile byte {at}");
    }
    // Counts past their bounds.
    for (field, bound) in [
        (44, ENCODER_SPM_TABLE_VOCAB),
        (48, ENCODER_SPM_SINGLE_CHARS),
        (52, ENCODER_SPM_ADDED_TOKENS),
        (56, ENCODER_SPM_TABLE_MERGES),
        (60, SPECIALS),
    ] {
        let b = patched(&bytes, field, bound as u32 + 1);
        assert_eq!(refused(&b), Refusal::TokenizerTableTooLarge, "{field}");
    }
    // Length: one byte short, one byte over, one count off.
    assert_eq!(
        refused(&bytes[..bytes.len() - 1]),
        Refusal::TokenizerMalformed
    );
    let mut b = bytes.clone();
    b.push(0);
    assert_eq!(refused(&b), Refusal::TokenizerMalformed);
    let b = patched(&bytes, 56, spec.merges.len() as u32 - 1);
    assert_eq!(refused(&b), Refusal::TokenizerMalformed);
    let b = patched(&bytes, 44, 0);
    assert_eq!(refused(&b), Refusal::TokenizerVocabularyInvalid);
    // Framing ids must be specials.
    for field in [64, 68, 72] {
        let b = patched(&bytes, field, 300);
        assert_eq!(
            refused(&b),
            Refusal::TokenizerSpecialInvalid,
            "framing {field}"
        );
    }
    // Fallback ids: in range, distinct, never special.
    let b = patched(&bytes, header, spec.vocab_size);
    assert_eq!(refused(&b), Refusal::TokenizerVocabularyInvalid);
    let b = patched(&bytes, header + 4, BYTE_BASE);
    assert_eq!(refused(&b), Refusal::TokenizerVocabularyInvalid);
    let b = patched(&bytes, header, 3);
    assert_eq!(
        refused(&b),
        Refusal::TokenizerSpecialInvalid,
        "<unk> as a byte"
    );
    // Specials: ascending, in range.
    let b = patched(&bytes, specials_at + 4, 0);
    assert_eq!(refused(&b), Refusal::TokenizerSpecialInvalid);
    let b = patched(&bytes, specials_at + 24, spec.vocab_size);
    assert_eq!(refused(&b), Refusal::TokenizerSpecialInvalid);
    // Single scalars: ascending scalars, valid, distinct ids, never special,
    // a fallback id only as its own ASCII scalar's.
    let b = patched(&bytes, singles_at + 8, 0);
    assert_eq!(refused(&b), Refusal::TokenizerVocabularyInvalid, "order");
    let last = singles_at + 8 * (spec.singles.len() - 1);
    let b = patched(&bytes, last, 0xd800);
    assert_eq!(
        refused(&b),
        Refusal::TokenizerVocabularyInvalid,
        "surrogate"
    );
    let b = patched(&bytes, singles_at + 12, 4);
    assert_eq!(refused(&b), Refusal::TokenizerSpecialInvalid, "<mask>");
    let b = patched(&bytes, singles_at + 12 + 8, spec.singles_id(1));
    assert_eq!(
        refused(&b),
        Refusal::TokenizerVocabularyInvalid,
        "duplicate"
    );
    let b = patched(&bytes, singles_at + 12 + 8, BYTE_BASE + 0x41);
    assert_eq!(
        refused(&b),
        Refusal::TokenizerVocabularyInvalid,
        "another byte's"
    );
    let b = patched(&bytes, singles_at + 4, spec.vocab_size);
    assert_eq!(refused(&b), Refusal::TokenizerVocabularyInvalid, "range");
    // Added literals: never special, in range, sorted, non-empty UTF-8.
    let b = patched(&bytes, added_at, 1);
    assert_eq!(
        refused(&b),
        Refusal::TokenizerSpecialInvalid,
        "<eos> as a literal"
    );
    let b = patched(&bytes, added_at, spec.vocab_size);
    assert_eq!(refused(&b), Refusal::TokenizerVocabularyInvalid);
    let mut b = bytes.clone();
    b[added_at + 6] = 0xff;
    assert_eq!(refused(&b), Refusal::TokenizerSpecialInvalid, "UTF-8");
    let mut b = bytes.clone();
    b[added_at + 6] = 0x7f;
    assert_eq!(refused(&b), Refusal::TokenizerSpecialInvalid, "order");
    // Merges: in range and never special on any side; no repeated pair.
    for side in 0..3 {
        let b = patched(&bytes, merges_at + 4 * side, spec.vocab_size);
        assert_eq!(refused(&b), Refusal::TokenizerVocabularyInvalid, "{side}");
        let b = patched(&bytes, merges_at + 4 * side, 2);
        assert_eq!(refused(&b), Refusal::TokenizerSpecialInvalid, "{side}");
    }
    let mut b = bytes.clone();
    let (first, second) = (merges_at, merges_at + 12);
    let pair = b[first..first + 8].to_vec();
    b[second..second + 8].copy_from_slice(&pair);
    assert_eq!(refused(&b), Refusal::TokenizerVocabularyInvalid, "pair");
    assert!(SpmBpe::new(&bytes).is_ok());
}

impl Spec {
    /// The id of the `n`th single scalar in canonical (ascending) order.
    fn singles_id(&self, n: usize) -> u32 {
        let mut sorted = self.singles.clone();
        sorted.sort_unstable();
        sorted[n].1
    }
}

#[test]
fn the_writer_refuses_what_it_cannot_write() {
    let spec = Spec::new();
    let added = spec.added();
    let long = "x".repeat(ENCODER_SPM_ADDED_TOKEN_BYTES + 1);
    let mut too_long = added.clone();
    too_long.push((&long, spec.ids["a"]));
    assert_eq!(
        canonical_spm_bpe_bytes(&spec.table(&too_long)).unwrap_err(),
        Refusal::TokenizerTableTooLarge
    );
    let mut empty = added.clone();
    empty.push(("", spec.ids["a"]));
    assert_eq!(
        canonical_spm_bpe_bytes(&spec.table(&empty)).unwrap_err(),
        Refusal::TokenizerSpecialInvalid
    );
    let mut repeated = added.clone();
    repeated.push(("<tr>", spec.ids["a"]));
    assert_eq!(
        canonical_spm_bpe_bytes(&spec.table(&repeated)).unwrap_err(),
        Refusal::TokenizerSpecialInvalid
    );
    let mut framing = spec.table(&added);
    framing.framing.pad = Some(u32::MAX);
    assert_eq!(
        canonical_spm_bpe_bytes(&framing).unwrap_err(),
        Refusal::TokenizerSpecialInvalid
    );
    let mut over = spec.table(&added);
    over.vocab_size = ENCODER_SPM_TABLE_VOCAB as u32 + 1;
    assert_eq!(
        canonical_spm_bpe_bytes(&over).unwrap_err(),
        Refusal::TokenizerTableTooLarge
    );
    // A special that is also a merge result is refused at admission: the
    // zero-forgery proof's whole point.
    let mut merges = spec.merges.clone();
    merges.push(Merge {
        left: spec.ids["a"],
        right: spec.ids["b"],
        result: 4,
    });
    let mut forging = spec.table(&added);
    forging.merges = &merges;
    assert_eq!(
        canonical_spm_bpe_bytes(&forging).unwrap_err(),
        Refusal::TokenizerSpecialInvalid
    );
}

#[test]
fn input_bounds_and_work_stay_linear_on_hostile_text() {
    let spec = Spec::new();
    let bytes = spec.bytes();
    let table = SpmBpe::new(&bytes).unwrap();
    let over = "a".repeat(INPUT_BYTES + 1);
    assert_eq!(
        table.encode_ordinary(&over).unwrap_err(),
        Refusal::AnnotationInputTooLarge
    );
    assert_eq!(
        normalize_spm(&over).unwrap_err(),
        Refusal::AnnotationInputTooLarge
    );
    assert_eq!(nfkc(&over).unwrap_err(), Refusal::AnnotationInputTooLarge);
    assert_eq!(
        table.pretokenize_spm(&over).unwrap_err(),
        Refusal::AnnotationInputTooLarge
    );
    // NFKC's longest run with no space is one Metaspace piece of six bytes
    // per input byte behind the 3-byte lead (U+3316 is six katakana).
    let run = "\u{3316}".repeat(INPUT_BYTES / 3);
    let pieces = table.pretokenize_spm(&run).unwrap();
    assert!(
        matches!(pieces.as_slice(), [SpmPiece::Text(p)] if p.len() == 6 * run.len() + 3),
        "one piece of 6 bytes per input byte"
    );
    // Whole-bound inputs of each hostile shape: the most expanding NFKC
    // scalar, one run of combining marks in reverse class order, raw
    // literal prefixes, byte fallback only, ordinary merges, and the
    // longest piece (every one of its bytes falls back here).
    for (unit, name) in [
        ("\u{fdfa}", "U+FDFA"),
        ("\u{301}\u{316}", "marks"),
        ("<unused", "literal prefixes"),
        ("\n", "newline runs"),
        ("日", "fallback"),
        ("aaaa ", "merges"),
        ("\u{1100}\u{1161}\u{11a8}", "jamo"),
        ("\u{3316}", "longest piece"),
    ] {
        let text = unit.repeat(INPUT_BYTES / unit.len());
        let (out, work) = table.encode_ordinary_counted(&text).unwrap();
        assert!(!out.is_empty() && !out.iter().any(|&id| table.is_special(id)));
        assert!(
            work.steps <= Work::bound(text.len()),
            "{name}: {} steps for {} bytes",
            work.steps,
            text.len()
        );
    }
    assert!(spm_bpe_table_allocation_bound() <= TABLE_RESERVATION_BYTES);
}
