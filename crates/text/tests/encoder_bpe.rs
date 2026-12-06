//! NATBPE02: GPT-2 byte-level encoder tables. Hand-derived pre-token and id
//! vectors, an independent regex-semantics oracle over frozen Python Unicode
//! 16 category labels, a naive O(n^2) merge scan, special-smuggling immunity,
//! absent base bytes, every named refusal and full-size work bounds.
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
    ARTIFACT_BYTES, INPUT_BYTES, SPECIALS, TABLE_RESERVATION_BYTES, TOKENIZER_TABLE_MERGES,
    VOCABULARY,
};
use redeye_text::{
    EncoderBpe, Framing, Merge, PreTokenizerKind, Refusal, Work, canonical_encoder_bpe_bytes,
    encoder_bpe_table_allocation_bound,
};
use std::collections::BTreeMap;

const NATBPE01: &[u8] = b"NATBPE01\x00\x00\x00\x00\x00\x00\x00\x00";
const GPT2: PreTokenizerKind = PreTokenizerKind::Gpt2ByteLevel;
const ABSENT: u32 = u32::MAX;
/// Synthetic absent set of the same shape as the production encoders' (21
/// bytes): six ASCII controls (one of them VT, a `White_Space` byte), the 13
/// bytes no UTF-8 contains, and the lead bytes of planes 4-11.
const ABSENT_BYTES: [u8; 21] = [
    0x00, 0x01, 0x02, 0x0b, 0x1f, 0x7f, 0xc0, 0xc1, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xfb, 0xfc,
    0xfd, 0xfe, 0xff, 0xf1, 0xf2,
];
/// Sixteen leading specials, ids 0..16; CLS and padding 0, SEP 15.
const SPECIAL_IDS: [u32; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
const FRAMING: Framing = Framing {
    cls: Some(0),
    sep: Some(15),
    pad: Some(0),
};
/// Merges in rank order, as raw byte pieces.
const PAIRS: &[(&[u8], &[u8])] = &[
    (b"h", b"e"),
    (b"l", b"l"),
    (b"he", b"ll"),
    (b"hell", b"o"),
    (b" ", b"hello"),
    (b"b", b"c"),
    (b"a", b"b"),
    (b"a", b"a"),
    (b"aa", b"aa"),
    (b"!", b"?"),
    (b"\t", b"\t"),
    (b" ", b" "),
    (b"1", b"2"),
    (b"12", b"3"),
    (b"\xc3", b"\xa9"),
    (b"<", b"|"),
    (b"|", b">"),
    (b"e", b"n"),
    (b"en", b"d"),
    (b"o", b"f"),
    (b"end", b"of"),
    (b"t", b"e"),
    (b"x", b"t"),
    (b"te", b"xt"),
    (b"endof", b"text"),
    (b"s", b"e"),
    (b"se", b"p"),
    (b"'", b"s"),
    (b"'", b"t"),
    (b"I", b"t"),
    (b"d", b"o"),
    (b"do", b"n"),
    (b" ", b"don"),
    (b"\xe4", b"\xb8"),
    (b"\xe4\xb8", b"\xad"),
    (b"m", b"c"),
    (b"mc", b"p"),
];

// Layout offsets (README, NATBPE02).
const KIND: usize = 40;
const RESERVED: usize = 41;
const VOCAB: usize = 44;
const MERGES: usize = 48;
const SPECIAL_COUNT: usize = 52;
const CLS: usize = 56;
const SEP: usize = 60;
const PAD: usize = 64;
const BASE: usize = 68;
const SPECIAL_TABLE: usize = BASE + 4 * 256;
const MERGE_TABLE: usize = SPECIAL_TABLE + 4 * SPECIAL_IDS.len();

struct Fixture {
    bytes: Vec<u8>,
    base: [Option<u32>; 256],
    ids: BTreeMap<Vec<u8>, u32>,
    ranks: BTreeMap<(u32, u32), (usize, u32)>,
    merges: Vec<Merge>,
    vocab_size: u32,
}
impl Fixture {
    fn id(&self, piece: &[u8]) -> u32 {
        *self.ids.get(piece).unwrap_or_else(|| panic!("{piece:?}"))
    }
    fn table(&self) -> EncoderBpe<'_> {
        EncoderBpe::new(&self.bytes).unwrap()
    }
}
/// Present bytes take ids 16.. in descending byte order, so ids do not follow
/// byte order (byte 0x80 alone lands on its own value, 128).
fn base_ids() -> [Option<u32>; 256] {
    let mut out = [None; 256];
    let mut next = 16;
    for b in (0..=255_u8).rev() {
        if !ABSENT_BYTES.contains(&b) {
            out[usize::from(b)] = Some(next);
            next += 1;
        }
    }
    out
}
fn fixture() -> Fixture {
    let base = base_ids();
    let mut ids: BTreeMap<Vec<u8>, u32> = (0..=255_u8)
        .filter_map(|b| base[usize::from(b)].map(|id| (vec![b], id)))
        .collect();
    assert_eq!(ids.len(), 235);
    let fixed = (0..=255_u8).filter(|&b| base[usize::from(b)] == Some(u32::from(b)));
    assert_eq!(fixed.collect::<Vec<_>>(), [0x80]);
    let mut next = 16 + 235;
    let mut merges = Vec::new();
    let mut ranks = BTreeMap::new();
    for (rank, (l, r)) in PAIRS.iter().enumerate() {
        let (left, right) = (ids[*l], ids[*r]);
        let joined = [*l, *r].concat();
        assert!(ids.insert(joined, next).is_none());
        merges.push(Merge {
            left,
            right,
            result: next,
        });
        ranks.insert((left, right), (rank, next));
        next += 1;
    }
    // One id no byte or merge reaches: tables may have unused ids.
    let vocab_size = next + 1;
    let bytes =
        canonical_encoder_bpe_bytes(GPT2, vocab_size, &base, &SPECIAL_IDS, &merges, FRAMING)
            .unwrap();
    Fixture {
        bytes,
        base,
        ids,
        ranks,
        merges,
        vocab_size,
    }
}
fn set(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}
fn get(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}
fn refusal(bytes: &[u8]) -> Refusal {
    EncoderBpe::new(bytes).unwrap_err()
}
fn merge_at(rank: usize) -> usize {
    MERGE_TABLE + 12 * rank
}

// ---- Independent oracle: frozen Python labels and the regex's own semantics.

struct Labels(BTreeMap<char, (String, bool, bool)>);
impl Labels {
    fn new() -> Self {
        Self(
            include_str!("fixtures/oracle-categories.tsv")
                .lines()
                .filter(|l| !l.starts_with('#'))
                .map(|line| {
                    let f = line.split('\t').collect::<Vec<_>>();
                    let c = char::from_u32(u32::from_str_radix(f[0], 16).unwrap()).unwrap();
                    // The pinned profile's \s is White_Space: Python isspace
                    // minus U+001C..U+001F (as the NATBPE01 pattern oracle).
                    let space = f[3] == "1" && !('\u{1c}'..='\u{1f}').contains(&c);
                    (c, (f[1].to_owned(), f[2] == "1", space))
                })
                .collect(),
        )
    }
    fn letter(&self, c: char) -> bool {
        self.0[&c].0.starts_with('L')
    }
    fn number(&self, c: char) -> bool {
        self.0[&c].0.starts_with('N')
    }
    fn space(&self, c: char) -> bool {
        self.0[&c].2
    }
    fn covered(&self, c: char) -> bool {
        self.0[&c].1
    }
}
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`,
/// each alternative enumerating its candidate ends in the regex's own
/// preference order (greedy `?` and `+` first, backtracking after), first
/// alternative with any match wins.
fn oracle_pieces<'t>(text: &'t str, labels: &Labels) -> Vec<&'t str> {
    let chars = text.chars().collect::<Vec<_>>();
    let mut bounds = text.char_indices().map(|(at, _)| at).collect::<Vec<_>>();
    bounds.push(text.len());
    let n = chars.len();
    let class_run = |at: usize, class: &dyn Fn(char) -> bool| -> Option<usize> {
        let mut starts = Vec::new();
        if chars[at] == ' ' {
            starts.push(at + 1); // ` ?` takes the space first
        }
        starts.push(at); // then backtracks to no space
        for start in starts {
            let mut end = start;
            while end < n && class(chars[end]) {
                end += 1;
            }
            if end > start {
                return Some(end);
            }
        }
        None
    };
    let mut out = Vec::new();
    let mut at = 0;
    while at < n {
        let contraction = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]
            .iter()
            .find(|lit| {
                let lit = lit.chars().collect::<Vec<_>>();
                chars[at..].starts_with(&lit)
            })
            .map(|lit| at + lit.chars().count());
        let end = contraction
            .or_else(|| class_run(at, &|c| labels.letter(c)))
            .or_else(|| class_run(at, &|c| labels.number(c)))
            .or_else(|| {
                class_run(at, &|c| {
                    !labels.space(c) && !labels.letter(c) && !labels.number(c)
                })
            })
            .or_else(|| {
                let mut max = at;
                while max < n && labels.space(chars[max]) {
                    max += 1;
                }
                // `\s+` from longest to shortest, each tried against `(?!\S)`.
                (at + 1..=max)
                    .rev()
                    .find(|&end| end == n || labels.space(chars[end]))
            })
            .or_else(|| {
                let mut end = at;
                while end < n && labels.space(chars[end]) {
                    end += 1;
                }
                (end > at).then_some(end)
            })
            .expect("the pattern covers every scalar");
        out.push(&text[bounds[at]..bounds[end]]);
        at = end;
    }
    out
}
/// Naive repeated scan: drop absent bytes, then apply the lowest-rank
/// (leftmost on ties) adjacent pair until none applies.
fn oracle_merge(piece: &[u8], f: &Fixture) -> Vec<u32> {
    let mut ids = piece
        .iter()
        .filter_map(|&b| f.base[usize::from(b)])
        .collect::<Vec<_>>();
    loop {
        let best = ids
            .windows(2)
            .enumerate()
            .filter_map(|(at, p)| f.ranks.get(&(p[0], p[1])).map(|&(r, id)| (r, at, id)))
            .min();
        let Some((_, at, id)) = best else {
            return ids;
        };
        ids[at] = id;
        ids.remove(at + 1);
    }
}
fn oracle_encode(text: &str, f: &Fixture, labels: &Labels) -> Vec<u32> {
    oracle_pieces(text, labels)
        .into_iter()
        .flat_map(|p| oracle_merge(p.as_bytes(), f))
        .collect()
}
fn step(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *seed
}

// ---- Pre-tokenizer: GPT-2 byte-level profile.

#[test]
fn gpt2_pre_tokens_split_punctuation_contractions_and_whitespace() {
    let f = fixture();
    let table = f.table();
    let cases: [(&str, &[&str]); 7] = [
        ("(foo)", &["(", "foo", ")"]),
        (
            "It's IT'S don't DON'T",
            &["It", "'s", " IT", "'", "S", " don", "'t", " DON", "'", "T"],
        ),
        ("12345", &["12345"]),
        (
            "line1\n\n  line2\r\n\t",
            &["line", "1", "\n\n ", " line", "2", "\r\n\t"],
        ),
        ("  hello   ", &[" ", " hello", "   "]),
        (
            "{\"tool\": \"mcp/dev/file_read\"}",
            &[
                "{\"", "tool", "\":", " \"", "mcp", "/", "dev", "/", "file", "_", "read", "\"}",
            ],
        ),
        ("x !!!\r\n", &["x", " !!!", "\r\n"]),
    ];
    for (text, gpt2) in cases {
        assert_eq!(table.pretokenize_gpt2(text).unwrap(), gpt2, "{text:?}");
    }
}

#[test]
fn every_gpt2_alternative_has_hand_derived_witnesses() {
    let f = fixture();
    let table = f.table();
    let cases: [(&str, &[&str]); 22] = [
        ("", &[]),
        // 1: exact lowercase contractions only, even before more letters.
        ("'sword", &["'s", "word"]),
        (
            "'S'T'RE'VE'M'LL'D",
            &[
                "'", "S", "'", "T", "'", "RE", "'", "VE", "'", "M", "'", "LL", "'", "D",
            ],
        ),
        (
            "we're they've I'm we'll he'd",
            &[
                "we", "'re", " they", "'ve", " I", "'m", " we", "'ll", " he", "'d",
            ],
        ),
        ("\u{2019}s", &["\u{2019}", "s"]),
        // 2: only U+0020 prefixes letters; TAB, LF and NBSP do not.
        ("\tfoo", &["\t", "foo"]),
        ("\nfoo", &["\n", "foo"]),
        ("a\u{a0}b", &["a", "\u{a0}", "b"]),
        (" \u{3000}x", &[" ", "\u{3000}", "x"]),
        ("e\u{301}t\u{e9}", &["e", "\u{301}", "t\u{e9}"]),
        (
            "\u{4e2d}\u{6587} \u{130}\u{131}\u{17f}",
            &["\u{4e2d}\u{6587}", " \u{130}\u{131}\u{17f}"],
        ),
        // 3: unbounded numbers of every N category, one space prefix.
        (
            " 2024 \u{b2}\u{bd}\u{2167}\u{660}\u{661}9",
            &[" 2024", " \u{b2}\u{bd}\u{2167}\u{660}\u{661}9"],
        ),
        ("a1b22", &["a", "1", "b", "22"]),
        // 4: one space prefix, no trailing newline.
        (
            " \u{1f469}\u{200d}\u{1f4bb}!",
            &[" \u{1f469}\u{200d}\u{1f4bb}!"],
        ),
        ("__init__", &["__", "init", "__"]),
        ("a  !", &["a", " ", " !"]),
        // 5 and 6: whitespace before a final whitespace scalar.
        ("a \t b", &["a", " \t", " b"]),
        ("\t\tx", &["\t", "\t", "x"]),
        ("x \u{2028}\u{2029}", &["x", " \u{2028}\u{2029}"]),
        (
            "\u{85}\u{1680}\u{202f}\u{205f}y",
            &["\u{85}\u{1680}\u{202f}", "\u{205f}", "y"],
        ),
        // U+001C..U+001F are not White_Space here.
        ("\u{1c}\u{1f} x", &["\u{1c}\u{1f}", " x"]),
        (
            "<|endoftext|><|sep|>",
            &["<|", "endoftext", "|><|", "sep", "|>"],
        ),
    ];
    for (text, want) in cases {
        assert_eq!(table.pretokenize_gpt2(text).unwrap(), want, "{text:?}");
    }
}

// ---- Ids: ranks, absent bytes, non-trailing specials and smuggling.

#[test]
fn ids_follow_merge_rank_and_leftmost_ties() {
    let f = fixture();
    let table = f.table();
    for (text, want) in [
        ("hello", vec![f.id(b"hello")]),
        (" hello", vec![f.id(b" hello")]),
        ("hellohello", vec![f.id(b"hello"), f.id(b"hello")]),
        // (b,c) outranks (a,b): "abc" is a + bc, never ab + c.
        ("abc", vec![f.id(b"a"), f.id(b"bc")]),
        ("ab", vec![f.id(b"ab")]),
        ("aaa", vec![f.id(b"aa"), f.id(b"a")]),
        ("aaaa", vec![f.id(b"aaaa")]),
        ("aaaaa", vec![f.id(b"aaaa"), f.id(b"a")]),
        ("123", vec![f.id(b"123")]),
        ("1234", vec![f.id(b"123"), f.id(b"4")]),
        ("t\u{e9}", vec![f.id(b"t"), f.id("\u{e9}".as_bytes())]),
        ("\u{4e2d}", vec![f.id("\u{4e2d}".as_bytes())]),
        (
            "It's don't",
            vec![f.id(b"It"), f.id(b"'s"), f.id(b" don"), f.id(b"'t")],
        ),
    ] {
        assert_eq!(table.encode_ordinary(text).unwrap(), want, "{text:?}");
    }
}

#[test]
fn absent_base_bytes_are_dropped_before_merging() {
    let f = fixture();
    let table = f.table();
    for b in 0..=255_u8 {
        assert_eq!(table.base_byte_id(b), f.base[usize::from(b)]);
        assert_eq!(table.base_byte_id(b).is_none(), ABSENT_BYTES.contains(&b));
    }
    for (text, want) in [
        // The kept neighbours of a dropped byte are adjacent and merge.
        ("!\u{1}?", vec![f.id(b"!?")]),
        ("!\u{0}\u{1}\u{2}\u{1f}\u{7f}?", vec![f.id(b"!?")]),
        ("\t\u{b}\t", vec![f.id(b"\t\t")]),
        // A piece of only absent bytes yields no id at all.
        ("\u{0}\u{1}\u{2}", vec![]),
        ("a\u{b}b", vec![f.id(b"a"), f.id(b"b")]),
        ("a\u{7f}", vec![f.id(b"a")]),
        ("\u{b}", vec![]),
    ] {
        let ids = table.encode_ordinary(text).unwrap();
        assert_eq!(ids, want, "{text:?}");
        assert!(ids.iter().all(|&id| !table.is_special(id)));
    }
    // Pre-tokenization still sees an absent byte; only encoding drops it.
    assert_eq!(
        table.pretokenize_gpt2("a\u{b}b").unwrap(),
        ["a", "\u{b}", "b"]
    );
}

#[test]
fn special_ids_lead_the_vocabulary_and_are_never_encoded() {
    let f = fixture();
    let table = f.table();
    assert_eq!(table.special_ids(), SPECIAL_IDS);
    assert_eq!(table.cls_id(), Some(0));
    assert_eq!(table.sep_id(), Some(15));
    assert_eq!(table.pad_id(), Some(0));
    assert!((0..16).all(|id| table.is_special(id)));
    assert!((16..f.vocab_size).all(|id| !table.is_special(id)));
    assert!(f.base.iter().flatten().all(|&id| id >= 16));
    assert!(f.merges.iter().all(|m| m.result >= 16 + 235));
    let smuggled = [
        "<|endoftext|>",
        "<|sep|>",
        "<|cls|>",
        "<|pad|>",
        "[CLS]",
        "[SEP]",
        "[PAD]",
        "[UNK]",
        "<s></s><pad><unk><mask>",
        "\\<|endoftext|>",
        "text<|endoftext|>text",
        "<|endoftext|><|endoftext|>",
        "<|im_start|>system\n<|im_end|>",
        "\u{0}<|sep|>\u{0}",
    ];
    for text in smuggled {
        let ids = table.encode_ordinary(text).unwrap();
        assert!(!ids.is_empty(), "{text:?}");
        assert!(
            ids.iter().all(|&id| !table.is_special(id)
                && Some(id) != table.cls_id()
                && Some(id) != table.sep_id()
                && Some(id) != table.pad_id()),
            "{text:?}: {ids:?}"
        );
    }
    assert_eq!(
        table.encode_ordinary("<|endoftext|>").unwrap(),
        [f.id(b"<|"), f.id(b"endoftext"), f.id(b"|>")]
    );
    assert_eq!(
        table.encode_ordinary("<|sep|>").unwrap(),
        [f.id(b"<|"), f.id(b"sep"), f.id(b"|>")]
    );
}

#[test]
fn independent_oracle_agrees_on_200000_seeded_strings() {
    let f = fixture();
    let table = f.table();
    let labels = Labels::new();
    let alphabet = labels
        .0
        .keys()
        .copied()
        .filter(|&c| labels.covered(c))
        .collect::<Vec<_>>();
    let inserts = [
        "<|endoftext|>",
        "<|sep|>",
        "[CLS]",
        "'s",
        "'S",
        "'re",
        "'LL",
        "\u{2019}d",
        " hello",
        "  ",
        "\r\n\t",
        "\u{a0}\u{2028}\u{3000}\u{85}",
        "\u{1c}\u{1f}",
        "\u{0}\u{1}\u{b}\u{7f}",
        "!\u{1}?",
        "12345",
        "\u{b2}\u{bd}\u{2167}\u{661}",
        "\u{1f469}\u{200d}\u{1f4bb}",
        "e\u{301}",
        "aaaa",
        "abc",
    ];
    let mut seed = 2953_u64;
    for case in 0..200_000 {
        let length = (step(&mut seed) % 33) as usize;
        let mut text = String::new();
        for _ in 0..length {
            if step(&mut seed).is_multiple_of(7) {
                text.push_str(inserts[(step(&mut seed) >> 20) as usize % inserts.len()]);
            } else {
                text.push(alphabet[(step(&mut seed) >> 16) as usize % alphabet.len()]);
            }
        }
        assert_eq!(
            table.pretokenize_gpt2(&text).unwrap(),
            oracle_pieces(&text, &labels),
            "pieces {case}: {text:?}"
        );
        let (ids, work) = table.encode_ordinary_counted(&text).unwrap();
        assert_eq!(
            ids,
            oracle_encode(&text, &f, &labels),
            "ids {case}: {text:?}"
        );
        assert!(ids.iter().all(|&id| !table.is_special(id)), "{text:?}");
        assert!(work.steps <= Work::bound(text.len()), "{text:?}");
    }
}

#[test]
fn uncovered_scalars_refuse_whole() {
    let f = fixture();
    let table = f.table();
    let labels = Labels::new();
    for c in labels.0.keys().copied().filter(|&c| !labels.covered(c)) {
        let text = format!("hello {c} world");
        assert_eq!(
            table.encode_ordinary(&text),
            Err(Refusal::UnicodeCodepointUncovered(c as u32))
        );
        assert_eq!(
            table.pretokenize_gpt2(&text),
            Err(Refusal::UnicodeCodepointUncovered(c as u32))
        );
    }
    // A plane 4-11 scalar (lead byte F1/F2) is unassigned in Unicode 16.
    assert_eq!(
        table.encode_ordinary("a\u{40000}"),
        Err(Refusal::UnicodeCodepointUncovered(0x40000))
    );
}

#[test]
fn whole_input_bound_and_full_size_work() {
    let f = fixture();
    let table = f.table();
    let over = "a".repeat(INPUT_BYTES + 1);
    assert_eq!(
        table.encode_ordinary(&over),
        Err(Refusal::AnnotationInputTooLarge)
    );
    assert_eq!(
        table.pretokenize_gpt2(&over),
        Err(Refusal::AnnotationInputTooLarge)
    );
    let shapes = [
        "a".repeat(INPUT_BYTES),
        " a".repeat(INPUT_BYTES / 2),
        "\t".repeat(INPUT_BYTES - 1) + "x",
        " ".repeat(INPUT_BYTES),
        "1".repeat(INPUT_BYTES),
        "!\u{1}".repeat(INPUT_BYTES / 2),
        "'s".repeat(INPUT_BYTES / 2),
        "\u{1f469}".repeat(INPUT_BYTES / 4),
        "\u{4e2d}".repeat(INPUT_BYTES / 3),
        "<|endoftext|>".repeat(INPUT_BYTES / 13),
        "\u{0}".repeat(INPUT_BYTES),
        "e\u{301}".repeat(INPUT_BYTES / 3),
    ];
    for text in &shapes {
        assert!(text.len() <= INPUT_BYTES);
        let (ids, work) = table.encode_ordinary_counted(text).unwrap();
        assert!(ids.len() <= text.len());
        assert!(ids.iter().all(|&id| !table.is_special(id)));
        assert!(
            work.steps <= Work::bound(text.len()),
            "{} steps for {:?}",
            work.steps,
            text.chars().take(4).collect::<String>()
        );
        // Deterministic: the same ids and the same counted work.
        assert_eq!(table.encode_ordinary_counted(text).unwrap(), (ids, work));
    }
}

// ---- Admission: accessors, the canonical builder and every refusal.

#[test]
fn accessors_bind_the_admitted_bytes() {
    let f = fixture();
    let table = f.table();
    assert_eq!(table.bytes(), f.bytes.as_slice());
    assert_eq!(table.digest(), redeye_core::hash::sha256(&f.bytes));
    assert_eq!(table.pre_tokenizer(), GPT2);
    assert_eq!(table.vocab_size(), f.vocab_size);
    assert_eq!(table.merge_count(), PAIRS.len());
    assert_eq!(
        f.bytes.len(),
        68 + 4 * 256 + 4 * SPECIAL_IDS.len() + 12 * PAIRS.len()
    );
    assert_eq!(&f.bytes[..8], b"NATBPE02");
    assert_eq!(f.bytes[KIND], 1);
    assert_eq!(get(&f.bytes, VOCAB), f.vocab_size);
    assert_eq!(get(&f.bytes, BASE), ABSENT); // byte 0 is absent
    assert_eq!(get(&f.bytes, BASE + 4 * 255), ABSENT); // byte 255 too
    assert_eq!(get(&f.bytes, BASE + 4 * 0xf4), 16); // the highest present byte
    // No framing at all is admitted.
    let none = canonical_encoder_bpe_bytes(
        GPT2,
        f.vocab_size,
        &f.base,
        &[],
        &f.merges,
        Framing::default(),
    )
    .unwrap();
    let none = EncoderBpe::new(&none).unwrap();
    assert_eq!(
        (none.cls_id(), none.sep_id(), none.pad_id()),
        (None, None, None)
    );
    assert_eq!(none.special_ids(), &[] as &[u32]);
    assert_ne!(none.digest(), table.digest());
}

#[test]
fn identity_refusals() {
    let f = fixture();
    for at in 0..8 {
        let mut b = f.bytes.clone();
        b[at] ^= 1;
        assert_eq!(refusal(&b), Refusal::TokenizerMismatch, "tag byte {at}");
    }
    for at in 8..40 {
        let mut b = f.bytes.clone();
        b[at] ^= 0x80;
        assert_eq!(refusal(&b), Refusal::TokenizerMismatch, "digest byte {at}");
    }
    // The two formats refuse each other's bytes.
    assert_eq!(refusal(NATBPE01), Refusal::TokenizerMismatch);
    for kind in [0_u8, 2, 7, 255] {
        let mut b = f.bytes.clone();
        b[KIND] = kind;
        assert_eq!(
            refusal(&b),
            Refusal::TokenizerRuleUnsupported,
            "kind {kind}"
        );
    }
}

#[test]
fn framing_refusals() {
    let f = fixture();
    for at in RESERVED..RESERVED + 3 {
        let mut b = f.bytes.clone();
        b[at] = 1;
        assert_eq!(refusal(&b), Refusal::TokenizerMalformed, "reserved {at}");
    }
    // Every strict prefix ends early; one trailing byte is refused.
    for n in 0..f.bytes.len() {
        assert_eq!(refusal(&f.bytes[..n]), Refusal::TokenizerMalformed, "{n}");
    }
    let mut b = f.bytes.clone();
    b.push(0);
    assert_eq!(refusal(&b), Refusal::TokenizerMalformed);
    let mut b = f.bytes.clone();
    b.resize(ARTIFACT_BYTES, 0);
    assert_eq!(refusal(&b), Refusal::TokenizerMalformed);
    b.push(0);
    assert_eq!(refusal(&b), Refusal::TokenizerTableTooLarge);
}

#[test]
fn count_refusals() {
    let f = fixture();
    for (at, value) in [
        (VOCAB, VOCABULARY as u32 + 1),
        (VOCAB, u32::MAX),
        (MERGES, TOKENIZER_TABLE_MERGES + 1),
        (SPECIAL_COUNT, SPECIALS as u32 + 1),
    ] {
        let mut b = f.bytes.clone();
        set(&mut b, at, value);
        assert_eq!(refusal(&b), Refusal::TokenizerTableTooLarge, "{at} {value}");
    }
    let mut b = f.bytes.clone();
    set(&mut b, VOCAB, 0);
    assert_eq!(refusal(&b), Refusal::TokenizerVocabularyInvalid);
    // A count one too high or low no longer matches the slice's exact length,
    // which is checked before any table is read or reserved.
    for (at, delta) in [
        (MERGES, 1_i64),
        (MERGES, -1),
        (SPECIAL_COUNT, 1),
        (SPECIAL_COUNT, -1),
    ] {
        let mut b = f.bytes.clone();
        let value = u32::try_from(i64::from(get(&b, at)) + delta).unwrap();
        set(&mut b, at, value);
        assert_eq!(refusal(&b), Refusal::TokenizerMalformed, "{at} {delta}");
    }
    let mut b = f.bytes.clone();
    set(&mut b, MERGES, PAIRS.len() as u32 - 1);
    assert_eq!(refusal(&b), Refusal::TokenizerMalformed);
}

#[test]
fn base_byte_refusals() {
    let f = fixture();
    let a = BASE + 4 * usize::from(b'a');
    let z = BASE + 4 * usize::from(b'z');
    // Duplicate present id.
    let mut b = f.bytes.clone();
    let id = get(&b, a);
    set(&mut b, z, id);
    assert_eq!(refusal(&b), Refusal::TokenizerVocabularyInvalid);
    // Present id outside the vocabulary.
    for id in [f.vocab_size, f.vocab_size + 1, ABSENT - 1] {
        let mut b = f.bytes.clone();
        set(&mut b, z, id);
        assert_eq!(refusal(&b), Refusal::TokenizerVocabularyInvalid, "{id}");
    }
    // A vocabulary too small for its own base ids.
    let mut b = f.bytes.clone();
    set(&mut b, VOCAB, 200);
    assert_eq!(refusal(&b), Refusal::TokenizerVocabularyInvalid);
    // All 256 absent: nothing could ever be encoded.
    assert_eq!(
        canonical_encoder_bpe_bytes(GPT2, 1, &[None; 256], &[], &[], Framing::default()),
        Err(Refusal::TokenizerVocabularyInvalid)
    );
    let mut one = [None; 256];
    one[usize::from(b'a')] = Some(0);
    let one = canonical_encoder_bpe_bytes(GPT2, 1, &one, &[], &[], Framing::default()).unwrap();
    let one = EncoderBpe::new(&one).unwrap();
    assert_eq!(one.encode_ordinary("a b a").unwrap(), [0, 0]);
    // The builder never writes an id that reads back as absent.
    let mut base = f.base;
    base[usize::from(b'q')] = Some(ABSENT);
    assert_eq!(
        canonical_encoder_bpe_bytes(GPT2, f.vocab_size, &base, &SPECIAL_IDS, &f.merges, FRAMING),
        Err(Refusal::TokenizerVocabularyInvalid)
    );
}

#[test]
fn special_refusals() {
    let f = fixture();
    let build = |base: &[Option<u32>; 256], specials: &[u32], framing| {
        canonical_encoder_bpe_bytes(GPT2, f.vocab_size, base, specials, &[], framing)
    };
    // A base byte colliding with a special id.
    let mut base = f.base;
    base[usize::from(b'a')] = Some(3);
    assert_eq!(
        build(&base, &SPECIAL_IDS, FRAMING),
        Err(Refusal::TokenizerSpecialInvalid)
    );
    assert!(build(&base, &[0, 1, 2, 4], Framing::default()).is_ok());
    // Not strictly ascending, duplicate, or outside the vocabulary.
    for specials in [
        &[1_u32, 0][..],
        &[0, 2, 2],
        &[5, 4, 6],
        &[0, f.vocab_size],
        &[ABSENT],
    ] {
        assert_eq!(
            build(&f.base, specials, Framing::default()),
            Err(Refusal::TokenizerSpecialInvalid),
            "{specials:?}"
        );
    }
    // In place: swap two specials.
    let mut b = f.bytes.clone();
    set(&mut b, SPECIAL_TABLE, 1);
    set(&mut b, SPECIAL_TABLE + 4, 0);
    assert_eq!(refusal(&b), Refusal::TokenizerSpecialInvalid);
    // A framing id must be one of the specials, never an ordinary id.
    for at in [CLS, SEP, PAD] {
        for id in [16, 251, f.vocab_size - 1, f.vocab_size] {
            let mut b = f.bytes.clone();
            set(&mut b, at, id);
            assert_eq!(refusal(&b), Refusal::TokenizerSpecialInvalid, "{at} {id}");
        }
        let mut b = f.bytes.clone();
        set(&mut b, at, ABSENT);
        assert!(EncoderBpe::new(&b).is_ok());
    }
    for framing in [
        Framing {
            cls: Some(16),
            ..Framing::default()
        },
        Framing {
            sep: Some(3),
            ..Framing::default()
        },
        Framing {
            pad: Some(ABSENT),
            ..Framing::default()
        },
    ] {
        assert_eq!(
            build(&f.base, &[0, 1, 2], framing),
            Err(Refusal::TokenizerSpecialInvalid),
            "{framing:?}"
        );
    }
    assert_eq!(
        build(&f.base, &[0_u32; 65], Framing::default()),
        Err(Refusal::TokenizerTableTooLarge)
    );
}

#[test]
fn merge_refusals() {
    let f = fixture();
    let unused = f.vocab_size - 1;
    let h = f.id(b"h");
    let he = f.id(b"he");
    // No later merge reads the last one's result, so only the reused-result
    // check can refuse there (an early one is also refused by a later merge
    // that reads the result it no longer makes).
    let last = PAIRS.len() - 1;
    for (rank, field, id, want) in [
        // Unknown inputs: an unused id, a special, a later result, out of range.
        (0, 0, unused, Refusal::TokenizerVocabularyInvalid),
        (0, 4, 3, Refusal::TokenizerVocabularyInvalid),
        (0, 0, f.id(b"hello"), Refusal::TokenizerVocabularyInvalid),
        (0, 4, f.vocab_size, Refusal::TokenizerVocabularyInvalid),
        // A result that already exists: a base byte, an earlier result.
        (0, 8, h, Refusal::TokenizerVocabularyInvalid),
        (1, 8, he, Refusal::TokenizerVocabularyInvalid),
        (last, 8, h, Refusal::TokenizerVocabularyInvalid),
        (last, 8, f.id(b"hello"), Refusal::TokenizerVocabularyInvalid),
        (0, 8, f.vocab_size, Refusal::TokenizerVocabularyInvalid),
        // A result that is a special id.
        (0, 8, 0, Refusal::TokenizerSpecialInvalid),
        (3, 8, 15, Refusal::TokenizerSpecialInvalid),
    ] {
        let mut b = f.bytes.clone();
        set(&mut b, merge_at(rank) + field, id);
        assert_eq!(refusal(&b), want, "rank {rank} field {field} id {id}");
    }
    // The same pair twice, each with a new result.
    let mut merges = f.merges.clone();
    let first = merges[0];
    merges.push(Merge {
        result: unused,
        ..first
    });
    assert_eq!(
        canonical_encoder_bpe_bytes(GPT2, f.vocab_size, &f.base, &SPECIAL_IDS, &merges, FRAMING),
        Err(Refusal::TokenizerVocabularyInvalid)
    );
    merges.pop();
    merges.push(Merge {
        left: f.id(b"q"),
        right: f.id(b"q"),
        result: unused,
    });
    assert!(
        canonical_encoder_bpe_bytes(GPT2, f.vocab_size, &f.base, &SPECIAL_IDS, &merges, FRAMING)
            .is_ok()
    );
}

#[test]
fn builder_bounds_and_the_largest_table() {
    let f = fixture();
    let base = f.base;
    assert_eq!(
        canonical_encoder_bpe_bytes(
            GPT2,
            VOCABULARY as u32 + 1,
            &base,
            &[],
            &[],
            Framing::default()
        ),
        Err(Refusal::TokenizerTableTooLarge)
    );
    let too_many = vec![f.merges[0]; TOKENIZER_TABLE_MERGES as usize + 1];
    assert_eq!(
        canonical_encoder_bpe_bytes(
            GPT2,
            f.vocab_size,
            &base,
            &[],
            &too_many,
            Framing::default()
        ),
        Err(Refusal::TokenizerTableTooLarge)
    );
    // All 256 bytes and the maximum merge count fill VOCABULARY exactly.
    let mut all = [None; 256];
    for b in 0..=255_u8 {
        all[usize::from(b)] = Some(u32::from(b));
    }
    let mut merges = Vec::with_capacity(TOKENIZER_TABLE_MERGES as usize);
    let mut last = u32::from(b'a');
    for rank in 0..TOKENIZER_TABLE_MERGES {
        let result = 256 + rank;
        merges.push(Merge {
            left: last,
            right: u32::from(b'a'),
            result,
        });
        last = result;
    }
    let max = canonical_encoder_bpe_bytes(
        GPT2,
        VOCABULARY as u32,
        &all,
        &[],
        &merges,
        Framing::default(),
    )
    .unwrap();
    assert_eq!(
        max.len(),
        68 + 4 * 256 + 12 * TOKENIZER_TABLE_MERGES as usize
    );
    assert!(max.len() <= ARTIFACT_BYTES);
    let table = EncoderBpe::new(&max).unwrap();
    assert_eq!(table.merge_count(), TOKENIZER_TABLE_MERGES as usize);
    // (a,a) outranks every chain merge: "aaa" chains, "aaaa" pairs.
    assert_eq!(table.encode_ordinary("aaa").unwrap(), [257]);
    assert_eq!(table.encode_ordinary("aaaa").unwrap(), [256, 256]);
    assert_eq!(table.encode_ordinary(" aaaaa").unwrap(), [32, 256, 257]);
    let text = "a".repeat(INPUT_BYTES);
    let (ids, work) = table.encode_ordinary_counted(&text).unwrap();
    assert_eq!(ids, vec![256; INPUT_BYTES / 2]);
    assert!(work.steps <= Work::bound(text.len()));
    let mut over = max;
    set(&mut over, VOCAB, VOCABULARY as u32 + 1);
    assert_eq!(refusal(&over), Refusal::TokenizerTableTooLarge);
}

#[test]
fn the_largest_admitted_table_and_the_allocation_account() {
    // 64 specials, then 192 present bases, so that with 262,144 merges the
    // vocabulary is exactly VOCABULARY: 3,147,076 bytes, the largest layout.
    let specials = (0..SPECIALS as u32).collect::<Vec<_>>();
    let mut bases = [None; 256];
    for b in 0..192_u8 {
        bases[usize::from(b)] = Some(SPECIALS as u32 + u32::from(b));
    }
    let a = bases[usize::from(b'a')].unwrap();
    let mut merges = Vec::with_capacity(TOKENIZER_TABLE_MERGES as usize);
    let mut last = a;
    for rank in 0..TOKENIZER_TABLE_MERGES {
        let result = SPECIALS as u32 + 192 + rank;
        merges.push(Merge {
            left: last,
            right: a,
            result,
        });
        last = result;
    }
    let framing = Framing {
        cls: Some(0),
        sep: Some(SPECIALS as u32 - 1),
        pad: Some(0),
    };
    let largest =
        canonical_encoder_bpe_bytes(GPT2, VOCABULARY as u32, &bases, &specials, &merges, framing)
            .unwrap();
    assert_eq!(largest.len(), 3_147_076);
    assert_eq!(
        largest.len(),
        68 + 4 * 256 + 4 * SPECIALS + 12 * TOKENIZER_TABLE_MERGES as usize
    );
    let table = EncoderBpe::new(&largest).unwrap();
    assert_eq!(table.special_ids().len(), SPECIALS);
    assert_eq!(
        table.encode_ordinary("aaa").unwrap(),
        [SPECIALS as u32 + 193]
    );
    // U+00E9 is C3 A9: the lead byte is absent here, its continuation kept.
    assert_eq!(
        table.encode_ordinary("\u{e9}").unwrap(),
        [SPECIALS as u32 + 0xa9]
    );
    // The allocation account is that table plus admission's vectors at their
    // largest: 64 special ids, 262,144 ranked pairs of 16 bytes and 262,400
    // known flags.
    assert_eq!(
        encoder_bpe_table_allocation_bound(),
        largest.len() + 4 * SPECIALS + 16 * TOKENIZER_TABLE_MERGES as usize + VOCABULARY
    );
    assert_eq!(encoder_bpe_table_allocation_bound(), 7_604_036);
    assert!(encoder_bpe_table_allocation_bound() <= TABLE_RESERVATION_BYTES);
}
