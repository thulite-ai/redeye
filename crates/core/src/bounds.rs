//! Every bound Redeye holds, as a named constant.
//!
//! A bound is a limit past which input is refused by name, never cut,
//! truncated or read as a prefix. Each crate of the workspace reads its
//! bounds from here, so one figure is stated once. The top level holds the
//! policy, evaluation and annotation bounds; the submodules hold the
//! sanitizer's, the `appa-v2` profile's, the label lattice's, the pre-pass's,
//! the model contract's, the encoder runtime's and the tokenizers'.
//!
//! Compile-time assertions at the end of each module hold the relations
//! between figures that the code relies on.

/// Import: one policy file's bytes, refused before a byte is parsed.
pub const POLICY_SOURCE_BYTES_MAX: usize = 64 * 1024;
/// Import: tables and arrays nested in one policy file.
pub const POLICY_DEPTH_MAX: usize = 8;
/// Import: keys, tables and values one policy file holds, all counted.
pub const POLICY_NODES_MAX: usize = 2 * 1024;
/// Import: one string value, as written.
pub const POLICY_STRING_BYTES_MAX: usize = 2 * 1024;
/// Import: an annotator's `hint`, in characters, as `OpenAPPA` bounds it.
pub const HINT_CHARS_MAX: usize = 512;
/// A name: a trust rank, an effect, an attention mark, a reader, a
/// selector's argument, an annotator, a key.
pub const NAME_BYTES_MAX: usize = 128;
/// A canonical tool identity, `<family>/<namespace>/<tool>`.
pub const TOOL_ID_BYTES_MAX: usize = 256;
/// One selector pattern, as written.
pub const PATTERN_BYTES_MAX: usize = 256;
/// The ranks one trust chain declares.
pub const TRUST_RANKS_MAX: usize = 8;
/// The tool contracts one policy declares, the wildcard among them.
pub const CONTRACTS_MAX: usize = 256;
/// The argument selectors one contract names.
pub const SELECTORS_MAX: usize = 8;
/// The distinct effect names one policy uses, and the effects one
/// trajectory holds, completed and reserved together.
pub const EFFECTS_MAX: usize = 64;
/// The entries one list holds: an audience, the marks, the effects a
/// contract emits or requires.
pub const LIST_ENTRIES_MAX: usize = 16;
/// The literal readers one audience names.
pub const READERS_MAX: usize = 32;
/// The annotators one policy declares.
pub const ANNOTATORS_MAX: usize = 16;
/// The refusals one import report lists; past it the report says it
/// stopped counting.
pub const REFUSALS_MAX: usize = 32;
/// Evaluation: the top-level arguments one call carries.
pub const CALL_ARGUMENTS_MAX: usize = 32;
/// Evaluation: one string argument, or one element of a string array.
pub const ARGUMENT_BYTES_MAX: usize = 2 * 1024;
/// Evaluation: the elements of one string-array argument.
pub const ARGUMENT_VALUES_MAX: usize = 32;
/// Evaluation: the attention approvals one decision is offered.
pub const APPROVALS_MAX: usize = 16;
/// Evaluation: how deep a structured argument (an object or an array) is
/// read for its string leaves; the argument itself is at depth 1. Deeper,
/// it is incompletely inspected, and an outbound sink refuses the call.
pub const STRUCTURED_DEPTH_MAX: usize = 16;
/// Evaluation: the nodes (objects, arrays, keys and scalars) of one
/// structured argument read for its string leaves.
pub const STRUCTURED_NODES_MAX: usize = 1_024;
/// Evaluation: the string leaves (object keys and string values) of one
/// structured argument.
pub const STRUCTURED_LEAVES_MAX: usize = 512;
/// Evaluation: the bytes of one structured argument's string leaves
/// together.
pub const STRUCTURED_BYTES_MAX: usize = 64 * 1024;
/// Evaluation: one encoded approval subject, the occurrence an approval
/// binds.
pub const APPROVAL_SUBJECT_BYTES_MAX: usize = 4 * 1024;
/// One encoded policy IR.
pub const POLICY_IR_BYTES_MAX: usize = 256 * 1024;
/// `AnnotateV1`: the questions one request asks.
pub const ANNOTATE_QUESTIONS_MAX: usize = 8;
/// `AnnotateV1`: the alternatives one choice question offers.
pub const ANNOTATE_ALTERNATIVES_MAX: usize = 16;
/// `AnnotateV1`: the input tokens one request sends, all slices together.
/// Past it the request is refused as too large, never truncated.
pub const ANNOTATE_INPUT_TOKENS_MAX: u32 = 4 * 1024;
/// `AnnotateV1`: the input slices one request commits to.
pub const ANNOTATE_INPUT_SLICES_MAX: usize = 16;
/// `AnnotateV1`: one encoded request.
pub const ANNOTATE_REQUEST_BYTES_MAX: usize = 8 * 1024;
/// `AnnotateV1`: one encoded response, judged before it is parsed.
pub const ANNOTATE_RESPONSE_BYTES_MAX: usize = 64 * 1024;
/// `AnnotateV1`: a probability's fixed-point scale (parts per million).
pub const PROBABILITY_SCALE: u32 = 1_000_000;
/// `AnnotateV1`: how far a choice's probabilities may sum from one, in
/// parts per million, before it is refused as malformed.
pub const NORMALIZATION_TOLERANCE: u32 = 1_000;
/// One part of content an annotator reads at once, in bytes: the largest
/// span an X-Ray offset may point into.
pub const CONTENT_PART_BYTES_MAX: usize = 57_344;

const _: () = assert!(LIST_ENTRIES_MAX <= READERS_MAX);
const _: () = assert!(STRUCTURED_LEAVES_MAX <= STRUCTURED_NODES_MAX);
const _: () = assert!(NAME_BYTES_MAX <= POLICY_STRING_BYTES_MAX);
const _: () = assert!(TOOL_ID_BYTES_MAX <= POLICY_STRING_BYTES_MAX);
const _: () = assert!(PATTERN_BYTES_MAX <= POLICY_STRING_BYTES_MAX);
const _: () = assert!(NORMALIZATION_TOLERANCE < PROBABILITY_SCALE);
const _: () = assert!(CONTENT_PART_BYTES_MAX <= u32::MAX as usize);

/// The outbound DLP sanitizer's bounds (`OutboundDlpV1`).
pub mod sanitize {
    /// One web search query, in bytes. Every checked string of one call
    /// counts toward it together, so an array cannot carry more.
    pub const SEARCH_QUERY_BYTES_MAX: usize = 256;
    /// One fetched URL, in bytes, the same way.
    pub const FETCH_URL_BYTES_MAX: usize = 512;
    /// The shortest run of base64-like characters the entropy rule reads,
    /// and the window it judges: every window of this many bytes in a
    /// longer run is judged on its own, so padding before or after a
    /// secret cannot lower its entropy.
    pub const ENTROPY_RUN_BYTES_MIN: usize = 24;
    /// The entropy a window must reach to be refused, in thousandths of a
    /// bit per character: 3.8 bits.
    pub const ENTROPY_MILLIBITS_MIN: u64 = 3_800;
    /// The fractional bits of the sanitizer's fixed-point base-2 logarithm.
    pub const LOG2_FRACTION_BITS: u32 = 16;
    /// The letter-to-digit and digit-to-letter changes that make a window
    /// with digits look random rather than like a word.
    pub const ENTROPY_RUN_SWITCHES_MIN: usize = 3;
    /// What one change between lower case, upper case and digit adds to a
    /// both-cases window's score.
    pub const ENTROPY_RUN_CHANGE_WEIGHT: usize = 3;
    /// The shortest run of lower-case letters holding a vowel that counts
    /// as a word; each of its letters takes one from the score.
    pub const ENTROPY_RUN_WORD_LETTERS_MIN: usize = 4;
    /// The score a both-cases window must reach to look random: three for
    /// each change, less one for each letter of a word. English
    /// identifiers and documentation paths (`WebGL2RenderingContext`,
    /// `AmazonS3/latest/API`) stay under it; a random token does not.
    pub const ENTROPY_RUN_SCORE_MIN: usize = 24;
    /// The fewest hex digits in one run (single `-` or `:` between digits
    /// allowed) the hex rule refuses: a 128-bit value, a UUID, a git object
    /// id.
    pub const HEX_RUN_DIGITS_MIN: usize = 32;
    /// The shortest body after a known credential prefix (`ghp_`, `sk-`,
    /// `AKIA`, ...) that the prefix rule refuses.
    pub const SECRET_BODY_BYTES_MIN: usize = 16;
    /// The shortest credential after `Bearer ` or `Basic ` that is refused.
    pub const AUTH_SCHEME_TOKEN_BYTES_MIN: usize = 8;
    /// The argument names one sanitizer clause checks.
    pub const CHECKED_ARGUMENTS_MAX: usize = super::SELECTORS_MAX;

    const _: () = assert!(SEARCH_QUERY_BYTES_MAX < FETCH_URL_BYTES_MAX);
    const _: () = assert!(FETCH_URL_BYTES_MAX <= super::ARGUMENT_BYTES_MAX);
    const _: () = assert!(ENTROPY_RUN_BYTES_MIN <= SEARCH_QUERY_BYTES_MAX);
    const _: () = assert!(ENTROPY_RUN_WORD_LETTERS_MIN < ENTROPY_RUN_BYTES_MIN);
    // A window's score is at most its changes times the weight, so the
    // floor can be reached.
    const _: () =
        assert!(ENTROPY_RUN_SCORE_MIN < (ENTROPY_RUN_BYTES_MIN - 1) * ENTROPY_RUN_CHANGE_WEIGHT);
    const _: () = assert!(HEX_RUN_DIGITS_MIN <= SEARCH_QUERY_BYTES_MAX);
    const _: () = assert!(SECRET_BODY_BYTES_MIN <= SEARCH_QUERY_BYTES_MAX);
    // A run's entropy sum, a run's length times its logarithm times a
    // thousand, fits u64 with room to spare.
    const _: () = assert!(LOG2_FRACTION_BITS <= 24);
}

/// The `appa-v2` profile's sanitizer clause bounds.
pub mod appa_v2 {
    /// The most sanitized outbound calls one clause may allow in one turn
    /// (`max_calls_per_turn`): a hard ceiling, so a covert channel through
    /// a clean-looking query or URL carries at most this many calls of at
    /// most 256 or 512 bytes each per turn.
    pub const SANITIZER_CALLS_PER_TURN_MAX: u16 = 8;
    /// The most audience entries a clause's `from_audience` lists.
    pub const SANITIZER_FROM_AUDIENCE_MAX: usize = 8;

    const _: () = assert!(SANITIZER_CALLS_PER_TURN_MAX >= 1);
    const _: () = assert!(SANITIZER_FROM_AUDIENCE_MAX >= 1);
    const _: () = assert!(SANITIZER_FROM_AUDIENCE_MAX <= super::LIST_ENTRIES_MAX);
}

/// The label lattice's bounds.
pub mod labels {
    /// Parent roots one provenance node hashes. A wider join is taken in
    /// stages of this many, never refused and never truncated, so this
    /// bounds a node and not a join. The figure is in those stages' roots,
    /// so moving it changes every stored root of a wider join.
    pub const PROVENANCE_PARENTS: u32 = 64;
    /// Backends and destinations one disclosure set may name. Joining
    /// intersects these sets, so the bound is on the widest label rather
    /// than on the result.
    pub const DISCLOSURE_TARGETS: u32 = 64;
}

/// The `DecodeV5` pre-pass's bounds.
pub mod prepass {
    /// The most bytes of the `\n[DECODED]\n` footer `DecodeV5` appends: its
    /// 11-byte head, 7 line feeds between 8 views, the 2,048-byte view
    /// budget and one 768-byte view of overrun.
    pub const FOOTER_BYTES_MAX: usize = 2_834;
    /// The most decoded views across a task and its content together (8
    /// each).
    pub const VIEWS_MAX: u8 = 16;
}

/// The annotator model contract's bounds: question sets, windows, cards.
pub mod model {
    /// The questions one question set holds.
    pub const QUESTIONS_MAX: usize = 32;
    /// One alternative's description, in bytes.
    pub const DESCRIPTION_BYTES_MAX: usize = 512;
    /// One encoded question set.
    pub const QUESTION_SET_BYTES_MAX: usize = 64 * 1024;
    /// The windows one content is read in. Past it the content is refused,
    /// never cut.
    pub const WINDOWS_MAX: usize = 64;
    /// The question sets one model's description names: the sets it was
    /// trained to answer.
    pub const MODEL_QUESTION_SETS_MAX: usize = 8;
    /// One encoded model card, in bytes. A longer one is refused by name
    /// before any of it is read, and never cut.
    pub const MODEL_CARD_BYTES_MAX: usize = 8 * 1024;
    /// The fewest bytes of a model card's short name.
    pub const MODEL_NAME_BYTES_MIN: usize = 3;
    /// The most bytes of a model card's short name: lowercase letters,
    /// digits and `-`, and one `.` between two digits, so it holds a
    /// model's name and not a path, a dotted host's name or an address.
    pub const MODEL_NAME_BYTES_MAX: usize = 32;
    /// The files a backbone's weights are split across in one version 2
    /// model description, each named by its content digest. Past it a
    /// description is refused by name, never cut.
    pub const MODEL_WEIGHT_SHARDS_MAX: usize = 16;

    const _: () = assert!(MODEL_NAME_BYTES_MIN >= 1);
    const _: () = assert!(MODEL_NAME_BYTES_MIN <= MODEL_NAME_BYTES_MAX);
    const _: () = assert!(MODEL_NAME_BYTES_MAX <= super::NAME_BYTES_MAX);
    const _: () = assert!(MODEL_QUESTION_SETS_MAX >= 1);
    const _: () = assert!(MODEL_QUESTION_SETS_MAX * QUESTIONS_MAX <= u16::MAX as usize);
    const _: () = assert!(MODEL_CARD_BYTES_MAX <= u16::MAX as usize);
    const _: () = assert!(MODEL_WEIGHT_SHARDS_MAX >= 1);
    const _: () = assert!(MODEL_WEIGHT_SHARDS_MAX <= u16::MAX as usize);
}

/// The encoder runtime's bounds: checkpoints, sequences, heads, Q8.
pub mod encoder {
    /// One checkpoint file's JSON header, in bytes. A longer declared header
    /// is refused before a byte of it is read.
    pub const SAFETENSORS_HEADER_BYTES_MAX: usize = 4 * 1024 * 1024;
    /// The files one checkpoint may be split across; the same figure as
    /// [`super::model::MODEL_WEIGHT_SHARDS_MAX`].
    pub const SAFETENSORS_SHARDS_MAX: usize = 16;
    /// The tensors one checkpoint may name across all its files.
    pub const SAFETENSORS_TENSORS_MAX: usize = 16_384;
    /// The deepest nesting of arrays and objects a header may hold (the top
    /// object is depth one).
    pub const SAFETENSORS_JSON_DEPTH_MAX: usize = 8;
    /// The dimensions one tensor's shape may name.
    pub const SAFETENSORS_RANK_MAX: usize = 8;
    /// One tensor name, in bytes after its escapes are read.
    pub const SAFETENSORS_NAME_BYTES_MAX: usize = 512;
    /// Positions one encoder pass may read. Past it the sequence is refused
    /// whole, never cut.
    pub const ENCODER_SEQ_MAX: usize = 2_048;
    /// The largest local attention radius a layer may declare: a radius `r`
    /// reads every position `j` with `|i - j| <= r`, at most `2r + 1` of
    /// them. Past `ENCODER_SEQ_MAX` a radius already reads the whole
    /// sequence, so this bound only holds the declared figure.
    pub const ENCODER_WINDOW_MAX: usize = 2 * ENCODER_SEQ_MAX;
    /// Columns of one exact Q8 matrix: the longest `i32` dot product the
    /// profile `q8-i32-sequential-v1` admits. At `|v| <= 127` its sum is at
    /// most `65_536 * 127 * 127`, below `i32::MAX`.
    pub const Q8_COLS_MAX: usize = 65_536;
    /// The named heads one multi-head classifier may hold.
    pub const ENCODER_HEADS_MAX: usize = 64;
    /// The outputs one classifier head may give.
    pub const ENCODER_HEAD_OUTPUTS_MAX: usize = 256;
    /// The cached options one scene may be scored against.
    pub const ENCODER_OPTIONS_MAX: usize = 256;

    const _: () = assert!(SAFETENSORS_HEADER_BYTES_MAX >= 8);
    const _: () = assert!(SAFETENSORS_SHARDS_MAX == super::model::MODEL_WEIGHT_SHARDS_MAX);
    const _: () = assert!(SAFETENSORS_JSON_DEPTH_MAX >= 3);
    const _: () = assert!(SAFETENSORS_RANK_MAX >= 2);
    const _: () = assert!(ENCODER_SEQ_MAX <= super::runtime::MAX_POSITIONS);
    const _: () = assert!(ENCODER_WINDOW_MAX >= 1);
    const _: () = assert!(Q8_COLS_MAX <= super::runtime::MAX_DIMENSION);
    const _: () = assert!(Q8_COLS_MAX * 128 * 128 <= i32::MAX as usize);
    const _: () = assert!(ENCODER_OPTIONS_MAX <= super::runtime::MAX_POSITIONS);
}

/// The numeric runtime's bounds: dimensions, layers, positions and the
/// certified primitives.
pub mod runtime {
    /// Fixed even Simpson panels in the head GELU reference.
    pub const HEAD_GELU_PANELS: usize = 128;
    /// Positions one request may occupy. Past it the request is refused
    /// whole, before any computation; it is never truncated, split or read
    /// as a prefix.
    pub const MAX_POSITIONS: usize = 4_096;
    /// Layer entries a model configuration may name. Past it the
    /// configuration is refused.
    pub const MAX_LAYERS: usize = 64;
    /// Any one dimension a configuration may declare: hidden width, MLP
    /// width, vocabulary, and any heads-times-head-size product. Past it the
    /// configuration is refused.
    pub const MAX_DIMENSION: usize = 262_144;
    /// The binary logarithm of the largest |x| sin and cos reduce: past
    /// 2^16 they refuse rather than lose precision.
    pub const TRIG_DOMAIN_LOG2: u32 = 16;
}

/// The tokenizers' bounds.
pub mod tokenizer {
    /// Whole UTF-8 input admission, the per-call input ceiling of every
    /// scan: 256 KiB. A longer input is refused whole; a prefix is never
    /// tokenized or pre-passed.
    pub const INPUT_BYTES: usize = 256 * 1024;
    /// Canonical borrowed tokenizer artifact ceiling: 16 MiB.
    pub const ARTIFACT_BYTES: usize = 16 * 1024 * 1024;
    /// Table plus indexes reservation, including the borrowed artifact.
    pub const TABLE_RESERVATION_BYTES: usize = 32 * 1024 * 1024;
    /// Merges one byte-pair tokenizer table may carry; beyond it the
    /// artifact is refused, not truncated.
    pub const TOKENIZER_TABLE_MERGES: u32 = 262_144;
    /// Byte tokens and at most one result per merge.
    pub const VOCABULARY: usize = 256 + TOKENIZER_TABLE_MERGES as usize;
    /// Maximum number of special literals.
    pub const SPECIALS: usize = 64;
    /// Maximum decoded raw bytes (replacement expansion is at most
    /// threefold).
    pub const DECODE_BYTES: usize = 1024 * 1024;
    /// Upper bound per input byte on all counted primitive encoding steps.
    pub const STEPS_PER_BYTE: u64 = 8192;
    /// SentencePiece-style (`NATSPM01`) token ids.
    pub const ENCODER_SPM_TABLE_VOCAB: usize = 262_144;
    /// SentencePiece-style (`NATSPM01`) ranked merges.
    pub const ENCODER_SPM_TABLE_MERGES: usize = 655_360;
    /// SentencePiece-style (`NATSPM01`) single-scalar vocabulary entries.
    pub const ENCODER_SPM_SINGLE_CHARS: usize = 32_768;
    /// SentencePiece-style (`NATSPM01`) non-special added literals.
    pub const ENCODER_SPM_ADDED_TOKENS: usize = 512;
    /// UTF-8 bytes of one SentencePiece-style (`NATSPM01`) added literal.
    pub const ENCODER_SPM_ADDED_TOKEN_BYTES: usize = 256;

    const _: () = assert!(ARTIFACT_BYTES < TABLE_RESERVATION_BYTES);
    const _: () = assert!(INPUT_BYTES <= u32::MAX as usize);
}
