//! BLAKE3-256, the hash every Redeye content digest is built on.
//!
//! This is the portable reference construction: no SIMD, no assembly, no
//! `unsafe`, and no dependencies. There is no key, no nonce, no
//! secret-dependent branch, and no padding scheme to get subtly wrong: the
//! whole construction is `u32` addition, XOR, and rotation over a fixed
//! schedule. What remains is transcription risk, and transcription risk is
//! answered by vectors: `tests/hash.rs` checks this against the BLAKE3 team's
//! published test vectors across every block, chunk and subtree boundary.
//!
//! # What is implemented
//!
//! Unkeyed hashing with 32-byte output, which is all Redeye uses. Keyed
//! BLAKE3, derive-key and extendable output are not here.
//!
//! # Structure
//!
//! Input is split into 1 KiB chunks. Each chunk is compressed 64 bytes at a
//! time into a chaining value, and the chunk chaining values form a binary
//! merge tree. The `cv_stack` holds the left-hand subtree roots that are
//! waiting for a right-hand sibling; a chunk count with `n` trailing zero bits
//! means `n` subtrees just became complete, which is why the merge loop is a
//! `while` on the low bit rather than anything cleverer.

/// Read a `u32` from the first four bytes of `source`, little-endian.
fn u32_from_le(source: &[u8]) -> u32 {
    let mut buffer = [0_u8; 4];
    if let Some(bytes) = source.get(..4) {
        buffer.copy_from_slice(bytes);
    }
    u32::from_le_bytes(buffer)
}

/// Output length in bytes. Redeye uses only this width.
pub const OUT_LEN: usize = 32;
/// Compression block length in bytes.
const BLOCK_LEN: usize = 64;

/// The same length as it appears in the compression state's `block_len` word.
/// Stated twice rather than cast, because a cast is a claim the reader has to
/// check and a constant is one the compiler does.
const BLOCK_LEN_WORD: u32 = 64;

/// Chunk length in bytes.
const CHUNK_LEN: usize = 1024; // BLAKE3's chunk length, from the hash specification

/// This block begins a chunk.
const CHUNK_START: u32 = 1 << 0;
/// This block ends a chunk.
const CHUNK_END: u32 = 1 << 1;
/// This compression merges two child chaining values.
const PARENT: u32 = 1 << 2;
/// This compression produces the root output.
const ROOT: u32 = 1 << 3;

/// The initialisation vector: the first 32 bits of the fractional parts of the
/// square roots of the first eight primes. The same constants SHA-256 uses.
pub(crate) const IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

/// The message word permutation applied between rounds, from which
/// [`SCHEDULE`] is built.
pub(crate) const MSG_PERMUTATION: [usize; 16] =
    [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

/// The tree can never be deeper than this: 2^54 chunks is 2^64 bytes, which is
/// more input than a `u64` length can describe.
const MAX_DEPTH: usize = 54;

/// The quarter-round.
///
/// Written as a value function rather than an in-place one on indices, so that
/// every array access in [`round`] is a constant.
const fn g(
    mut a: u32,
    mut b: u32,
    mut c: u32,
    mut d: u32,
    mx: u32,
    my: u32,
) -> (u32, u32, u32, u32) {
    a = a.wrapping_add(b).wrapping_add(mx);
    d = (d ^ a).rotate_right(16);
    c = c.wrapping_add(d);
    b = (b ^ c).rotate_right(12);
    a = a.wrapping_add(b).wrapping_add(my);
    d = (d ^ a).rotate_right(8);
    c = c.wrapping_add(d);
    b = (b ^ c).rotate_right(7);
    (a, b, c, d)
}

/// The word order of each of the seven rounds: round `r` reads message word
/// `SCHEDULE[r][i]` where round zero reads word `i`, which is
/// [`MSG_PERMUTATION`] applied `r` times (the BLAKE3 specification, 2.2). Built at
/// compile time, so no round reorders the block at run time.
#[expect(
    clippy::indexing_slicing,
    reason = "a const table built at indices below 16 and 7"
)]
const SCHEDULE: [[usize; 16]; 7] = {
    let mut schedule = [[0_usize; 16]; 7];
    let mut word = 0;
    while word < 16 {
        schedule[0][word] = word;
        word += 1;
    }
    let mut round = 1;
    while round < 7 {
        let mut word = 0;
        while word < 16 {
            schedule[round][word] = schedule[round - 1][MSG_PERMUTATION[word]];
            word += 1;
        }
        round += 1;
    }
    schedule
};

// Every row of the schedule names each of the sixteen words exactly once, so
// every index `round` reads is below sixteen; row one is the permutation.
#[expect(
    clippy::indexing_slicing,
    reason = "a compile-time check at indices below 16 and 7"
)]
const _: () = {
    let mut round = 0;
    while round < 7 {
        let mut seen = 0_u32;
        let mut word = 0;
        while word < 16 {
            assert!(SCHEDULE[round][word] < 16);
            seen |= 1 << SCHEDULE[round][word];
            word += 1;
        }
        assert!(seen == 0xffff);
        round += 1;
    }
    let mut word = 0;
    while word < 16 {
        assert!(SCHEDULE[1][word] == MSG_PERMUTATION[word]);
        word += 1;
    }
};

/// Round `R`: four column quarter-rounds, then four diagonal ones, over the
/// message words in round `R`'s order. `R` is a constant at every call, so
/// each word read is a constant index into `m`.
#[expect(
    clippy::indexing_slicing,
    reason = "R is below seven at each of compress's seven calls and every schedule entry is \
              below sixteen, both checked at compile time"
)]
fn round<const R: usize>(state: &mut [u32; 16], m: &[u32; 16]) {
    let s = SCHEDULE[R];
    (state[0], state[4], state[8], state[12]) =
        g(state[0], state[4], state[8], state[12], m[s[0]], m[s[1]]);
    (state[1], state[5], state[9], state[13]) =
        g(state[1], state[5], state[9], state[13], m[s[2]], m[s[3]]);
    (state[2], state[6], state[10], state[14]) =
        g(state[2], state[6], state[10], state[14], m[s[4]], m[s[5]]);
    (state[3], state[7], state[11], state[15]) =
        g(state[3], state[7], state[11], state[15], m[s[6]], m[s[7]]);

    (state[0], state[5], state[10], state[15]) =
        g(state[0], state[5], state[10], state[15], m[s[8]], m[s[9]]);
    (state[1], state[6], state[11], state[12]) =
        g(state[1], state[6], state[11], state[12], m[s[10]], m[s[11]]);
    (state[2], state[7], state[8], state[13]) =
        g(state[2], state[7], state[8], state[13], m[s[12]], m[s[13]]);
    (state[3], state[4], state[9], state[14]) =
        g(state[3], state[4], state[9], state[14], m[s[14]], m[s[15]]);
}

/// The compression function: seven rounds over a 16-word state.
fn compress(
    chaining_value: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let [c0, c1, c2, c3, c4, c5, c6, c7] = counter.to_le_bytes();
    let counter_low = u32::from_le_bytes([c0, c1, c2, c3]);
    let counter_high = u32::from_le_bytes([c4, c5, c6, c7]);

    let mut state: [u32; 16] = [
        chaining_value[0],
        chaining_value[1],
        chaining_value[2],
        chaining_value[3],
        chaining_value[4],
        chaining_value[5],
        chaining_value[6],
        chaining_value[7],
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        counter_low,
        counter_high,
        block_len,
        flags,
    ];

    round::<0>(&mut state, block_words);
    round::<1>(&mut state, block_words);
    round::<2>(&mut state, block_words);
    round::<3>(&mut state, block_words);
    round::<4>(&mut state, block_words);
    round::<5>(&mut state, block_words);
    round::<6>(&mut state, block_words);

    // Feed-forward: the low half folds in the high half, and the high half
    // folds in the input chaining value. Split rather than indexed, so the two
    // halves are named and no offset arithmetic appears.
    let (low, high) = state.split_at_mut(8);
    for ((low_word, high_word), input_word) in low
        .iter_mut()
        .zip(high.iter_mut())
        .zip(chaining_value.iter())
    {
        *low_word ^= *high_word;
        *high_word ^= *input_word;
    }
    state
}

/// The first eight words of a compression result: a chaining value.
const fn first_eight(words: &[u32; 16]) -> [u32; 8] {
    [
        words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7],
    ]
}

/// A 64-byte block as sixteen little-endian words.
fn block_words(block: &[u8; BLOCK_LEN]) -> [u32; 16] {
    let mut words = [0_u32; 16];
    for (word, source) in words.iter_mut().zip(block.as_chunks::<4>().0) {
        *word = u32_from_le(source);
    }
    words
}

/// A compression that has not been finalised yet.
///
/// The distinction matters: the same node is compressed differently depending
/// on whether it turns out to be the root. Keeping the inputs and deciding
/// later is what lets a chunk be both an interior node and, if the input ends
/// there, the root.
#[derive(Clone, Copy, Debug)]
struct Output {
    input_chaining_value: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl Output {
    fn chaining_value(&self) -> [u32; 8] {
        first_eight(&compress(
            &self.input_chaining_value,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        ))
    }

    fn root_bytes(&self) -> [u8; OUT_LEN] {
        let words = compress(
            &self.input_chaining_value,
            &self.block_words,
            0,
            self.block_len,
            self.flags | ROOT,
        );
        let mut out = [0_u8; OUT_LEN];
        for (chunk, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(words.iter()) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        out
    }
}

/// One 1 KiB chunk, part-filled.
#[derive(Clone, Copy, Debug)]
struct ChunkState {
    chaining_value: [u32; 8],
    chunk_counter: u64,
    block: [u8; BLOCK_LEN],
    block_len: u32,
    blocks_compressed: u32,
}

impl ChunkState {
    const fn new(chunk_counter: u64) -> ChunkState {
        ChunkState {
            chaining_value: IV,
            chunk_counter,
            block: [0; BLOCK_LEN],
            block_len: 0,
            blocks_compressed: 0,
        }
    }

    fn len(&self) -> usize {
        BLOCK_LEN
            .saturating_mul(self.blocks_compressed as usize)
            .saturating_add(self.block_len as usize)
    }

    const fn start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 {
            CHUNK_START
        } else {
            0
        }
    }

    /// Compress a block, which is not this chunk's last, into the chaining
    /// value.
    fn compress_block(&mut self, words: &[u32; 16]) {
        self.chaining_value = first_eight(&compress(
            &self.chaining_value,
            words,
            self.chunk_counter,
            BLOCK_LEN_WORD,
            self.start_flag(),
        ));
        self.blocks_compressed = self.blocks_compressed.saturating_add(1);
    }

    /// Add `input`, no more than the chunk has room for.
    ///
    /// A block is compressed only once a byte after it has arrived, because
    /// the chunk's last block is compressed differently (`CHUNK_END`, and
    /// `ROOT` if it is the whole input's): so the input's last block, whole
    /// or not, always stays in `block`. Whole blocks before it are compressed
    /// straight from `input`, never copied into `block` first. An empty
    /// `block` is all zeros, which `output` relies on to pad a short one.
    fn update(&mut self, mut input: &[u8]) {
        if self.block_len != 0 {
            let filled = self.block_len as usize;
            let take = BLOCK_LEN.saturating_sub(filled).min(input.len());
            let end = filled.saturating_add(take);
            let (head, rest) = input.split_at_checked(take).unwrap_or((input, &[]));
            if let Some(destination) = self.block.get_mut(filled..end) {
                destination.copy_from_slice(head);
            }
            self.block_len = u32::try_from(end).unwrap_or(BLOCK_LEN_WORD);
            input = rest;
            if input.is_empty() {
                return;
            }
            // Full, and a byte follows it: not the chunk's last block.
            self.compress_block(&block_words(&self.block));
            self.block = [0; BLOCK_LEN];
        }
        while let Some((block, rest)) = input.split_first_chunk::<BLOCK_LEN>()
            && !rest.is_empty()
        {
            self.compress_block(&block_words(block));
            input = rest;
        }
        // At most one block is left, into the empty buffer.
        if let Some(destination) = self.block.get_mut(..input.len()) {
            destination.copy_from_slice(input);
        }
        self.block_len = u32::try_from(input.len()).unwrap_or(BLOCK_LEN_WORD);
    }

    fn output(&self) -> Output {
        Output {
            input_chaining_value: self.chaining_value,
            block_words: block_words(&self.block),
            counter: self.chunk_counter,
            block_len: self.block_len,
            flags: self.start_flag() | CHUNK_END,
        }
    }
}

/// Merge two child chaining values into a parent node.
fn parent_output(left: [u32; 8], right: [u32; 8]) -> Output {
    let mut words = [0_u32; 16];
    for (slot, value) in words.iter_mut().zip(left.iter().chain(right.iter())) {
        *slot = *value;
    }
    Output {
        input_chaining_value: IV,
        block_words: words,
        counter: 0,
        block_len: BLOCK_LEN_WORD,
        flags: PARENT,
    }
}

/// An incremental BLAKE3-256 hash.
///
/// ```
/// use redeye_core::hash::blake3::Hasher;
///
/// let mut hasher = Hasher::new();
/// hasher.update(b"red");
/// hasher.update(b"eye");
/// assert_eq!(hasher.finalize(), Hasher::hash(b"redeye"));
/// ```
///
/// Not `Copy`, so a second state is always an explicit clone. `Debug` names
/// the type and none of its bytes: the buffered block and the chaining values
/// are the input's.
#[derive(Clone)]
pub struct Hasher {
    chunk_state: ChunkState,
    /// Left-hand subtree roots waiting for a right-hand sibling.
    cv_stack: [[u32; 8]; MAX_DEPTH],
    cv_stack_len: usize,
}

impl core::fmt::Debug for Hasher {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.debug_struct("Hasher").finish_non_exhaustive()
    }
}

impl Hasher {
    /// A fresh hasher.
    #[must_use]
    pub const fn new() -> Hasher {
        Hasher {
            chunk_state: ChunkState::new(0),
            cv_stack: [[0; 8]; MAX_DEPTH],
            cv_stack_len: 0,
        }
    }

    /// Hash `input` in one call.
    #[must_use]
    pub fn hash(input: &[u8]) -> [u8; OUT_LEN] {
        let mut hasher = Hasher::new();
        hasher.update(input);
        hasher.finalize()
    }

    fn push(&mut self, chaining_value: [u32; 8]) {
        if let Some(slot) = self.cv_stack.get_mut(self.cv_stack_len) {
            *slot = chaining_value;
            self.cv_stack_len = self.cv_stack_len.saturating_add(1);
        }
    }

    fn pop(&mut self) -> [u32; 8] {
        self.cv_stack_len = self.cv_stack_len.saturating_sub(1);
        self.cv_stack.get(self.cv_stack_len).copied().unwrap_or(IV)
    }

    /// Merge a finished chunk into the tree.
    ///
    /// `total_chunks` trailing zero bits is exactly how many subtrees the new
    /// chunk just completed, so the merge loop runs once per completed subtree
    /// and no bookkeeping of depths is needed.
    fn add_chunk(&mut self, chaining_value: [u32; 8], total_chunks: u64) {
        let mut merged = chaining_value;
        let mut remaining = total_chunks;
        while remaining & 1 == 0 {
            let left = self.pop();
            merged = parent_output(left, merged).chaining_value();
            remaining >>= 1;
        }
        self.push(merged);
    }

    /// Merge the full chunk into the tree and start the next one: only
    /// once input follows it, since the input's last chunk may be the root.
    fn finish_chunk(&mut self) {
        let chaining_value = self.chunk_state.output().chaining_value();
        let total_chunks = self.chunk_state.chunk_counter.saturating_add(1);
        self.add_chunk(chaining_value, total_chunks);
        self.chunk_state = ChunkState::new(total_chunks);
    }

    /// Add more input.
    ///
    /// A chunk is finished only once a byte after it has arrived, for the
    /// reason `ChunkState::update` keeps its last block: the input's last
    /// chunk may be the root.
    pub fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.chunk_state.len() == CHUNK_LEN {
                self.finish_chunk();
            }
            let room = CHUNK_LEN.saturating_sub(self.chunk_state.len());
            let (piece, rest) = input.split_at_checked(room).unwrap_or((input, &[]));
            self.chunk_state.update(piece);
            input = rest;
        }
    }

    /// Finish, producing the 32-byte digest.
    ///
    /// The hasher is left untouched, so a caller may keep adding input and
    /// finalize again.
    #[must_use]
    pub fn finalize(&self) -> [u8; OUT_LEN] {
        let mut output = self.chunk_state.output();
        let mut remaining = self.cv_stack_len;
        while remaining > 0 {
            remaining = remaining.saturating_sub(1);
            let left = self.cv_stack.get(remaining).copied().unwrap_or(IV);
            output = parent_output(left, output.chaining_value());
        }
        output.root_bytes()
    }
}

impl Default for Hasher {
    fn default() -> Hasher {
        Hasher::new()
    }
}

// The tree stack must be deep enough for any input a u64 length can describe.
// 2^54 chunks of 1 KiB is 2^64 bytes, so 54 levels is the exact bound rather
// than a comfortable guess.
const _: () = assert!(MAX_DEPTH == 54);
const _: () = assert!(CHUNK_LEN == 1024);
const _: () = assert!(BLOCK_LEN == 64);
const _: () = assert!(BLOCK_LEN_WORD == 64);
