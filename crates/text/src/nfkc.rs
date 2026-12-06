//! Unicode 16.0.0 NFKC (UAX #15) over the generated tables in `nfkc_data.rs`
//!, and `NATSPM01`'s normalizer around it. Hangul syllables are
//! decomposed and composed by arithmetic; every other scalar's full NFKD, its
//! nonzero combining class and the primary composites come from the tables.
//! Decomposition, the stable canonical ordering of each run of non-starters
//! and the composition of each starter with what it is not blocked from are
//! the three passes, counted as [`Work`].
//!
//! The `NATSPM01` normalizer is `horizon-small`'s 193 steps, in their order:
//! the 190 tag folds (`U+E0020..=U+E007E` minus `0xE0000` and
//! `U+E0110..=U+E016E` minus `0xE00F0`, to printable ASCII), NFKC, the strip
//! (the soft hyphen `U+00AD`, `U+180E`, `U+200B..=U+200F`,
//! `U+202A..=U+202E`, `U+2060..=U+2064`, `U+2066..=U+2069`, `U+FEFF`,
//! `U+FE00..=U+FE0F`, `U+E0000..=U+E007F`, `U+E0100..=U+E01EF`, `U+0305`,
//! `U+0331..=U+0338` and `U+20D0..=U+20FF`), then `' '` to `'▁'`. NFKC runs
//! after the fold and before the strip, so a folded letter composes with the
//! mark after it and an overlay mark a decomposition made is still removed.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::cast_possible_truncation,
    reason = "table indexes come from binary searches over the generated tables; Hangul arithmetic stays inside its ranges; counts fit u32 under INPUT_BYTES"
)]
use crate::{Refusal, Work, nfkc_data as data};
use alloc::{string::String, vec::Vec};
use core::cmp::Ordering;
use redeye_core::bounds::tokenizer::INPUT_BYTES;

const S_BASE: u32 = 0xAC00;
const L_BASE: u32 = 0x1100;
const V_BASE: u32 = 0x1161;
const T_BASE: u32 = 0x11A7;
const L_COUNT: u32 = 19;
const V_COUNT: u32 = 21;
const T_COUNT: u32 = 28;
const N_COUNT: u32 = V_COUNT * T_COUNT;
const S_COUNT: u32 = L_COUNT * N_COUNT;
/// `'▁'`, which `NATSPM01` writes for every space.
pub(crate) const METASPACE: char = '\u{2581}';

/// One decomposed scalar, its combining class and its place before ordering.
#[derive(Clone, Copy)]
struct Scalar {
    point: u32,
    order: u32,
    class: u8,
}

/// Reusable decomposition scratch; one per encode call.
#[derive(Default)]
pub(crate) struct Normalizer {
    scalars: Vec<Scalar>,
}

fn search(table: &[u32], point: u32, work: &mut Work) -> Result<usize, usize> {
    table.binary_search_by(|p| {
        work.tick();
        p.cmp(&point)
    })
}

fn class(point: u32, work: &mut Work) -> u8 {
    search(data::CCC_POINTS, point, work).map_or(0, |i| data::CCC_CLASSES[i])
}

fn decomposition(point: u32, work: &mut Work) -> Option<&'static [u32]> {
    let i = search(data::DECOMPOSED_POINTS, point, work).ok()?;
    let start = i.checked_sub(1).map_or(0, |p| data::DECOMPOSED_ENDS[p]);
    data::DECOMPOSITIONS.get(usize::from(start)..usize::from(data::DECOMPOSED_ENDS[i]))
}

const fn hangul(point: u32) -> bool {
    point >= S_BASE && point < S_BASE + S_COUNT
}

/// The primary composite of `first` and `second`, if any.
fn compose(first: u32, second: u32, work: &mut Work) -> Option<u32> {
    work.tick();
    if (L_BASE..L_BASE + L_COUNT).contains(&first) && (V_BASE..V_BASE + V_COUNT).contains(&second) {
        return Some(S_BASE + ((first - L_BASE) * V_COUNT + (second - V_BASE)) * T_COUNT);
    }
    if hangul(first)
        && (first - S_BASE).is_multiple_of(T_COUNT)
        && (T_BASE + 1..T_BASE + T_COUNT).contains(&second)
    {
        return Some(first + (second - T_BASE));
    }
    let (mut low, mut high) = (0, data::COMPOSE_FIRST.len());
    while low < high {
        work.tick();
        let middle = low + (high - low) / 2;
        match (data::COMPOSE_FIRST[middle], data::COMPOSE_SECOND[middle]).cmp(&(first, second)) {
            Ordering::Less => low = middle + 1,
            Ordering::Greater => high = middle,
            Ordering::Equal => return Some(data::COMPOSE_RESULT[middle]),
        }
    }
    None
}

/// Visit the full NFKD of one scalar, in order.
fn decompose(point: u32, work: &mut Work, mut visit: impl FnMut(u32)) {
    if hangul(point) {
        let s = point - S_BASE;
        visit(L_BASE + s / N_COUNT);
        visit(V_BASE + (s % N_COUNT) / T_COUNT);
        if !s.is_multiple_of(T_COUNT) {
            visit(T_BASE + s % T_COUNT);
        }
    } else if let Some(sequence) = decomposition(point, work) {
        sequence.iter().copied().for_each(visit);
    } else {
        visit(point);
    }
}

/// The 190 tag folds: printable ASCII for a tag or a mirrored tag.
const fn fold(point: u32) -> u32 {
    match point {
        0xE0020..=0xE007E => point - 0xE0000,
        0xE0110..=0xE016E => point - 0xE00F0,
        _ => point,
    }
}

/// The strip step's set, removed after NFKC.
const fn stripped(point: u32) -> bool {
    matches!(
        point,
        0x00AD
            | 0x0305
            | 0x0331..=0x0338
            | 0x180E
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x2064
            | 0x2066..=0x2069
            | 0x20D0..=0x20FF
            | 0xFE00..=0xFE0F
            | 0xFEFF
            | 0xE0000..=0xE007F
            | 0xE0100..=0xE01EF
    )
}

fn utf8_len(point: u32) -> usize {
    char::from_u32(point).map_or(4, char::len_utf8)
}

impl Normalizer {
    /// Append the normal form of `text` to `out`: NFKC alone, or with
    /// `spm` the whole `NATSPM01` normalizer. Both buffers are reserved
    /// exactly before anything is written: composing never lengthens UTF-8
    /// and never takes a space (the generator asserts both), so the
    /// decomposed scalars' bytes, three for each space under `spm`, bound
    /// the output.
    pub(crate) fn run(
        &mut self,
        text: &str,
        spm: bool,
        out: &mut String,
        work: &mut Work,
    ) -> Result<(), Refusal> {
        let lead = |c: char| {
            if spm {
                fold(u32::from(c))
            } else {
                u32::from(c)
            }
        };
        let (mut scalars, mut bytes) = (0_usize, 0_usize);
        for c in text.chars() {
            decompose(lead(c), work, |p| {
                scalars += 1;
                bytes += if spm && p == 0x20 { 3 } else { utf8_len(p) };
            });
        }
        self.scalars.clear();
        self.scalars
            .try_reserve(scalars)
            .map_err(|_| Refusal::ResourcePlanExceeded)?;
        out.try_reserve(bytes)
            .map_err(|_| Refusal::ResourcePlanExceeded)?;
        for c in text.chars() {
            let mut points = [0_u32; 18];
            let mut count = 0;
            decompose(lead(c), work, |p| {
                if let Some(slot) = points.get_mut(count) {
                    *slot = p;
                }
                count += 1;
            });
            for &point in points.get(..count).ok_or(Refusal::TokenizerMalformed)? {
                let order = self.scalars.len() as u32;
                let class = class(point, work);
                self.scalars.push(Scalar {
                    point,
                    order,
                    class,
                });
            }
        }
        self.reorder(work);
        self.compose(work);
        for s in &self.scalars {
            work.tick();
            if spm && stripped(s.point) {
                continue;
            }
            let c = char::from_u32(s.point).ok_or(Refusal::TokenizerMalformed)?;
            out.push(if spm && c == ' ' { METASPACE } else { c });
        }
        Ok(())
    }

    /// Canonical ordering: each maximal run of non-starters, stably by class.
    fn reorder(&mut self, work: &mut Work) {
        let mut at = 0;
        while at < self.scalars.len() {
            work.tick();
            if self.scalars[at].class == 0 {
                at += 1;
                continue;
            }
            let end = self.scalars[at..]
                .iter()
                .position(|s| s.class == 0)
                .map_or(self.scalars.len(), |n| at + n);
            self.scalars[at..end].sort_unstable_by(|a, b| {
                work.tick();
                (a.class, a.order).cmp(&(b.class, b.order))
            });
            at = end;
        }
    }

    /// Canonical composition: a scalar joins the last starter when nothing
    /// between them has a class of its own or higher (a starter right after
    /// the starter included).
    fn compose(&mut self, work: &mut Work) {
        let mut starter: Option<usize> = None;
        let mut last = 0_u8;
        let mut kept = 0;
        for at in 0..self.scalars.len() {
            let s = self.scalars[at];
            if let Some(first) = starter
                && (last < s.class || last == 0)
                && let Some(composite) = compose(self.scalars[first].point, s.point, work)
            {
                self.scalars[first].point = composite;
                continue;
            }
            if s.class == 0 {
                starter = Some(kept);
            }
            last = s.class;
            self.scalars[kept] = s;
            kept += 1;
        }
        self.scalars.truncate(kept);
    }
}

fn normalized(text: &str, spm: bool) -> Result<String, Refusal> {
    if text.len() > INPUT_BYTES {
        return Err(Refusal::AnnotationInputTooLarge);
    }
    let mut out = String::new();
    Normalizer::default().run(text, spm, &mut out, &mut Work::default())?;
    Ok(out)
}

/// Unicode 16.0.0 NFKC of `text`, from the pinned generated tables.
/// # Errors
/// `AnnotationInputTooLarge` past `INPUT_BYTES`, before anything is
/// reserved; `ResourcePlanExceeded` if the allocator refuses.
pub fn nfkc(text: &str) -> Result<String, Refusal> {
    normalized(text, false)
}

/// `NATSPM01`'s whole normalizer over one segment (see the module's list):
/// the tag folds, NFKC, the strip and `' '` to `'▁'`. No `'▁'` is
/// prepended; that is the pre-tokenizer's.
/// # Errors
/// As [`nfkc`].
pub fn normalize_spm(text: &str) -> Result<String, Refusal> {
    normalized(text, true)
}

/// SHA-256 identity of the pinned NFKC tables: the generator's digest over
/// `16.0.0` and every table value, which a record of an encoding can name
/// beside the table's own digest.
#[must_use]
pub const fn nfkc_tables_digest() -> [u8; 32] {
    data::DIGEST
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test assertions")]
mod tests {
    use super::{Normalizer, Work, data, hangul, nfkc};
    use alloc::{collections::BTreeSet, string::String, vec::Vec};
    use redeye_core::hash::{Sha256, sha256};

    fn digest(inputs: impl Iterator<Item = String>) -> [u8; 32] {
        let mut normalizer = Normalizer::default();
        let mut out = String::new();
        let mut hash = Sha256::new();
        for input in inputs {
            out.clear();
            normalizer
                .run(&input, false, &mut out, &mut Work::default())
                .unwrap();
            hash.update(out.as_bytes());
            hash.update(&[0xff]);
        }
        hash.finalize()
    }

    #[test]
    fn the_tables_are_the_generators_and_their_digest_is_pinned() {
        let mut payload = Vec::from(*b"16.0.0");
        let mut put = |values: &mut dyn Iterator<Item = u32>, count: usize| {
            payload.extend_from_slice(&(count as u32).to_le_bytes());
            values.for_each(|n| payload.extend_from_slice(&n.to_le_bytes()));
        };
        put(
            &mut data::CCC_POINTS.iter().copied(),
            data::CCC_POINTS.len(),
        );
        put(
            &mut data::CCC_CLASSES.iter().map(|&n| u32::from(n)),
            data::CCC_CLASSES.len(),
        );
        put(
            &mut data::DECOMPOSED_POINTS.iter().copied(),
            data::DECOMPOSED_POINTS.len(),
        );
        put(
            &mut data::DECOMPOSED_ENDS.iter().map(|&n| u32::from(n)),
            data::DECOMPOSED_ENDS.len(),
        );
        for table in [
            data::DECOMPOSITIONS,
            data::COMPOSE_FIRST,
            data::COMPOSE_SECOND,
            data::COMPOSE_RESULT,
        ] {
            put(&mut table.iter().copied(), table.len());
        }
        assert_eq!(sha256(&payload), data::DIGEST);
        // Pinned Unicode 16.0.0 NFKC table entry counts.
        assert_eq!(data::CCC_POINTS.len(), 934);
        assert_eq!(data::DECOMPOSED_POINTS.len(), 5_913);
        assert_eq!(data::DECOMPOSITIONS.len(), 9_192);
        assert_eq!(data::COMPOSE_FIRST.len(), 961);
        assert!(data::CCC_POINTS.windows(2).all(|w| w[0] < w[1]));
        assert!(data::DECOMPOSED_POINTS.windows(2).all(|w| w[0] < w[1]));
        assert!(data::DECOMPOSED_ENDS.windows(2).all(|w| w[0] < w[1]));
        let pairs = || data::COMPOSE_FIRST.iter().zip(data::COMPOSE_SECOND);
        assert!(pairs().zip(pairs().skip(1)).all(|(a, b)| a < b));
        assert!(!data::DECOMPOSED_POINTS.iter().any(|&p| hangul(p)));
        // `Normalizer::run` holds one scalar's decomposition in 18 slots.
        let longest = core::iter::once(0)
            .chain(data::DECOMPOSED_ENDS.iter().copied())
            .collect::<Vec<u16>>()
            .windows(2)
            .map(|w| w[1] - w[0])
            .max();
        assert_eq!(longest, Some(18));
    }

    #[test]
    fn every_scalar_normalizes_as_python_unicode_16_does() {
        let scalars = (0..=0x10_ffff_u32).filter_map(char::from_u32);
        assert_eq!(
            digest(scalars.map(String::from)),
            data::ORACLE_SCALARS,
            "NFKC of all 1,112,064 scalars"
        );
    }

    #[test]
    fn seeded_stress_strings_normalize_as_python_unicode_16_does() {
        // nfkc_tables.py's stress(): the same pool and xorshift draws.
        let mut pool = BTreeSet::new();
        pool.extend(data::CCC_POINTS);
        pool.extend(data::DECOMPOSED_POINTS);
        pool.extend(data::COMPOSE_FIRST);
        pool.extend(data::COMPOSE_SECOND);
        pool.extend(data::COMPOSE_RESULT);
        pool.extend(0x1100..0x1113);
        pool.extend(0x1161..0x1176);
        pool.extend(0x11A7..0x11C3);
        pool.extend([0x20, 0x41, 0x61, 0xAC00, 0xAC1C, 0xD7A3]);
        let pool: Vec<u32> = pool.into_iter().collect();
        let mut state = 20_261_121_u64;
        let mut draw = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let strings = (0..20_000).map(|_| {
            let length = 2 + draw() % 11;
            (0..length)
                .map(|_| char::from_u32(pool[(draw() % pool.len() as u64) as usize]).unwrap())
                .collect::<String>()
        });
        assert_eq!(digest(strings), data::ORACLE_STRESS);
    }

    #[test]
    fn known_forms() {
        for (input, expected) in [
            ("ﬁle ＡＢＣ１２３ ² ½ ℃ №", "file ABC123 2 1⁄2 °C No"),
            ("cafe\u{301}", "café"),
            ("e\u{301}\u{327}", "ȩ\u{301}"),
            ("\u{1100}\u{1161}\u{11a8}", "각"),
            ("각", "각"),
            ("=\u{338}", "≠"),
            ("\u{fdfa}", "صلى الله عليه وسلم"),
            ("\u{301}a", "\u{301}a"),
            // U+11A7 is the trailing-consonant base, never a consonant itself.
            ("\u{ac00}\u{11a7}", "\u{ac00}\u{11a7}"),
            ("\u{ac00}\u{11a8}", "\u{ac01}"),
            ("\u{1100}\u{1161}\u{11a7}", "\u{ac00}\u{11a7}"),
            ("", ""),
        ] {
            assert_eq!(nfkc(input).unwrap(), expected, "{input:?}");
        }
    }
}
