//! `ScopedExecutor`: the threaded [`Executor`] behind `--threads N`.
//!
//! Every partitioned loop of an encoder pass hands it an output slice and a
//! chunk length; it splits the chunks into at most `N` contiguous runs of
//! nearly equal size and runs them on scoped threads
//! (`std::thread::scope` + `std::thread::Builder::spawn_scoped`, fallible),
//! the first run on the calling thread. Each run is computed by the serial
//! pass's own operations ([`redeye_model::exec`]), so the output is the same,
//! bit for bit, for every `N`. A worker that cannot be started, or that does
//! not return, is a `Resource` refusal, never a partial result.

use redeye_model::encoder::EncoderError;
use redeye_model::exec::Executor;

/// The most `--threads` admits.
pub(crate) const THREADS_MAX: usize = 16;

/// Parse `--threads N`: an integer in `1..=THREADS_MAX`.
///
/// # Errors
///
/// A usage message for anything else.
pub(crate) fn parse_threads(value: &str) -> Result<usize, String> {
    match value.parse::<usize>() {
        Ok(n) if (1..=THREADS_MAX).contains(&n) => Ok(n),
        _ => Err(format!("invalid --threads (expected 1..={THREADS_MAX})")),
    }
}

/// Runs partitioned loops on up to `threads` scoped threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScopedExecutor {
    threads: usize,
}

impl ScopedExecutor {
    /// An executor of `threads` workers, clamped to `1..=THREADS_MAX`.
    #[must_use]
    pub(crate) fn new(threads: usize) -> Self {
        Self {
            threads: threads.clamp(1, THREADS_MAX),
        }
    }
}

impl Executor for ScopedExecutor {
    fn threads(&self) -> usize {
        self.threads
    }

    fn for_chunks<T: Send, F>(
        &self,
        output: &mut [T],
        chunk_len: usize,
        work: F,
    ) -> Result<(), EncoderError>
    where
        F: Fn(usize, &mut [T]) -> Result<(), EncoderError> + Sync,
    {
        if chunk_len == 0 {
            return Err(EncoderError::Shape);
        }
        if output.is_empty() {
            return Ok(());
        }
        let chunks = output.len().div_ceil(chunk_len);
        let workers = self.threads.min(chunks).max(1);
        if workers == 1 {
            return work(0, output);
        }
        // Contiguous runs of `base` or `base + 1` chunks, the longer first.
        let base = chunks.checked_div(workers).ok_or(EncoderError::Shape)?;
        let extra = chunks.checked_rem(workers).ok_or(EncoderError::Shape)?;
        let mut runs: Vec<(usize, &mut [T])> = Vec::new();
        runs.try_reserve_exact(workers)
            .map_err(|_| EncoderError::Resource)?;
        let mut rest = output;
        let mut first = 0_usize;
        for w in 0..workers {
            let n = base.saturating_add(usize::from(w < extra));
            let take = n.saturating_mul(chunk_len).min(rest.len());
            let (run, tail) = rest.split_at_mut(take);
            runs.push((first, run));
            first = first.saturating_add(n);
            rest = tail;
        }
        let work = &work;
        std::thread::scope(|scope| {
            let mut runs = runs.into_iter();
            let Some((lead_first, lead_run)) = runs.next() else {
                return Ok(());
            };
            let mut handles = Vec::new();
            handles
                .try_reserve_exact(workers.saturating_sub(1))
                .map_err(|_| EncoderError::Resource)?;
            let mut spawn_failed = false;
            for (run_first, run) in runs {
                let spawned =
                    std::thread::Builder::new().spawn_scoped(scope, move || work(run_first, run));
                if let Ok(handle) = spawned {
                    handles.push(handle);
                } else {
                    spawn_failed = true;
                    break;
                }
            }
            // The first run on this thread, then every worker joined (all of
            // them, whatever failed), and the first error in run order.
            let lead = work(lead_first, lead_run);
            let mut outcome = lead;
            for handle in handles {
                let joined = handle.join().unwrap_or(Err(EncoderError::Resource));
                if outcome.is_ok() {
                    outcome = joined;
                }
            }
            if outcome.is_ok() && spawn_failed {
                outcome = Err(EncoderError::Resource);
            }
            outcome
        })
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "a test reports by panicking"
)]
mod tests {
    use super::{ScopedExecutor, parse_threads};
    use redeye_model::encoder::EncoderError;
    use redeye_model::exec::{Executor, Serial};

    fn fill<E: Executor>(exec: &E, len: usize, chunk: usize) -> Vec<u64> {
        let mut out = vec![0_u64; len];
        exec.for_chunks(&mut out, chunk, |first, run| {
            for (i, v) in run.iter_mut().enumerate() {
                // The element's place alone decides its value.
                let place = u64::try_from(first * chunk + i).unwrap();
                *v = place.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17);
            }
            Ok(())
        })
        .unwrap();
        out
    }

    #[test]
    fn every_partition_covers_every_element_once_in_place() {
        for len in [1_usize, 2, 3, 7, 64, 65, 513, 1000] {
            for chunk in [1_usize, 3, 64, 2000] {
                let reference = fill(&Serial, len, chunk);
                for threads in 1..=16 {
                    assert_eq!(
                        fill(&ScopedExecutor::new(threads), len, chunk),
                        reference,
                        "len {len} chunk {chunk} threads {threads}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_first_error_in_run_order_is_returned_and_zero_chunks_refused() {
        let exec = ScopedExecutor::new(4);
        let mut out = vec![0_u8; 40];
        let err = exec
            .for_chunks(&mut out, 10, |first, _| match first {
                1 => Err(EncoderError::Nonfinite),
                3 => Err(EncoderError::Bound),
                _ => Ok(()),
            })
            .unwrap_err();
        assert_eq!(err, EncoderError::Nonfinite);
        assert_eq!(
            exec.for_chunks(&mut out, 0, |_, _| Ok(())),
            Err(EncoderError::Shape)
        );
        let mut empty: Vec<u8> = Vec::new();
        assert_eq!(exec.for_chunks(&mut empty, 3, |_, _| Ok(())), Ok(()));
    }

    #[test]
    fn threads_parse_only_within_bounds() {
        assert_eq!(parse_threads("1"), Ok(1));
        assert_eq!(parse_threads("16"), Ok(16));
        for bad in ["0", "17", "-1", "x", ""] {
            assert!(parse_threads(bad).is_err(), "{bad}");
        }
        assert_eq!(ScopedExecutor::new(0).threads(), 1);
        assert_eq!(ScopedExecutor::new(99).threads(), 16);
    }
}
