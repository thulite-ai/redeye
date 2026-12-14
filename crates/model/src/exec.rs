//! Synchronous executors: how an encoder pass spreads independent outputs
//! over workers without changing a single bit of any of them.
//!
//! An [`Executor`] partitions an output slice into runs of whole, consecutive
//! chunks and hands each run to the same work function. The work function
//! writes every output element from inputs it only reads, by the one fixed
//! sequence of binary32 operations the scalar reference runs for that
//! element, so which worker writes an element, and with how many others,
//! never changes its bits: the partition owns outputs only and never splits
//! or reorders a sum. A Q8 layer's partition is by token rows (each token's
//! activations are still quantized whole, each sum is the exact `i32` one,
//! and the binary32 tail `f32(acc) * (x_scale * w_scale) + bias` is the
//! profile's), and attention's is by `(query, head)` blocks of `head_dim`
//! outputs (each with its own scores and the ascending-key weighted sum).
//! Row norms and `RoPE` rotations are by token rows, and the `RoPE` tables
//! (computed once per pass for each distinct frequency table) by
//! positions: elementwise, so any partition gives the same bits.
//!
//! [`Serial`] runs the whole output as one run on the calling thread, which
//! is exactly what the encoder did before executors existed. A threaded
//! executor lives outside this `no_std` crate (the `redeye` binary's
//! `ScopedExecutor`, on `std::thread::scope`); every worker enters the
//! backend's floating-point check ([`crate::quant_i8::Q8Kernels::enter`])
//! before it computes anything.

use crate::encoder::EncoderError;
use crate::quant_i8::Q8Kernels;

/// Runs a work function over runs of whole chunks of an output slice.
///
/// `work(first, run)` receives the index of the run's first chunk and the
/// run itself: one or more whole consecutive chunks of `chunk_len`
/// elements (the output's last chunk may be shorter). Every chunk is in
/// exactly one run; the executor chooses the runs and may run them
/// concurrently. A caller must compute every element of a run from
/// `first` and the element's place alone, so that any partition gives the
/// same output.
pub trait Executor {
    /// How many workers this executor may use at once (at least 1).
    fn threads(&self) -> usize {
        1
    }

    /// Run `work` over every chunk of `output`.
    ///
    /// # Errors
    ///
    /// `Shape` for a `chunk_len` of zero; the first run's error, in run
    /// order, when any run fails; `Resource` when a worker cannot be
    /// started or does not return.
    fn for_chunks<T: Send, F>(
        &self,
        output: &mut [T],
        chunk_len: usize,
        work: F,
    ) -> Result<(), EncoderError>
    where
        F: Fn(usize, &mut [T]) -> Result<(), EncoderError> + Sync;
}

/// The executor every existing entry point runs under: one run, the whole
/// output, on the calling thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Serial;

impl Executor for Serial {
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
        work(0, output)
    }
}

/// How an encoder pass runs its partitioned loops: inline (any backend,
/// `Sync` or not) or through an [`Executor`] (a `Sync` backend shared by
/// its workers). The work receives the backend, so it never captures it.
pub(crate) trait Lanes<K: ?Sized> {
    /// How many workers may run at once.
    fn width(&self) -> usize;

    /// [`Executor::for_chunks`] with the backend handed to `work`.
    fn run<T: Send, F>(
        &self,
        k: &K,
        output: &mut [T],
        chunk_len: usize,
        work: F,
    ) -> Result<(), EncoderError>
    where
        F: Fn(&K, usize, &mut [T]) -> Result<(), EncoderError> + Sync;
}

/// The whole output as one run, on the calling thread.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Inline;

impl<K: ?Sized> Lanes<K> for Inline {
    fn width(&self) -> usize {
        1
    }

    fn run<T: Send, F>(
        &self,
        k: &K,
        output: &mut [T],
        chunk_len: usize,
        work: F,
    ) -> Result<(), EncoderError>
    where
        F: Fn(&K, usize, &mut [T]) -> Result<(), EncoderError> + Sync,
    {
        if chunk_len == 0 {
            return Err(EncoderError::Shape);
        }
        if output.is_empty() {
            return Ok(());
        }
        work(k, 0, output)
    }
}

/// Runs through an [`Executor`], the backend shared by every worker.
#[derive(Debug)]
pub(crate) struct Spread<'e, E: ?Sized>(pub(crate) &'e E);

impl<K: Q8Kernels + Sync + ?Sized, E: Executor + ?Sized> Lanes<K> for Spread<'_, E> {
    fn width(&self) -> usize {
        self.0.threads().max(1)
    }

    fn run<T: Send, F>(
        &self,
        k: &K,
        output: &mut [T],
        chunk_len: usize,
        work: F,
    ) -> Result<(), EncoderError>
    where
        F: Fn(&K, usize, &mut [T]) -> Result<(), EncoderError> + Sync,
    {
        self.0
            .for_chunks(output, chunk_len, |first, run| work(k, first, run))
    }
}
