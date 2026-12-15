//! Metered scratch: every buffer a version 4 head's pass allocates is taken
//! from a [`ScratchMeter`], which counts the bytes alive at once, keeps
//! their peak, and refuses a buffer that would take them past its budget
//! (`EncoderError::ScratchBudget`), before allocating it.
//!
//! A pass's scratch is then a fact that can be measured, not a claim: a
//! test runs the pass under a meter and compares the peak with the plan the
//! head states (`crate::joint_head::scratch_plan`), and a caller that must
//! hold a pass to a budget passes a meter with that budget. Buffers are
//! returned to the meter when they are dropped, so the count is of what is
//! alive, on every thread a pass runs on (the counts are atomic).
//!
//! What a meter does not count: the inputs a caller hands a pass (the
//! encoder's final states) and the head's own parameters.

use alloc::vec::Vec;
use core::fmt;
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::encoder::EncoderError;

/// Counts the scratch bytes alive at once and their peak, under a budget.
#[derive(Debug)]
pub struct ScratchMeter {
    budget: usize,
    live: AtomicUsize,
    peak: AtomicUsize,
}

impl Default for ScratchMeter {
    fn default() -> ScratchMeter {
        ScratchMeter::unbounded()
    }
}

impl ScratchMeter {
    /// A meter with no budget: it counts, and refuses only an allocation
    /// the allocator refuses.
    #[must_use]
    pub const fn unbounded() -> ScratchMeter {
        ScratchMeter::with_budget(usize::MAX)
    }

    /// A meter that refuses any buffer that would take the bytes alive at
    /// once past `bytes`.
    #[must_use]
    pub const fn with_budget(bytes: usize) -> ScratchMeter {
        ScratchMeter {
            budget: bytes,
            live: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        }
    }

    /// The budget, in bytes.
    #[must_use]
    pub const fn budget(&self) -> usize {
        self.budget
    }

    /// The bytes of the buffers alive now.
    #[must_use]
    pub fn live(&self) -> usize {
        self.live.load(Ordering::SeqCst)
    }

    /// The most bytes alive at once since the meter was made.
    #[must_use]
    pub fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }

    /// `n` values of `fill`, counted while they live.
    pub(crate) fn take<T: Copy>(&self, n: usize, fill: T) -> Result<Metered<'_, T>, EncoderError> {
        let bytes = n.checked_mul(size_of::<T>()).ok_or(EncoderError::Bound)?;
        let mut now = self.live.load(Ordering::SeqCst);
        loop {
            let after = now
                .checked_add(bytes)
                .filter(|after| *after <= self.budget)
                .ok_or(EncoderError::ScratchBudget)?;
            match self
                .live
                .compare_exchange(now, after, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => {
                    self.peak.fetch_max(after, Ordering::SeqCst);
                    break;
                }
                Err(found) => now = found,
            }
        }
        let mut values = Vec::new();
        if values.try_reserve_exact(n).is_err() {
            self.live.fetch_sub(bytes, Ordering::SeqCst);
            return Err(EncoderError::Resource);
        }
        values.resize(n, fill);
        Ok(Metered {
            values,
            bytes,
            meter: self,
        })
    }
}

/// A buffer taken from a [`ScratchMeter`], returned to it when dropped.
pub struct Metered<'m, T> {
    values: Vec<T>,
    bytes: usize,
    meter: &'m ScratchMeter,
}

impl<T> Metered<'_, T> {
    /// The values as the caller's own, no longer counted.
    pub(crate) fn into_vec(mut self) -> Vec<T> {
        core::mem::take(&mut self.values)
    }
}

impl<T> Deref for Metered<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.values
    }
}

impl<T> DerefMut for Metered<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.values
    }
}

impl<T> Drop for Metered<'_, T> {
    fn drop(&mut self) {
        self.meter.live.fetch_sub(self.bytes, Ordering::SeqCst);
    }
}

impl<T> fmt::Debug for Metered<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Metered")
            .field("len", &self.values.len())
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a test reports by panicking"
)]
mod tests {
    use super::ScratchMeter;
    use crate::encoder::EncoderError;

    #[test]
    fn the_meter_counts_live_bytes_keeps_their_peak_and_holds_its_budget() {
        let meter = ScratchMeter::with_budget(100);
        let a = meter.take(10, 0.0_f32).unwrap();
        assert_eq!((meter.live(), meter.peak()), (40, 40));
        {
            let b = meter.take(15, 0_i32).unwrap();
            assert_eq!(b.len(), 15);
            assert_eq!((meter.live(), meter.peak()), (100, 100));
            // One byte more is refused, and nothing is counted for it.
            assert_eq!(
                meter.take(1, 0_i8).map(|_| ()),
                Err(EncoderError::ScratchBudget)
            );
            assert_eq!(meter.live(), 100);
        }
        assert_eq!((meter.live(), meter.peak()), (40, 100));
        drop(a);
        assert_eq!((meter.live(), meter.peak()), (0, 100));
        assert_eq!(
            meter.take(usize::MAX, 0.0_f32).map(|_| ()),
            Err(EncoderError::Bound)
        );
    }
}
