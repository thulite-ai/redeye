//! Anytime-valid integer Ville betting e-process drift sentinel (`no_std`, no floats).
//!
//! Tracks whether a live stream of binary outcomes `X_t in {0, 1}` (alarms on
//! settled `SCORE` calls, or abstentions on settled `DECIDE` calls) exceeds a
//! kit-pinned nominal null rate `p0_ppm / 1_000_000` with a mathematically
//! valid anytime-valid Type-I error bound `alpha = 0.01`:
//!
//! - Rational betting factor: `e_t = 1 + lambda * (X_t - p0)` with pinned
//!   `lambda = 1/8`. Integer floor division ensures `E[e_t] <= 1` under the
//!   null, so the product remains an exact supermartingale.
//! - Block epochs of `W = 256` counted trials with geometric alpha-spending
//!   `alpha_j = alpha * (1 - rho) * rho^j` (`alpha = 0.01`, `rho = 1/2`), so
//!   epoch `j` rejects at wealth `>= (200 << j) * WEALTH_SCALE` and
//!   `sum_{j=0..16} alpha_j < 0.01`. Epoch resets prevent long benign streams
//!   from permanently underflowing wealth without violating Ville's inequality
//!   (unlike a floored `max(1, M * e)` product, which is NOT a supermartingale).
//! - Pure observational counter: never gates, denies, or modifies any verdict.

/// Parts-per-million denominator for `p0_ppm`.
pub const PPM_SCALE: u128 = 1_000_000;

/// Fixed-point integer scale for e-process wealth (`1.0 == WEALTH_SCALE`).
pub const WEALTH_SCALE: u128 = 1_000_000_000_000;

/// Pinned betting fraction denominator (`lambda = 1 / 8`).
pub const LAMBDA_DEN: u128 = 8;

/// Denominator `LAMBDA_DEN * PPM_SCALE` for one rational betting update.
const STEP_DEN: u128 = LAMBDA_DEN * PPM_SCALE;

/// Counted trials per block epoch (`W = 256`).
pub const EPOCH_TRIALS: u32 = 256;

/// Maximum number of epochs per process (`j in 0..16`). Never recycles `alpha`.
pub const MAX_EPOCHS: u32 = 16;

/// Epoch-0 rejection multiple (`1 / alpha_0 = 1 / 0.005 = 200`).
pub const BASE_THRESHOLD_MULTIPLE: u128 = 200;

/// Why a [`DriftSentinel`] could not be constructed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriftError {
    /// `p0_ppm` was outside the open unit interval `1..=999_999`.
    InvalidNullRate,
}

/// Observational status of a drift sentinel stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DriftStatus {
    /// Stream has no pinned null rate; updater does not run.
    Unpinned = 0,
    /// Running within anytime-valid null bounds.
    Ok = 1,
    /// Latched: wealth crossed the epoch Ville threshold (`sum alpha_j < 0.01`).
    Alert = 2,
    /// Stopped after [`MAX_EPOCHS`] epochs without recycling alpha budget.
    EpochCap = 3,
}

impl DriftStatus {
    /// Wire code (`0..=3`).
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Decode from a wire code.
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Unpinned),
            1 => Some(Self::Ok),
            2 => Some(Self::Alert),
            3 => Some(Self::EpochCap),
            _ => None,
        }
    }

    /// Closed stable status label.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Unpinned => "unpinned",
            Self::Ok => "ok",
            Self::Alert => "alert",
            Self::EpochCap => "epoch_cap",
        }
    }
}

/// Pure, `no_std`, integer-only anytime-valid Ville e-process state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DriftSentinel {
    /// Pinned null rate in parts per million (`1..=999_999`), or `0` when unpinned.
    p0_ppm: u32,
    /// Current epoch wealth scaled by [`WEALTH_SCALE`].
    wealth: u128,
    /// Current epoch index (`0..=MAX_EPOCHS`).
    epoch: u32,
    /// Counted trials within the current epoch (`0..EPOCH_TRIALS`).
    trials_in_epoch: u32,
    /// Total counted trials observed across epochs.
    total_trials: u64,
    /// Current observational status.
    status: DriftStatus,
}

impl DriftSentinel {
    /// Create an inactive sentinel for streams without a pinned null rate.
    #[must_use]
    pub const fn unpinned() -> Self {
        Self {
            p0_ppm: 0,
            wealth: 0,
            epoch: 0,
            trials_in_epoch: 0,
            total_trials: 0,
            status: DriftStatus::Unpinned,
        }
    }

    /// Create an active sentinel with pinned null rate `p0_ppm` (`1..=999_999`).
    ///
    /// # Errors
    ///
    /// Returns [`DriftError::InvalidNullRate`] if `p0_ppm` is `0` or `>= 1_000_000`.
    pub const fn new(p0_ppm: u32) -> Result<Self, DriftError> {
        if p0_ppm == 0 || p0_ppm >= 1_000_000 {
            return Err(DriftError::InvalidNullRate);
        }
        Ok(Self {
            p0_ppm,
            wealth: WEALTH_SCALE,
            epoch: 0,
            trials_in_epoch: 0,
            total_trials: 0,
            status: DriftStatus::Ok,
        })
    }

    /// Rejection wealth threshold for `epoch` (`(200 << epoch) * WEALTH_SCALE`).
    #[must_use]
    pub const fn threshold_for_epoch(epoch: u32) -> u128 {
        let shift = if epoch < MAX_EPOCHS {
            epoch
        } else {
            MAX_EPOCHS
        };
        (BASE_THRESHOLD_MULTIPLE << shift).saturating_mul(WEALTH_SCALE)
    }

    /// Pure deterministic transition `(state, outcome) -> next_state`.
    ///
    /// Never panics, never allocates, uses no floating point. Floor division
    /// preserves the supermartingale property; overflow saturates to `u128::MAX`
    /// and latches [`DriftStatus::Alert`].
    #[must_use]
    pub const fn step(self, positive: bool) -> Self {
        match self.status {
            DriftStatus::Unpinned | DriftStatus::Alert | DriftStatus::EpochCap => self,
            DriftStatus::Ok => {
                let p0 = self.p0_ppm as u128;
                // e = 1 + (X - p0)/8 = (8_000_000 + 1_000_000*X - p0_ppm) / 8_000_000
                let num = if positive {
                    STEP_DEN.saturating_add(PPM_SCALE.saturating_sub(p0))
                } else {
                    STEP_DEN.saturating_sub(p0)
                };
                let next_wealth = match self.wealth.checked_mul(num) {
                    Some(prod) => match prod.checked_div(STEP_DEN) {
                        Some(q) => q,
                        None => u128::MAX,
                    },
                    None => u128::MAX,
                };
                let total_trials = self.total_trials.saturating_add(1);
                let next_trials = self.trials_in_epoch.saturating_add(1);
                let thresh = Self::threshold_for_epoch(self.epoch);
                if next_wealth >= thresh {
                    return Self {
                        p0_ppm: self.p0_ppm,
                        wealth: next_wealth,
                        epoch: self.epoch,
                        trials_in_epoch: next_trials,
                        total_trials,
                        status: DriftStatus::Alert,
                    };
                }
                if next_trials >= EPOCH_TRIALS {
                    let next_epoch = self.epoch.saturating_add(1);
                    if next_epoch >= MAX_EPOCHS {
                        return Self {
                            p0_ppm: self.p0_ppm,
                            wealth: next_wealth,
                            epoch: next_epoch,
                            trials_in_epoch: 0,
                            total_trials,
                            status: DriftStatus::EpochCap,
                        };
                    }
                    return Self {
                        p0_ppm: self.p0_ppm,
                        wealth: WEALTH_SCALE,
                        epoch: next_epoch,
                        trials_in_epoch: 0,
                        total_trials,
                        status: DriftStatus::Ok,
                    };
                }
                Self {
                    p0_ppm: self.p0_ppm,
                    wealth: next_wealth,
                    epoch: self.epoch,
                    trials_in_epoch: next_trials,
                    total_trials,
                    status: DriftStatus::Ok,
                }
            }
        }
    }

    /// Update in place.
    pub fn observe(&mut self, positive: bool) {
        *self = self.step(positive);
    }

    /// Pinned null rate in parts per million (`0` if unpinned).
    #[must_use]
    pub const fn p0_ppm(&self) -> u32 {
        self.p0_ppm
    }

    /// Current fixed-point wealth (`WEALTH_SCALE == 1.0`).
    #[must_use]
    pub const fn wealth(&self) -> u128 {
        self.wealth
    }

    /// Current epoch index (`0..=MAX_EPOCHS`).
    #[must_use]
    pub const fn epoch(&self) -> u32 {
        self.epoch
    }

    /// Counted trials in the current epoch.
    #[must_use]
    pub const fn trials_in_epoch(&self) -> u32 {
        self.trials_in_epoch
    }

    /// Total counted trials observed across all epochs.
    #[must_use]
    pub const fn total_trials(&self) -> u64 {
        self.total_trials
    }

    /// Current observational status.
    #[must_use]
    pub const fn status(&self) -> DriftStatus {
        self.status
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::arithmetic_side_effects)]
mod tests {
    use super::*;

    #[test]
    fn refuses_invalid_null_rates() {
        assert_eq!(DriftSentinel::new(0), Err(DriftError::InvalidNullRate));
        assert_eq!(
            DriftSentinel::new(1_000_000),
            Err(DriftError::InvalidNullRate)
        );
        assert_eq!(
            DriftSentinel::new(u32::MAX),
            Err(DriftError::InvalidNullRate)
        );
        assert!(DriftSentinel::new(1).is_ok());
        assert!(DriftSentinel::new(999_999).is_ok());
    }

    #[test]
    fn fixed_vectors_benign_epoch_and_burst_alert() {
        // 1. All-benign epoch (256 zeros at p0 = 10_000 ppm = 1%) resets wealth at epoch 1.
        let mut s = DriftSentinel::new(10_000).unwrap();
        for i in 0..255 {
            s.observe(false);
            assert_eq!(s.status(), DriftStatus::Ok);
            assert_eq!(s.epoch(), 0);
            assert_eq!(s.trials_in_epoch(), i + 1);
            assert!(s.wealth() < WEALTH_SCALE);
        }
        // Exact rational floor-division vector independently verified in Python int arithmetic:
        assert_eq!(s.wealth(), 726_912_340_993);
        // 256th zero rolls into epoch 1 with fresh wealth = WEALTH_SCALE.
        s.observe(false);
        assert_eq!(s.status(), DriftStatus::Ok);
        assert_eq!(s.epoch(), 1);
        assert_eq!(s.trials_in_epoch(), 0);
        assert_eq!(s.wealth(), WEALTH_SCALE);

        // 2. Sustained 46-alarm burst in epoch 0 at p0 = 10_000 ppm latches Alert (>= 200 * WEALTH_SCALE).
        let mut burst = DriftSentinel::new(10_000).unwrap();
        for _ in 0..45 {
            burst.observe(true);
            assert_eq!(burst.status(), DriftStatus::Ok);
        }
        assert_eq!(burst.wealth(), 190_606_064_024_576);
        burst.observe(true);
        assert_eq!(burst.status(), DriftStatus::Alert);
        assert_eq!(burst.wealth(), 214_193_564_447_617);
        assert!(burst.wealth() >= DriftSentinel::threshold_for_epoch(0));
        let latched_wealth = burst.wealth();
        // Once latched, further benign inputs never clear Alert.
        burst.observe(false);
        assert_eq!(burst.status(), DriftStatus::Alert);
        assert_eq!(burst.wealth(), latched_wealth);
    }

    #[test]
    fn epoch_cap_stops_without_recycling_alpha() {
        let mut s = DriftSentinel::new(10_000).unwrap();
        for _ in 0..(MAX_EPOCHS * EPOCH_TRIALS) {
            s.observe(false);
        }
        assert_eq!(s.status(), DriftStatus::EpochCap);
        assert_eq!(s.epoch(), MAX_EPOCHS);
        let snap = s;
        // Further alarms after epoch_cap do not advance or recycle alpha.
        s.observe(true);
        assert_eq!(s, snap);
    }

    #[test]
    fn saturation_latches_alert_without_overflow() {
        let mut s = DriftSentinel::new(10_000).unwrap();
        s.wealth = u128::MAX - 1;
        s.observe(true);
        assert_eq!(s.status(), DriftStatus::Alert);
        assert_eq!(s.wealth(), u128::MAX);
    }

    #[test]
    fn unpinned_never_updates() {
        let mut s = DriftSentinel::unpinned();
        s.observe(true);
        assert_eq!(s.status(), DriftStatus::Unpinned);
        assert_eq!(s.total_trials(), 0);
    }
}
