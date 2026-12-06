//! Double-double arithmetic: a value as an unevaluated sum of two binary64.
//!
//! The second stage of every correctly rounded primitive runs here. The
//! algorithms are the classical error-free transformations (Knuth's
//! `TwoSum`, Dekker's `Fast2Sum`, Dekker's splitting product, which needs no
//! fused multiply-add) and the accurate double-double sum, product and
//! quotient built from them (Bailey's QD library; Joldes, Muller and Popescu,
//! "Tight and rigorous error bounds for basic building blocks of double-word
//! arithmetic", 2017). Each operation's relative error is a few units of
//! 2^-104; the primitives claim 2^-90 for their whole evaluation. Rust never
//! contracts a multiply and an add into one rounding, so every line rounds
//! exactly where it is written, on the host and under the freestanding
//! target's soft float alike.

/// `hi + lo`, with `|lo|` at most half an ulp of `hi`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dd {
    pub(crate) hi: f64,
    pub(crate) lo: f64,
}

/// Dekker's splitter, 2^27 + 1: splits a binary64 into two halves of 26
/// significant bits whose products are exact.
const SPLITTER: f64 = 134_217_729.0;

/// `a + b` exactly, as a rounded sum and its error (Knuth).
pub(crate) fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    Dd { hi: s, lo: e }
}

/// `a + b` exactly when `|a| >= |b|` (Dekker).
fn quick_two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let e = b - (s - a);
    Dd { hi: s, lo: e }
}

fn split(a: f64) -> (f64, f64) {
    let t = SPLITTER * a;
    let hi = t - (t - a);
    (hi, a - hi)
}

/// `a * b` exactly, as a rounded product and its error (Dekker), with no
/// fused multiply-add.
pub(crate) fn two_prod(a: f64, b: f64) -> Dd {
    let p = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    let e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    Dd { hi: p, lo: e }
}

impl Dd {
    /// A binary64 as a double-double.
    pub(crate) const fn of(value: f64) -> Dd {
        Dd { hi: value, lo: 0.0 }
    }

    /// The negation (exact).
    pub(crate) fn neg(self) -> Dd {
        Dd {
            hi: -self.hi,
            lo: -self.lo,
        }
    }

    /// The accurate sum.
    pub(crate) fn add(self, b: Dd) -> Dd {
        let s = two_sum(self.hi, b.hi);
        let t = two_sum(self.lo, b.lo);
        let u = quick_two_sum(s.hi, s.lo + t.hi);
        quick_two_sum(u.hi, t.lo + u.lo)
    }

    /// The accurate difference.
    pub(crate) fn sub(self, b: Dd) -> Dd {
        self.add(b.neg())
    }

    /// The product.
    pub(crate) fn mul(self, b: Dd) -> Dd {
        let p = two_prod(self.hi, b.hi);
        quick_two_sum(p.hi, p.lo + (self.hi * b.lo + self.lo * b.hi))
    }

    /// The product by a binary64.
    pub(crate) fn mul_f64(self, b: f64) -> Dd {
        let p = two_prod(self.hi, b);
        quick_two_sum(p.hi, p.lo + self.lo * b)
    }

    /// The quotient: three binary64 quotient digits, each correcting the
    /// remainder of the last.
    pub(crate) fn div(self, b: Dd) -> Dd {
        let q1 = self.hi / b.hi;
        let r = self.sub(b.mul_f64(q1));
        let q2 = r.hi / b.hi;
        let r = r.sub(b.mul_f64(q2));
        let q3 = r.hi / b.hi;
        quick_two_sum(q1, q2).add(Dd::of(q3))
    }

    /// The product by a power of two (exact while both halves stay normal).
    pub(crate) fn scale(self, power_of_two: f64) -> Dd {
        Dd {
            hi: self.hi * power_of_two,
            lo: self.lo * power_of_two,
        }
    }
}
