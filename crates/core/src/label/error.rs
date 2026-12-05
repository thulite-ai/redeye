//! Why a label was refused.
//!
//! Small, because labels have very little room to be wrong: a tag set is
//! seven bits, a class is one of four, and the digests are digests. What can
//! go wrong is a bound, a reserved value, and an empty set where one is
//! required.

/// Why a label operation failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LabelError {
    /// A bounded set was longer than its bound.
    Bound,
    /// A value outside its defined set. Zero is reserved everywhere here.
    Reserved,
    /// An empty value where one is required: a label with no influence tags,
    /// a provenance node with no parents and no transformation.
    Empty,
}

impl LabelError {
    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            LabelError::Bound => "BOUND",
            LabelError::Reserved => "RESERVED",
            LabelError::Empty => "EMPTY",
        }
    }
}

impl core::fmt::Display for LabelError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}

/// The result of a label operation.
pub type LabelResult<T> = Result<T, LabelError>;
