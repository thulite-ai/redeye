//! Influence tags: where a value's content came from.
//!
//! Seven tags, a bitset, and join is union. The union is what makes influence
//! monotone: a value derived from a supervisor instruction and a README
//! carries both tags forever, and nothing in this crate can take one away.
//!
//! # Which tags are clean, and why `Derived` is neither
//!
//! There are two planes: a clean control plane fed by supervisor
//! instructions, system policy and pinned tool descriptors, and an untrusted
//! data plane of repository prose, paths and names, test logs, remote pages
//! and tool output. So [`InfluenceTags::SUPERVISOR`] and
//! [`InfluenceTags::SYSTEM`] are clean, and `LocalData`, `RemoteData`,
//! `ToolResult`, and `Model` are not.
//!
//! [`InfluenceTags::DERIVED`] is **neither**. It records that a
//! transformation happened; it says nothing about what went in. It does not
//! need to, because the union already carries that: a value derived from
//! clean inputs is `{Supervisor, Derived}` and a value derived from a README
//! is `{Supervisor, Derived, LocalData}`, and the second is untrusted because
//! `LocalData` is there. Treating `Derived` as untrusted would make every
//! computed plan constant untrusted, which is not a safe direction: it is a
//! direction in which nothing can be computed and everything must be literal.
//!
//! # Supervisor is not a tag anything here can add
//!
//! Only text a human explicitly commits as instruction receives Supervisor
//! influence. [`InfluenceTags::join`] therefore cannot introduce
//! `Supervisor`: union only ever produces tags a parent already had.

use super::error::{LabelError, LabelResult};

/// A bounded set of influence tags.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InfluenceTags(pub u8);

impl InfluenceTags {
    /// Text a human committed as instruction.
    pub const SUPERVISOR: u8 = 1 << 0;
    /// Pinned policy and tool descriptors.
    pub const SYSTEM: u8 = 1 << 1;
    /// Local content that a person or an agent wrote.
    pub const LOCAL_DATA: u8 = 1 << 2;
    /// Content fetched from outside.
    pub const REMOTE_DATA: u8 = 1 << 3;
    /// Output of a tool run.
    pub const TOOL_RESULT: u8 = 1 << 4;
    /// The value came out of a transformation. Carries no trust of its own.
    pub const DERIVED: u8 = 1 << 5;
    /// Output of an inference call.
    pub const MODEL: u8 = 1 << 6;

    /// Every tag.
    pub const ALL: u8 = InfluenceTags::SUPERVISOR
        | InfluenceTags::SYSTEM
        | InfluenceTags::LOCAL_DATA
        | InfluenceTags::REMOTE_DATA
        | InfluenceTags::TOOL_RESULT
        | InfluenceTags::DERIVED
        | InfluenceTags::MODEL;

    /// The tags that may reach the clean control plane.
    pub const CLEAN: u8 = InfluenceTags::SUPERVISOR | InfluenceTags::SYSTEM;

    /// The tags that make a value untrusted.
    ///
    /// Everything that is neither clean nor `Derived`. Written as the
    /// complement rather than as a list, so a tag added later is untrusted
    /// until somebody argues otherwise, which is the direction that fails
    /// safe.
    pub const UNTRUSTED: u8 = InfluenceTags::ALL & !InfluenceTags::CLEAN & !InfluenceTags::DERIVED;

    /// No tags. Not a legal label on its own: see [`InfluenceTags::validate`].
    pub const NONE: InfluenceTags = InfluenceTags(0);

    /// Whether `tag` is set.
    #[must_use]
    pub const fn has(self, tag: u8) -> bool {
        self.0 & tag != 0
    }

    /// Whether this value carries influence from outside the clean plane.
    #[must_use]
    pub const fn is_untrusted(self) -> bool {
        self.0 & InfluenceTags::UNTRUSTED != 0
    }

    /// The union: what a value derived from both carries.
    #[must_use]
    pub const fn join(self, other: InfluenceTags) -> InfluenceTags {
        InfluenceTags(self.0 | other.0)
    }

    /// Whether every tag in `self` is in `other`.
    #[must_use]
    pub const fn subset_of(self, other: InfluenceTags) -> bool {
        self.0 & !other.0 == 0
    }

    /// Whether every bit set is a named tag, and at least one is.
    ///
    /// # Errors
    ///
    /// [`LabelError::Empty`] for no tags: a value came from somewhere, and a
    /// label that says otherwise is a label nobody filled in.
    /// [`LabelError::Reserved`] for a bit no tag names.
    pub const fn validate(self) -> LabelResult<()> {
        if self.0 == 0 {
            return Err(LabelError::Empty);
        }
        if self.0 & !InfluenceTags::ALL != 0 {
            return Err(LabelError::Reserved);
        }
        Ok(())
    }
}

impl core::fmt::Display for InfluenceTags {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut first = true;
        for (bit, name) in [
            (InfluenceTags::SUPERVISOR, "Supervisor"),
            (InfluenceTags::SYSTEM, "System"),
            (InfluenceTags::LOCAL_DATA, "LocalData"),
            (InfluenceTags::REMOTE_DATA, "RemoteData"),
            (InfluenceTags::TOOL_RESULT, "ToolResult"),
            (InfluenceTags::DERIVED, "Derived"),
            (InfluenceTags::MODEL, "Model"),
        ] {
            if self.has(bit) {
                if !first {
                    f.write_str("+")?;
                }
                f.write_str(name)?;
                first = false;
            }
        }
        if first { f.write_str("none") } else { Ok(()) }
    }
}
