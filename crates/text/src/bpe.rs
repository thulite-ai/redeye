//! Ranked adjacency heap with stale-entry validation. At most n-1 merges,
//! n-1 initial candidates and 2 candidates per merge: <= 3n pushes/pops.
//! One loop serves every format through [`Table`]: `NATBPE01` maps every byte,
//! `NATBPE02` may drop an absent byte before its neighbours become adjacent,
//! and `NATSPM01` starts from the ids it chose per scalar ([`encode_ids`]).
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    reason = "positions are created from the admitted byte slice; every live link and heap index is checked before use"
)]
use crate::{Ranked, Refusal, TokenSpan, Work};
use alloc::vec::Vec;

/// What the shared merge loop reads from an admitted table.
pub(crate) trait Table {
    /// The base id of one raw byte; `None` drops the byte before merging.
    fn base_id(&self, byte: u8) -> Option<u32>;
    /// The ranked merge of an adjacent id pair, with counted lookup work.
    fn ranked(&self, pair: (u32, u32), work: &mut Work) -> Option<Ranked>;
}

#[derive(Clone, Copy)]
struct Node {
    id: u32,
    prev: usize,
    next: usize,
    live: bool,
}
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Candidate {
    rank: u32,
    left: usize,
    right: usize,
    a: u32,
    b: u32,
    result: u32,
}
struct Heap {
    entries: Vec<Candidate>,
}
impl Heap {
    fn push(&mut self, item: Candidate, work: &mut Work) {
        self.entries.push(item);
        let mut i = self.entries.len() - 1;
        while i > 0 {
            work.tick();
            let p = (i - 1) / 2;
            if self.entries[p] <= self.entries[i] {
                break;
            }
            self.entries.swap(p, i);
            i = p;
        }
    }
    fn pop(&mut self, work: &mut Work) -> Option<Candidate> {
        let last = self.entries.pop()?;
        if self.entries.is_empty() {
            return Some(last);
        }
        let out = core::mem::replace(&mut self.entries[0], last);
        let mut i = 0;
        loop {
            let l = 2 * i + 1;
            if l >= self.entries.len() {
                break;
            }
            let r = l + 1;
            let mut child = l;
            if r < self.entries.len() {
                work.tick();
                if self.entries[r] < self.entries[l] {
                    child = r;
                }
            }
            work.tick();
            if self.entries[i] <= self.entries[child] {
                break;
            }
            self.entries.swap(i, child);
            i = child;
        }
        Some(out)
    }
}
fn candidate<T: Table>(at: usize, nodes: &[Node], table: &T, heap: &mut Heap, work: &mut Work) {
    work.tick();
    let Some(left) = nodes.get(at) else {
        return;
    };
    let Some(right) = nodes.get(left.next) else {
        return;
    };
    if let Some(merge) = table.ranked((left.id, right.id), work) {
        heap.push(
            Candidate {
                rank: merge.rank,
                left: at,
                right: left.next,
                a: left.id,
                b: right.id,
                result: merge.result,
            },
            work,
        );
    }
}
pub(crate) fn encode<T: Table>(
    bytes: &[u8],
    table: &T,
    out: &mut Vec<u32>,
    work: &mut Work,
) -> Result<(), Refusal> {
    if bytes.is_empty() {
        return Ok(());
    }
    let mut nodes = Vec::new();
    nodes
        .try_reserve_exact(bytes.len())
        .map_err(|_| Refusal::ResourcePlanExceeded)?;
    for &b in bytes {
        work.tick();
        // A dropped byte leaves no node; positions count kept nodes, so the
        // kept neighbours are adjacent. `bytes.len()` is never a node index.
        if let Some(id) = table.base_id(b) {
            let i = nodes.len();
            nodes.push(Node {
                id,
                prev: i.checked_sub(1).unwrap_or(bytes.len()),
                next: i + 1,
                live: true,
            });
        }
    }
    merge(nodes, bytes.len(), table, out, work)
}
/// The same ranked merge over initial ids a caller already chose, one node
/// each (`NATSPM01`: a scalar's vocabulary id or its fallback byte ids).
pub(crate) fn encode_ids<T: Table>(
    ids: &[u32],
    table: &T,
    out: &mut Vec<u32>,
    work: &mut Work,
) -> Result<(), Refusal> {
    if ids.is_empty() {
        return Ok(());
    }
    let mut nodes = Vec::new();
    nodes
        .try_reserve_exact(ids.len())
        .map_err(|_| Refusal::ResourcePlanExceeded)?;
    for (i, &id) in ids.iter().enumerate() {
        work.tick();
        nodes.push(Node {
            id,
            prev: i.checked_sub(1).unwrap_or(ids.len()),
            next: i + 1,
            live: true,
        });
    }
    merge(nodes, ids.len(), table, out, work)
}
/// `inputs` (at least the node count) bounds every position: no link at or
/// past it is ever followed, and the heap holds at most `3 * inputs` entries.
fn merge<T: Table>(
    mut nodes: Vec<Node>,
    inputs: usize,
    table: &T,
    out: &mut Vec<u32>,
    work: &mut Work,
) -> Result<(), Refusal> {
    let mut heap = Heap {
        entries: Vec::new(),
    };
    heap.entries
        .try_reserve_exact(inputs.saturating_mul(3))
        .map_err(|_| Refusal::ResourcePlanExceeded)?;
    for i in 0..nodes.len() {
        candidate(i, &nodes, table, &mut heap, work);
    }
    while let Some(c) = heap.pop(work) {
        work.tick();
        let left = nodes[c.left];
        let right = nodes[c.right];
        if !left.live || !right.live || left.next != c.right || left.id != c.a || right.id != c.b {
            continue;
        }
        nodes[c.left].id = c.result;
        nodes[c.left].next = right.next;
        nodes[c.right].live = false;
        if right.next < nodes.len() {
            nodes[right.next].prev = c.left;
        }
        candidate(left.prev, &nodes, table, &mut heap, work);
        candidate(c.left, &nodes, table, &mut heap, work);
    }
    for node in nodes {
        work.tick();
        if node.live {
            out.push(node.id);
        }
    }
    Ok(())
}

/// Span-preserving node for [`encode_spans`], tracking exact UTF-8 byte offsets
/// within the pre-tokenized piece.
#[derive(Clone, Copy)]
struct SpanNode {
    id: u32,
    start: usize,
    end: usize,
    prev: usize,
    next: usize,
    live: bool,
}

fn span_candidate<T: Table>(
    at: usize,
    nodes: &[SpanNode],
    table: &T,
    heap: &mut Heap,
    work: &mut Work,
) {
    work.tick();
    let Some(left) = nodes.get(at) else {
        return;
    };
    let Some(right) = nodes.get(left.next) else {
        return;
    };
    if let Some(merge) = table.ranked((left.id, right.id), work) {
        heap.push(
            Candidate {
                rank: merge.rank,
                left: at,
                right: left.next,
                a: left.id,
                b: right.id,
                result: merge.result,
            },
            work,
        );
    }
}

/// Ranked BPE merge over `bytes` starting at byte offset `base_offset` in the
/// parent string, appending each surviving token's exact `(id, start, end)` span.
pub(crate) fn encode_spans<T: Table>(
    bytes: &[u8],
    base_offset: usize,
    table: &T,
    out: &mut Vec<TokenSpan>,
    work: &mut Work,
) -> Result<(), Refusal> {
    if bytes.is_empty() {
        return Ok(());
    }
    let mut nodes = Vec::new();
    nodes
        .try_reserve_exact(bytes.len())
        .map_err(|_| Refusal::ResourcePlanExceeded)?;
    for (idx, &b) in bytes.iter().enumerate() {
        work.tick();
        if let Some(id) = table.base_id(b) {
            let i = nodes.len();
            let start = base_offset.saturating_add(idx);
            nodes.push(SpanNode {
                id,
                start,
                end: start.saturating_add(1),
                prev: i.checked_sub(1).unwrap_or(bytes.len()),
                next: i + 1,
                live: true,
            });
        }
    }
    let mut heap = Heap {
        entries: Vec::new(),
    };
    heap.entries
        .try_reserve_exact(bytes.len().saturating_mul(3))
        .map_err(|_| Refusal::ResourcePlanExceeded)?;
    for i in 0..nodes.len() {
        span_candidate(i, &nodes, table, &mut heap, work);
    }
    while let Some(c) = heap.pop(work) {
        work.tick();
        let left = nodes[c.left];
        let right = nodes[c.right];
        if !left.live || !right.live || left.next != c.right || left.id != c.a || right.id != c.b {
            continue;
        }
        nodes[c.left].id = c.result;
        nodes[c.left].end = right.end;
        nodes[c.left].next = right.next;
        nodes[c.right].live = false;
        if right.next < nodes.len() {
            nodes[right.next].prev = c.left;
        }
        span_candidate(left.prev, &nodes, table, &mut heap, work);
        span_candidate(c.left, &nodes, table, &mut heap, work);
    }
    for node in nodes {
        work.tick();
        if node.live {
            out.push(TokenSpan {
                id: node.id,
                start: node.start,
                end: node.end,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Candidate, Node};
    #[test]
    fn scratch_element_sizes_match_the_allocation_account() {
        // Host/x86_64 freestanding account; algorithm bounds counts on all targets.
        if usize::BITS == 64 {
            assert_eq!(size_of::<Node>(), 24);
            assert_eq!(size_of::<Candidate>(), 32);
        }
    }
}
