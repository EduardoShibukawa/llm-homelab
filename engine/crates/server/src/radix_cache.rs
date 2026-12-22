//! RadixAttention-style block-aligned prefix index (`RadixPrefixIndex`).
//!
//! Camada: runtime interno do crate `server` (abaixo de `prefix_cache`).
//! Dependências permitidas: apenas `std` (zero GPU, zero crates novos).
//! Testes: `cargo test --release -p server --lib radix_cache`.

use std::collections::HashMap;

/// Token alignment for radix edges; matches `gpu::paged_kv::PAGE_TOKENS`.
pub const RADIX_BLOCK_TOKENS: usize = 64;

/// Summary of a prefix match against the index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RadixMatch {
    pub matched_tokens: usize,
    pub slot_id: Option<u64>,
}

struct RadixNode<V> {
    /// Compressed edge key from parent to this node, always a non-empty
    /// multiple of `RADIX_BLOCK_TOKENS` (empty only for the root).
    edge: Vec<u32>,
    value: Option<V>,
    bytes: usize,
    last_used: u64,
    /// Children keyed by the first `RADIX_BLOCK_TOKENS` block of `child.edge`.
    children: HashMap<Box<[u32]>, RadixNode<V>>,
}

impl<V> RadixNode<V> {
    fn root() -> Self {
        Self {
            edge: Vec::new(),
            value: None,
            bytes: 0,
            last_used: 0,
            children: HashMap::new(),
        }
    }

    fn leaf(edge: Vec<u32>, value: V, bytes: usize, last_used: u64) -> Self {
        Self {
            edge,
            value: Some(value),
            bytes,
            last_used,
            children: HashMap::new(),
        }
    }

    fn is_empty_internal(&self) -> bool {
        self.value.is_none() && self.children.is_empty()
    }
}

/// Compressed block-aligned radix tree for prefix sharing with LRU leaf eviction.
pub struct RadixPrefixIndex<V> {
    root: RadixNode<V>,
    len: usize,
    used_bytes: usize,
    max_bytes: usize,
    clock: u64,
}

impl<V> RadixPrefixIndex<V> {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            root: RadixNode::root(),
            len: 0,
            used_bytes: 0,
            max_bytes,
            clock: 0,
        }
    }

    /// Number of entries currently holding a value (`Some(V)`).
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    /// Aligns `tokens` down to `RADIX_BLOCK_TOKENS`, inserts or splits edges on
    /// block boundaries, and evicts LRU leaves if needed to stay within
    /// `max_bytes`. Returns the aligned token length inserted, or `0` if
    /// `tokens.len() < RADIX_BLOCK_TOKENS` or `bytes > max_bytes`.
    pub fn insert(&mut self, tokens: &[u32], value: V, bytes: usize) -> usize {
        let aligned = align_down(tokens.len());
        if aligned == 0 || bytes > self.max_bytes {
            return 0;
        }
        let key = &tokens[..aligned];
        let tick = self.next_tick();

        // If we are overwriting an existing value at the exact key, account for
        // its old byte size before deciding how much to evict.
        let existing_bytes = find_exact_bytes(&self.root, key);
        let projected = self
            .used_bytes
            .saturating_sub(existing_bytes.unwrap_or(0))
            .saturating_add(bytes);
        if projected > self.max_bytes {
            let needed = projected - self.max_bytes;
            self.evict_lru(needed);
        }

        let (added_entry, old_bytes) = insert_at(&mut self.root, key, value, bytes, tick);
        if added_entry {
            self.len += 1;
        }
        self.used_bytes = self
            .used_bytes
            .saturating_sub(old_bytes)
            .saturating_add(bytes);
        aligned
    }

    /// Returns the longest block-aligned prefix length that holds a `Some(V)`,
    /// updating LRU recency along the matched path.
    pub fn longest_match(&mut self, tokens: &[u32]) -> (usize, Option<&V>) {
        let aligned = align_down(tokens.len());
        if aligned == 0 {
            return (0, None);
        }
        let key = &tokens[..aligned];
        let tick = self.next_tick();

        let best_len = touch_and_find_longest(&mut self.root, key, tick);
        if best_len == 0 {
            return (0, None);
        }
        let value = find_exact_value(&self.root, &key[..best_len]);
        (best_len, value)
    }

    /// Evicts least-recently-used value-bearing leaves until at least
    /// `bytes_needed` bytes are freed (or the tree is empty), pruning empty
    /// internal nodes and merging single-child internal chains cleanly.
    pub fn evict_lru(&mut self, bytes_needed: usize) -> Vec<V> {
        let mut evicted = Vec::new();
        if bytes_needed == 0 || self.len == 0 {
            return evicted;
        }
        let mut freed = 0usize;
        while freed < bytes_needed && self.len > 0 {
            let mut best: Option<(u64, Vec<Box<[u32]>>)> = None;
            let mut current_path = Vec::new();
            find_lru_leaf(&self.root, &mut current_path, &mut best);
            let Some((_, path)) = best else {
                break;
            };
            if let Some((value, bytes)) = remove_leaf_and_compact(&mut self.root, &path) {
                self.len = self.len.saturating_sub(1);
                self.used_bytes = self.used_bytes.saturating_sub(bytes);
                freed = freed.saturating_add(bytes);
                evicted.push(value);
            } else {
                break;
            }
        }
        evicted
    }
}

fn align_down(len: usize) -> usize {
    (len / RADIX_BLOCK_TOKENS) * RADIX_BLOCK_TOKENS
}

fn first_block(slice: &[u32]) -> &[u32] {
    &slice[..RADIX_BLOCK_TOKENS]
}

fn common_block_prefix(a: &[u32], b: &[u32]) -> usize {
    let blocks = a.len().min(b.len()) / RADIX_BLOCK_TOKENS;
    for i in 0..blocks {
        let start = i * RADIX_BLOCK_TOKENS;
        let end = start + RADIX_BLOCK_TOKENS;
        if a[start..end] != b[start..end] {
            return start;
        }
    }
    blocks * RADIX_BLOCK_TOKENS
}

fn find_exact_bytes<V>(node: &RadixNode<V>, mut rem: &[u32]) -> Option<usize> {
    let mut cur = node;
    while !rem.is_empty() {
        let child = cur.children.get(first_block(rem))?;
        if rem.len() < child.edge.len() || rem[..child.edge.len()] != child.edge[..] {
            return None;
        }
        rem = &rem[child.edge.len()..];
        cur = child;
    }
    cur.value.as_ref().map(|_| cur.bytes)
}

fn find_exact_value<'a, V>(node: &'a RadixNode<V>, mut rem: &[u32]) -> Option<&'a V> {
    let mut cur = node;
    while !rem.is_empty() {
        let child = cur.children.get(first_block(rem))?;
        if rem.len() < child.edge.len() || rem[..child.edge.len()] != child.edge[..] {
            return None;
        }
        rem = &rem[child.edge.len()..];
        cur = child;
    }
    cur.value.as_ref()
}

fn touch_and_find_longest<V>(node: &mut RadixNode<V>, mut rem: &[u32], tick: u64) -> usize {
    let mut cur = node;
    let mut matched = 0usize;
    let mut best_len = 0usize;
    while !rem.is_empty() {
        let Some(child) = cur.children.get_mut(first_block(rem)) else {
            break;
        };
        if rem.len() < child.edge.len() || rem[..child.edge.len()] != child.edge[..] {
            break;
        }
        child.last_used = tick;
        matched += child.edge.len();
        rem = &rem[child.edge.len()..];
        if child.value.is_some() {
            best_len = matched;
        }
        cur = child;
    }
    best_len
}

/// Inserts `(rem, value, bytes)` beneath `node`.
/// Returns `(added_new_entry, replaced_old_bytes)`.
fn insert_at<V>(
    node: &mut RadixNode<V>,
    rem: &[u32],
    value: V,
    bytes: usize,
    tick: u64,
) -> (bool, usize) {
    let block = first_block(rem);
    let Some(child) = node.children.get_mut(block) else {
        let key: Box<[u32]> = block.into();
        node.children
            .insert(key, RadixNode::leaf(rem.to_vec(), value, bytes, tick));
        return (true, 0);
    };

    let common = common_block_prefix(&child.edge, rem);
    debug_assert!(common >= RADIX_BLOCK_TOKENS);

    if common == child.edge.len() {
        child.last_used = tick;
        if common == rem.len() {
            let added = child.value.is_none();
            let old_bytes = if added { 0 } else { child.bytes };
            child.value = Some(value);
            child.bytes = bytes;
            return (added, old_bytes);
        }
        return insert_at(child, &rem[common..], value, bytes, tick);
    }

    // Mid-edge split: pull out the existing child and place a split node above it.
    let child_key: Box<[u32]> = block.into();
    let mut old_child = node
        .children
        .remove(&child_key)
        .expect("child present under first block key");
    let suffix = old_child.edge.split_off(common);
    let shared_edge = std::mem::replace(&mut old_child.edge, suffix);
    let old_child_key: Box<[u32]> = first_block(&old_child.edge).into();

    let mut split = RadixNode {
        edge: shared_edge,
        value: None,
        bytes: 0,
        last_used: tick,
        children: HashMap::new(),
    };
    split.children.insert(old_child_key, old_child);

    let result = if common == rem.len() {
        split.value = Some(value);
        split.bytes = bytes;
        (true, 0)
    } else {
        let new_rem = &rem[common..];
        let new_key: Box<[u32]> = first_block(new_rem).into();
        split.children.insert(
            new_key,
            RadixNode::leaf(new_rem.to_vec(), value, bytes, tick),
        );
        (true, 0)
    };

    node.children.insert(child_key, split);
    result
}

fn find_lru_leaf<V>(
    node: &RadixNode<V>,
    path: &mut Vec<Box<[u32]>>,
    best: &mut Option<(u64, Vec<Box<[u32]>>)>,
) {
    for (key, child) in &node.children {
        path.push(key.clone());
        if child.children.is_empty() {
            if child.value.is_some()
                && best
                    .as_ref()
                    .is_none_or(|(tick, _)| child.last_used < *tick)
            {
                *best = Some((child.last_used, path.clone()));
            }
        } else {
            find_lru_leaf(child, path, best);
        }
        path.pop();
    }
}

fn remove_leaf_and_compact<V>(node: &mut RadixNode<V>, path: &[Box<[u32]>]) -> Option<(V, usize)> {
    let (head, tail) = path.split_first()?;
    if tail.is_empty() {
        let child = node.children.remove(head)?;
        let value = child.value?;
        Some((value, child.bytes))
    } else {
        let child = node.children.get_mut(head)?;
        let res = remove_leaf_and_compact(child, tail);
        if child.is_empty_internal() {
            node.children.remove(head);
        } else if child.value.is_none() && child.children.len() == 1 {
            // Merge single-child empty internal node with its lone child.
            let mut parent = node.children.remove(head)?;
            let lone_key = parent.children.keys().next().cloned()?;
            let mut grandchild = parent.children.remove(&lone_key)?;
            let mut merged_edge = parent.edge;
            merged_edge.extend_from_slice(&grandchild.edge);
            grandchild.edge = merged_edge;
            node.children.insert(head.clone(), grandchild);
        }
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(id: u32) -> Vec<u32> {
        vec![id; RADIX_BLOCK_TOKENS]
    }

    fn blocks(ids: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(ids.len() * RADIX_BLOCK_TOKENS);
        for &id in ids {
            out.extend_from_slice(&block(id));
        }
        out
    }

    #[test]
    fn ignores_sub_block_prefix() {
        let mut idx = RadixPrefixIndex::new(1024);
        let short = vec![1u32; RADIX_BLOCK_TOKENS - 1];
        assert_eq!(idx.insert(&short, "short", 100), 0);
        assert!(idx.is_empty());
        assert_eq!(idx.len(), 0);
        assert_eq!(idx.used_bytes(), 0);
        assert_eq!(idx.longest_match(&short), (0, None));
    }

    #[test]
    fn exact_and_divergent_branch_sharing() {
        let mut idx = RadixPrefixIndex::new(4096);
        let sys = blocks(&[1, 2]);
        let agent_a = blocks(&[1, 2, 10, 11]);
        let agent_b = blocks(&[1, 2, 20, 21]);

        assert_eq!(idx.insert(&sys, "sys", 200), 2 * RADIX_BLOCK_TOKENS);
        assert_eq!(idx.insert(&agent_a, "agent_a", 400), 4 * RADIX_BLOCK_TOKENS);
        assert_eq!(idx.insert(&agent_b, "agent_b", 400), 4 * RADIX_BLOCK_TOKENS);
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.used_bytes(), 1000);

        // Both agents match their full own prefix.
        assert_eq!(
            idx.longest_match(&agent_a),
            (4 * RADIX_BLOCK_TOKENS, Some(&"agent_a"))
        );
        assert_eq!(
            idx.longest_match(&agent_b),
            (4 * RADIX_BLOCK_TOKENS, Some(&"agent_b"))
        );
        // A third agent sharing only the system prompt still hits the shared prefix.
        let agent_c = blocks(&[1, 2, 30]);
        assert_eq!(
            idx.longest_match(&agent_c),
            (2 * RADIX_BLOCK_TOKENS, Some(&"sys"))
        );
        // Unaligned tail is ignored during matching.
        let mut agent_a_plus = agent_a.clone();
        agent_a_plus.extend_from_slice(&[99u32; 17]);
        assert_eq!(
            idx.longest_match(&agent_a_plus),
            (4 * RADIX_BLOCK_TOKENS, Some(&"agent_a"))
        );
    }

    #[test]
    fn mid_edge_split_preserves_existing_value() {
        let mut idx = RadixPrefixIndex::new(4096);
        let long = blocks(&[1, 2, 3, 4]);
        let short = blocks(&[1, 2]);
        let sibling = blocks(&[1, 2, 9]);

        assert_eq!(idx.insert(&long, "long", 400), 4 * RADIX_BLOCK_TOKENS);
        // Split mid-edge with a value-bearing node.
        assert_eq!(idx.insert(&short, "short", 200), 2 * RADIX_BLOCK_TOKENS);
        assert_eq!(idx.len(), 2);
        assert_eq!(idx.used_bytes(), 600);
        assert_eq!(
            idx.longest_match(&long),
            (4 * RADIX_BLOCK_TOKENS, Some(&"long"))
        );
        assert_eq!(
            idx.longest_match(&short),
            (2 * RADIX_BLOCK_TOKENS, Some(&"short"))
        );

        // Split again with a divergent sibling branch.
        assert_eq!(idx.insert(&sibling, "sibling", 300), 3 * RADIX_BLOCK_TOKENS);
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.used_bytes(), 900);
        assert_eq!(
            idx.longest_match(&long),
            (4 * RADIX_BLOCK_TOKENS, Some(&"long"))
        );
        assert_eq!(
            idx.longest_match(&short),
            (2 * RADIX_BLOCK_TOKENS, Some(&"short"))
        );
        assert_eq!(
            idx.longest_match(&sibling),
            (3 * RADIX_BLOCK_TOKENS, Some(&"sibling"))
        );
    }

    #[test]
    fn evict_lru_respects_recency_and_prunes_empty_branches() {
        let mut idx = RadixPrefixIndex::new(4096);
        let a = blocks(&[1, 2, 10]);
        let b = blocks(&[1, 2, 20]);
        let c = blocks(&[3, 4, 30]);

        idx.insert(&a, "a", 100);
        idx.insert(&b, "b", 100);
        idx.insert(&c, "c", 100);

        // Touch `a` so `b` becomes least recently used.
        assert_eq!(idx.longest_match(&a), (3 * RADIX_BLOCK_TOKENS, Some(&"a")));

        let evicted = idx.evict_lru(150);
        assert_eq!(evicted, vec!["b", "c"]);
        assert_eq!(idx.len(), 1);
        assert_eq!(idx.used_bytes(), 100);

        // Empty internal node for `[1, 2]` should have merged cleanly with `[10]`.
        let shared_child = idx
            .root
            .children
            .get(first_block(&a))
            .expect("branch for `a` must remain");
        assert_eq!(shared_child.edge, a);
        assert_eq!(shared_child.value, Some("a"));
        assert!(shared_child.children.is_empty());

        // Branch for `c` must have been completely pruned.
        assert!(!idx.root.children.contains_key(first_block(&c)));
    }

    #[test]
    fn insert_enforces_max_bytes_budget() {
        let mut idx = RadixPrefixIndex::new(250);
        let a = blocks(&[1]);
        let b = blocks(&[2]);
        let c = blocks(&[3]);

        assert_eq!(idx.insert(&a, "a", 100), RADIX_BLOCK_TOKENS);
        assert_eq!(idx.insert(&b, "b", 100), RADIX_BLOCK_TOKENS);
        assert_eq!(idx.used_bytes(), 200);
        assert_eq!(idx.max_bytes(), 250);

        // Touch `a` so `b` is evicted when `c` needs 50 extra bytes.
        assert_eq!(idx.longest_match(&a), (RADIX_BLOCK_TOKENS, Some(&"a")));
        assert_eq!(idx.insert(&c, "c", 100), RADIX_BLOCK_TOKENS);

        assert!(idx.used_bytes() <= idx.max_bytes());
        assert_eq!(idx.used_bytes(), 200);
        assert_eq!(idx.len(), 2);
        assert_eq!(idx.longest_match(&a), (RADIX_BLOCK_TOKENS, Some(&"a")));
        assert_eq!(idx.longest_match(&b), (0, None));
        assert_eq!(idx.longest_match(&c), (RADIX_BLOCK_TOKENS, Some(&"c")));

        // Entry larger than max_bytes is rejected cleanly.
        assert_eq!(idx.insert(&blocks(&[4]), "huge", 500), 0);
        assert_eq!(idx.used_bytes(), 200);
    }
}
