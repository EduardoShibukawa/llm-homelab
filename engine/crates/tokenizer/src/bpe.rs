use rustc_hash::FxHashMap;

fn _byte_pair_merge(piece: &[u8], ranks: &FxHashMap<Vec<u8>, u32>) -> Vec<std::ops::Range<usize>> {
    // Ported logic compatible with tiktoken byte_pair_merge.
    let mut parts: Vec<std::ops::Range<usize>> = (0..piece.len()).map(|i| i..i + 1).collect();
    if parts.len() <= 1 {
        return parts;
    }

    loop {
        let mut min_rank: Option<(u32, usize)> = None;
        for i in 0..parts.len() - 1 {
            let pair = &piece[parts[i].start..parts[i + 1].end];
            if let Some(&rank) = ranks.get(pair) {
                if min_rank.map_or(true, |(r, _)| rank < r) {
                    min_rank = Some((rank, i));
                }
            }
        }
        let Some((_rank, i)) = min_rank else {
            break;
        };
        // merge i and i+1
        parts[i] = parts[i].start..parts[i + 1].end;
        parts.remove(i + 1);
        if parts.len() == 1 {
            break;
        }
    }
    parts
}

pub fn byte_pair_encode(piece: &[u8], ranks: &FxHashMap<Vec<u8>, u32>) -> Vec<u32> {
    if piece.len() == 1 {
        if let Some(&r) = ranks.get(piece) {
            return vec![r];
        }
    }
    // fast path: whole piece is a token
    if let Some(&r) = ranks.get(piece) {
        return vec![r];
    }
    _byte_pair_merge(piece, ranks)
        .into_iter()
        .map(|p| {
            *ranks
                .get(&piece[p.start..p.end])
                .expect("missing rank for merged piece")
        })
        .collect()
}

pub fn byte_pair_split<'a>(piece: &'a [u8], ranks: &FxHashMap<Vec<u8>, u32>) -> Vec<&'a [u8]> {
    if piece.len() == 1 {
        return vec![piece];
    }
    if ranks.contains_key(piece) {
        return vec![piece];
    }
    _byte_pair_merge(piece, ranks)
        .into_iter()
        .map(|p| &piece[p.start..p.end])
        .collect()
}
