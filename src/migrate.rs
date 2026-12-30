//! One-shot migration of v3 indexes (precomputed block-max scores) to v4
//! (impact pairs). Only `meta.bin` is rewritten — postings and the doc
//! store are untouched; the impact pairs (max tf, min doc length per
//! block) are recomputed by decoding every posting block once. The id-hash
//! sidecar (`ids.bin`), introduced alongside v4, is also generated.

use std::path::Path;

use anyhow::Context;
use rayon::prelude::*;

use crate::compress;
use crate::storage::{self, MetaSections};

// v3 header: magic(8) + 6 u64 fields + 12 x (offset, len) u64 pairs.
const V3_MAGIC: &[u8; 8] = b"MVPSRCH3";
const V3_NUM_SECTIONS: usize = 12;
const V3_DOC_LENS: usize = 0;
const V3_DOC_OFFSETS: usize = 1;
const V3_TERM_DFS: usize = 2;
const V3_REGION_OFFSETS: usize = 3;
const V3_BLOCK_ROWS: usize = 4;
// 5: term_max_scores (f32) — dropped, recomputed as impact pairs
const V3_NAME_TO_SLOT: usize = 6;
const V3_BLOCK_MAX_DOC_IDS: usize = 7;
// 8: block_max_scores (f32) — dropped
const V3_BLOCK_BYTE_OFFSETS: usize = 9;
const V3_DICT_GROUPS: usize = 10;
const V3_DICT_BYTES: usize = 11;

/// Migrate `<dir>` from format v3 to v4 in place. Returns the number of
/// terms processed.
pub fn migrate_v3_to_v4(dir: &Path) -> anyhow::Result<usize> {
    let (meta, _) = storage::mmap_file(&dir.join("meta.bin"))?;
    let (postings, _) = storage::mmap_file(&dir.join("postings.bin"))?;
    let (docs, _) = storage::mmap_file(&dir.join("docs.bin"))?;

    anyhow::ensure!(
        meta.len() > 8 + 8 * 6 + V3_NUM_SECTIONS * 16 && &meta[..8] == V3_MAGIC,
        "not a v3 index (already migrated?)"
    );
    let u64_at = |pos: usize| -> u64 {
        u64::from_le_bytes(meta[pos..pos + 8].try_into().expect("header read"))
    };
    anyhow::ensure!(u64_at(8) == 3, "unexpected version field");
    let block_size = u64_at(32) as usize;
    let remove_stopwords = u64_at(40) != 0;
    let avg_doc_len = f32::from_bits(u64_at(48) as u32);

    for i in 0..V3_NUM_SECTIONS {
        let (off, len) = (u64_at(56 + i * 16), u64_at(64 + i * 16));
        anyhow::ensure!(
            off % 8 == 0 && off.checked_add(len).is_some_and(|end| end <= meta.len() as u64),
            "corrupt v3 index: section {i} exceeds meta.bin"
        );
    }
    let section = |i: usize| -> &[u8] {
        let off = u64_at(56 + i * 16) as usize;
        let len = u64_at(64 + i * 16) as usize;
        &meta[off..off + len]
    };
    let u32s = |i: usize| -> &[u32] { bytemuck::cast_slice(section(i)) };
    let u64s = |i: usize| -> &[u64] { bytemuck::cast_slice(section(i)) };

    let doc_lens: Vec<u32> = u32s(V3_DOC_LENS).to_vec();
    let doc_offsets: Vec<u64> = u64s(V3_DOC_OFFSETS).to_vec();
    let term_dfs: Vec<u32> = u32s(V3_TERM_DFS).to_vec();
    let region_offsets: Vec<u64> = u64s(V3_REGION_OFFSETS).to_vec();
    let block_rows: Vec<u32> = u32s(V3_BLOCK_ROWS).to_vec();
    let name_to_slot: Vec<u32> = u32s(V3_NAME_TO_SLOT).to_vec();
    let block_max_doc_ids: Vec<u32> = u32s(V3_BLOCK_MAX_DOC_IDS).to_vec();
    let block_byte_offsets: Vec<u32> = u32s(V3_BLOCK_BYTE_OFFSETS).to_vec();
    let dict_groups: Vec<u32> = u32s(V3_DICT_GROUPS).to_vec();
    let dict_bytes: Vec<u8> = section(V3_DICT_BYTES).to_vec();

    let num_terms = term_dfs.len();
    let num_blocks = block_max_doc_ids.len();

    anyhow::ensure!(
        region_offsets.len() > num_terms && block_rows.len() > num_terms && block_byte_offsets.len() == num_blocks,
        "corrupt v3 index: section sizes disagree"
    );

    // Recompute impact pairs by decoding every block once, in parallel over
    // terms. Workers return their pairs instead of writing in place: the row
    // ranges come from the file, so nothing guarantees they are disjoint.
    type Impacts = (std::ops::Range<usize>, Vec<(u32, u32)>);
    let per_term: Vec<Impacts> = (0..num_terms)
        .into_par_iter()
        .map(|slot| -> anyhow::Result<Impacts> {
            let corrupt = || format!("corrupt v3 index: bad block range for term {slot}");
            let region = postings
                .get(region_offsets[slot] as usize..region_offsets[slot + 1] as usize)
                .with_context(corrupt)?;
            let rows = block_rows[slot] as usize..block_rows[slot + 1] as usize;
            let offsets = block_byte_offsets.get(rows.clone()).with_context(corrupt)?;
            let mut decoded = Vec::new();
            let mut impacts = Vec::with_capacity(offsets.len());
            for &offset in offsets {
                let block = region.get(offset as usize..).with_context(corrupt)?;
                compress::decode_block(block, &mut decoded);
                let max_tf = decoded.iter().map(|p| p.tf).max().unwrap_or(1);
                let mut min_len = u32::MAX;
                for p in &decoded {
                    min_len = min_len.min(*doc_lens.get(p.doc_id as usize).with_context(corrupt)?);
                }
                impacts.push((max_tf, if decoded.is_empty() { 1 } else { min_len }));
            }
            Ok((rows, impacts))
        })
        .collect::<anyhow::Result<_>>()?;

    let mut block_max_tfs = vec![0u32; num_blocks];
    let mut block_min_lens = vec![0u32; num_blocks];
    let mut term_max_tfs = Vec::with_capacity(num_terms);
    let mut term_min_lens = Vec::with_capacity(num_terms);
    for (rows, impacts) in per_term {
        term_max_tfs.push(impacts.iter().map(|i| i.0).max().unwrap_or(1).max(1));
        term_min_lens.push(impacts.iter().map(|i| i.1).min().unwrap_or(u32::MAX).clamp(1, u32::MAX - 1));
        for (row, (max_tf, min_len)) in rows.zip(impacts) {
            block_max_tfs[row] = max_tf;
            block_min_lens[row] = min_len;
        }
    }

    // ids.bin from the doc store.
    let num_docs = doc_lens.len();
    let mut hashes = Vec::with_capacity(num_docs);
    for &offset in doc_offsets.iter().take(num_docs) {
        let pos = offset as usize;
        let len = u16::from_le_bytes([docs[pos], docs[pos + 1]]) as usize;
        let id = std::str::from_utf8(&docs[pos + 2..pos + 2 + len]).unwrap_or("");
        hashes.push(storage::id_hash(id));
    }
    storage::write_ids_file(dir, hashes.into_iter())?;

    let sections = MetaSections {
        avg_doc_len,
        remove_stopwords,
        code_mode: false,
        block_size: block_size as u32,
        doc_lens,
        doc_offsets,
        term_dfs,
        region_offsets,
        block_rows,
        term_max_tfs,
        term_min_lens,
        name_to_slot,
        block_max_doc_ids,
        block_max_tfs,
        block_min_lens,
        block_byte_offsets,
    };
    drop(meta); // release the mapping before overwriting the file
    storage::write_meta(&sections, (&dict_groups, &dict_bytes), dir)
        .context("failed to write v4 metadata")?;
    Ok(num_terms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::indexer::{build_index_weighted_ex, InputDoc};

    /// A v4 index and the same index with its metadata laid out as v3.
    fn v3_index(dir: &Path) -> Vec<u8> {
        let docs: Vec<InputDoc> = (0..700)
            .map(|i| InputDoc {
                id: format!("doc-{i}"),
                title: format!("title {}", i % 7),
                body: format!("common {}word{}", "again ".repeat(i % 5), i % 90),
            })
            .collect();
        let index =
            build_index_weighted_ex(&docs, true, 2, 128, crate::reorder::ReorderStrategy::None, false);
        storage::save_index(&index, dir).unwrap();
        let v4 = std::fs::read(dir.join("meta.bin")).unwrap();
        let word = |at: usize| u64::from_le_bytes(v4[at..at + 8].try_into().unwrap()) as usize;
        let section = |i: usize| v4[word(56 + i * 16)..][..word(64 + i * 16)].to_vec();
        // v3 order; the dropped score sections (5 and 8) stay empty.
        let sections = [Some(0), Some(1), Some(2), Some(3), Some(4), None, Some(7), Some(8), None,
            Some(11), Some(12), Some(13)]
            .map(|s| s.map(section).unwrap_or_default());
        let mut v3 = V3_MAGIC.to_vec();
        v3.extend(3u64.to_le_bytes());
        v3.extend(&v4[16..56]);
        let mut at = 56 + 16 * V3_NUM_SECTIONS;
        for s in &sections {
            v3.extend((at as u64).to_le_bytes());
            v3.extend((s.len() as u64).to_le_bytes());
            at += s.len().next_multiple_of(8);
        }
        for s in &sections {
            v3.extend(s);
            v3.resize(v3.len().next_multiple_of(8), 0);
        }
        std::fs::write(dir.join("meta.bin"), v3).unwrap();
        v4
    }

    #[test]
    fn migration_restores_the_same_v4_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let v4 = v3_index(dir.path());
        migrate_v3_to_v4(dir.path()).unwrap();
        assert!(std::fs::read(dir.path().join("meta.bin")).unwrap() == v4, "metadata differs");
        storage::load_index(dir.path()).unwrap();
    }

    #[test]
    fn corrupt_block_rows_are_an_error() {
        let dir = tempfile::tempdir().unwrap();
        v3_index(dir.path());
        let meta = dir.path().join("meta.bin");
        let good = std::fs::read(&meta).unwrap();
        let rows = u64::from_le_bytes(good[56 + V3_BLOCK_ROWS * 16..][..8].try_into().unwrap()) as usize;
        for bad_row in [u32::MAX, 1 << 20] {
            let mut bad = good.clone();
            bad[rows + 4..rows + 8].copy_from_slice(&bad_row.to_le_bytes());
            std::fs::write(&meta, &bad).unwrap();
            let error = migrate_v3_to_v4(dir.path()).unwrap_err();
            assert!(error.to_string().contains("corrupt v3 index"), "{error:#}");
        }
        assert!(storage::load_index(dir.path()).is_err(), "nothing may be written");
    }
}
