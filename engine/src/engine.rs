use crate::baseline::{BaselineHit, search_digup_baseline};
use crate::calibration::CrossModalCalibration;
use crate::config::{EngineConfig, FileKind, Modality};
use crate::embedder::Embedder;
use crate::extractors::{
    EmbedInput, blake3_file, canonicalize_nfc, classify_file, extract_file, is_dataless_placeholder,
    walk_files_safe,
};
use crate::lexical::LexicalIndex;
use crate::ranking::{SearchResponse, fuse_and_rank, is_exact_or_identifier_query};
use crate::storage::{IndexStats, MetadataStore};
use crate::vector_index::{VectorStore, VectorStoreStats};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IndexReport {
    pub files_scanned: usize,
    pub files_indexed: usize,
    pub files_skipped_unchanged: usize,
    pub files_renamed_in_place: usize,
    pub files_removed: usize,
    pub segments_written: usize,
    pub elapsed_secs: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecoveryReport {
    pub sqlite_ok: bool,
    pub vectors_truncated_from: u64,
    pub vectors_truncated_to: u64,
    pub lexical_rebuilt: bool,
    pub orphans_zero: bool,
}

/// Complete Fathom retrieval engine combining crash-safe SQLite metadata,
/// three-tier bounded-memory Matryoshka vector store, Tantivy BM25F multilingual index,
/// skew-invariant cross-modal calibration, and pluggable Apple Silicon embedders.
pub struct FathomEngine {
    pub config: EngineConfig,
    pub store: MetadataStore,
    pub vectors: VectorStore,
    pub lexical: LexicalIndex,
    pub calibration: CrossModalCalibration,
    pub embedder: Box<dyn Embedder>,
    pub swift_helper: Option<PathBuf>,
    pub vad_helper: Option<PathBuf>,
}

impl FathomEngine {
    pub fn open(
        config: EngineConfig,
        embedder: Box<dyn Embedder>,
        swift_helper: Option<PathBuf>,
        vad_helper: Option<PathBuf>,
    ) -> Result<(Self, RecoveryReport)> {
        fs::create_dir_all(&config.index_dir)?;
        let store = MetadataStore::open(&config.index_dir, embedder.spec())?;
        let mut vectors = VectorStore::open(
            &config.index_dir.join("vectors"),
            embedder.spec().dim,
            embedder.spec().mrl_dim,
        )?;
        let mut lexical = LexicalIndex::open(&config.index_dir)?;

        // Automatic crash recovery on open:
        // 1. Verify SQLite integrity.
        store.integrity_check()?;
        // 2. Truncate any uncommitted vector rows appended before a SIGKILL.
        let watermark = store.vector_watermark()?;
        let pre_len = vectors.len();
        if pre_len > watermark {
            vectors.truncate_to(watermark)?;
        }
        // 3. Ensure Tantivy document count matches SQLite active segments.
        let active_segs = store.load_all_active_segments()?;
        let mut lexical_rebuilt = false;
        if lexical.doc_count() != active_segs.len() as u64 {
            lexical.rebuild_from(&active_segs)?;
            lexical_rebuilt = true;
        }
        // 4. Verify zero orphaned segments/symbols/vector pointers.
        store.verify_no_orphans(vectors.len())?;

        let calibration = store
            .get_meta("calibration_json")?
            .and_then(|j| serde_json::from_str::<CrossModalCalibration>(&j).ok())
            .unwrap_or_default();

        let recovery = RecoveryReport {
            sqlite_ok: true,
            vectors_truncated_from: pre_len,
            vectors_truncated_to: vectors.len(),
            lexical_rebuilt,
            orphans_zero: true,
        };

        let engine = Self {
            config,
            store,
            vectors,
            lexical,
            calibration,
            embedder,
            swift_helper,
            vad_helper,
        };
        Ok((engine, recovery))
    }

    pub fn save_calibration(&mut self, cal: CrossModalCalibration) -> Result<()> {
        let json = serde_json::to_string(&cal)?;
        self.store.set_meta("calibration_json", &json)?;
        self.calibration = cal;
        Ok(())
    }

    /// Index or incrementally update a single file.
    /// Returns `(indexed, renamed_in_place, skipped, segments_written)`.
    pub fn index_file(&mut self, path: &Path) -> Result<(bool, bool, bool, usize)> {
        if is_dataless_placeholder(path) || classify_file(path).is_none() {
            return Ok((false, false, true, 0));
        }
        let Ok(meta) = fs::metadata(path) else {
            return Ok((false, false, true, 0));
        };
        if !meta.is_file() || meta.len() == 0 {
            return Ok((false, false, true, 0));
        }

        let canonical = canonicalize_nfc(path);
        let device = meta.dev();
        let inode = meta.ino();
        let size = meta.len() as i64;
        let mtime = meta.mtime() as f64 + (meta.mtime_nsec() as f64) * 1e-9;

        // Fast-path: check existing record by canonical path or `(device, inode)`!
        if let Some(existing) = self
            .store
            .find_file_by_path_or_inode(&canonical, device, inode)?
        {
            if existing.canonical_path == canonical
                && existing.size == size
                && (existing.mtime - mtime).abs() < 1e-3
                && existing.state == "done"
            {
                return Ok((false, false, true, 0));
            }
            // Content-hash check handles renames/moves and mtime-only touches with ZERO re-embedding!
            let hash = blake3_file(path)?;
            if existing.content_hash == hash && existing.state == "done" {
                if existing.canonical_path != canonical {
                    self.store.update_file_path(
                        existing.id,
                        &path.to_string_lossy(),
                        &canonical,
                        mtime,
                    )?;
                    // Update lexical records for the renamed file.
                    let seg_ids = self.store.segment_ids_for_file(existing.id)?;
                    let mut segs = Vec::with_capacity(seg_ids.len());
                    for id in seg_ids {
                        if let Some(s) = self.store.load_segment(id)? {
                            segs.push(s);
                        }
                    }
                    self.lexical.upsert_segments(&segs)?;
                    self.lexical.commit()?;
                    return Ok((false, true, false, 0));
                }
                return Ok((false, false, true, 0));
            }
        }

        // Full extraction + embedding + crash-safe commit sequence:
        // 1. Extract segments + symbols into temp dir.
        let temp_dir = self.config.index_dir.join("tmp");
        fs::create_dir_all(&temp_dir)?;
        let Some(extracted) = extract_file(
            path,
            &temp_dir,
            self.swift_helper.as_deref(),
            self.vad_helper.as_deref(),
        )?
        else {
            return Ok((false, false, true, 0));
        };

        // 2. Embed all non-None inputs in one batch.
        let mut active_indices = Vec::new();
        let mut active_inputs: Vec<EmbedInput> = Vec::new();
        for (idx, maybe_in) in extracted.embed_inputs.iter().enumerate() {
            if let Some(inp) = maybe_in {
                active_indices.push(idx);
                active_inputs.push(inp.clone());
            }
        }

        let embeddings = if !active_inputs.is_empty() {
            self.embedder.embed_batch(&active_inputs)?
        } else {
            Vec::new()
        };

        // 3. Pre-commit segments to SQLite to obtain stable `segment_id`s, then append vectors
        //    and advance `vector_watermark` atomically.
        //    Wait: even cleaner — reserve `vector_slots` starting at `current_watermark`,
        //    write SQLite transactionally, OR append vectors first (using placeholder ids? no,
        //    we want exact segment_ids in meta.bin!).
        //    Best atomic sequence:
        //      a) SQLite tx inserts file & segments with `vector_slot = slot_start + k` and advances
        //         `vector_watermark` ONLY AFTER vectors are fsync'd — wait: if we allocate IDs first
        //         inside a single SQLite tx? No, we need segment_ids BEFORE writing meta.bin!
        //      Solution: query `COALESCE(MAX(id), 0) + 1`? Better yet: two-step WAL-safe commit:
        //      Step A: Write SQLite file + segments with `vector_slot = NULL`, commit? No, then a crash
        //      leaves NULL slots.
        //      BEST crash-safe protocol:
        //      Use `BEGIN IMMEDIATE` on SQLite? We have exclusive writer access on `store`!
        //      1. Insert file & segments inside a SQLite transaction (so SQLite assigns `file_id` & `segment_id`s).
        //      2. While that SQLite transaction is STILL UNCOMMITTED, append & fsync vectors to `VectorStore`
        //         with those exact `(segment_id, file_id)` values, obtaining `slots`.
        //      3. Update `segments.vector_slot` and `meta.vector_watermark` inside the SAME SQLite transaction
        //         and `COMMIT`!
        //      Crash analysis:
        //      - Crash BEFORE Step 3 COMMIT: SQLite rolls back; `vector_watermark` is unchanged;
        //        on restart `VectorStore::truncate_to(watermark)` cleanly drops the uncommitted tail!
        //      - Crash AFTER Step 3 COMMIT (before Tantivy commit): SQLite + VectorStore are 100% consistent;
        //        on restart `FathomEngine::open` detects Tantivy count != SQLite active count and rebuilds Tantivy!
        let base_slot = self.vectors.len();
        let mut slot_map: Vec<Option<u64>> = vec![None; extracted.segments.len()];
        for (k, &seg_idx) in active_indices.iter().enumerate() {
            slot_map[seg_idx] = Some(base_slot + k as u64);
        }
        let new_watermark = base_slot + active_indices.len() as u64;

        // First write the vectors with temporary segment_ids = 0? No — let's use SQLite's
        // single-transaction protocol directly so `meta.bin` gets the exact real `segment_id`s!
        let (file_id, new_seg_ids, old_seg_ids, old_slots) = {
            let tx = self
                .store
                .conn_mut()
                .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;

            let existing_id: Option<i64> = rusqlite::OptionalExtension::optional(tx.query_row(
                "SELECT id FROM files WHERE canonical_path = ?1 OR path = ?2",
                rusqlite::params![&extracted.canonical_path, &extracted.path],
                |r| r.get(0),
            ))?;

            let mut old_seg_ids = Vec::new();
            let mut old_slots = Vec::new();
            if let Some(eid) = existing_id {
                {
                    let mut stmt =
                        tx.prepare("SELECT id, vector_slot FROM segments WHERE file_id = ?1")?;
                    let mut rows = stmt.query([eid])?;
                    while let Some(r) = rows.next()? {
                        old_seg_ids.push(r.get::<_, i64>(0)?);
                        if let Some(s) = r.get::<_, Option<i64>>(1)? {
                            old_slots.push(s as u64);
                        }
                    }
                }
                tx.execute("DELETE FROM segments WHERE file_id = ?1", [eid])?;
                tx.execute("DELETE FROM symbols WHERE file_id = ?1", [eid])?;
                tx.execute(
                    "UPDATE files SET path=?1, canonical_path=?2, kind=?3, size=?4, mtime=?5, device=?6, inode=?7, content_hash=?8, state='done', detail=NULL, info_json=?9, indexed_at=?10 WHERE id=?11",
                    rusqlite::params![
                        &extracted.path,
                        &extracted.canonical_path,
                        extracted.kind.as_str(),
                        extracted.size,
                        extracted.mtime,
                        extracted.device as i64,
                        extracted.inode as i64,
                        extracted.content_hash.as_slice(),
                        extracted.info_json.as_deref(),
                        crate::storage::now_secs(),
                        eid
                    ],
                )?;
            }

            let file_id = if let Some(eid) = existing_id {
                eid
            } else {
                tx.execute(
                    "INSERT INTO files(path, canonical_path, kind, size, mtime, device, inode, content_hash, state, detail, info_json, indexed_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 'done', NULL, ?9, ?10)",
                    rusqlite::params![
                        &extracted.path,
                        &extracted.canonical_path,
                        extracted.kind.as_str(),
                        extracted.size,
                        extracted.mtime,
                        extracted.device as i64,
                        extracted.inode as i64,
                        extracted.content_hash.as_slice(),
                        extracted.info_json.as_deref(),
                        crate::storage::now_secs()
                    ],
                )?;
                tx.last_insert_rowid()
            };

            let mut new_seg_ids = Vec::with_capacity(extracted.segments.len());
            {
                let mut seg_stmt = tx.prepare(
                    "INSERT INTO segments(file_id, kind, modality, loc, loc_end, title, symbols, excerpt, body, ocr_text, vector_slot, active)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, 1)",
                )?;
                for (idx, seg) in extracted.segments.iter().enumerate() {
                    let slot = slot_map[idx].map(|s| s as i64);
                    seg_stmt.execute(rusqlite::params![
                        file_id,
                        &seg.kind,
                        seg.modality.as_str(),
                        seg.loc,
                        seg.loc_end,
                        &seg.title,
                        &seg.symbols,
                        &seg.excerpt,
                        &seg.body,
                        &seg.ocr_text,
                        slot
                    ])?;
                    new_seg_ids.push(tx.last_insert_rowid());
                }
            }

            if !extracted.symbols.is_empty() {
                let mut sym_stmt = tx.prepare(
                    "INSERT INTO symbols(file_id, segment_id, name, kind, scope, line)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                )?;
                for (seg_idx, sym) in &extracted.symbols {
                    if let Some(&seg_id) = new_seg_ids.get(*seg_idx) {
                        sym_stmt.execute(rusqlite::params![
                            file_id,
                            seg_id,
                            &sym.name,
                            &sym.kind,
                            &sym.scope,
                            sym.line as i64
                        ])?;
                    }
                }
            }

            // Append & fsync vectors BEFORE committing SQLite transaction!
            if !active_indices.is_empty() {
                let mut batch: Vec<(i64, i64, Modality, Vec<f32>)> =
                    Vec::with_capacity(active_indices.len());
                for (k, &seg_idx) in active_indices.iter().enumerate() {
                    batch.push((
                        new_seg_ids[seg_idx],
                        file_id,
                        extracted.segments[seg_idx].modality,
                        embeddings[k].clone(),
                    ));
                }
                let assigned = self.vectors.append_batch(&batch)?;
                debug_assert_eq!(assigned.first().copied(), Some(base_slot));
            }

            tx.execute(
                "INSERT INTO meta(key, value) VALUES ('vector_watermark', ?1)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                rusqlite::params![new_watermark.to_string()],
            )?;
            tx.execute(
                "INSERT INTO commit_log(op, state, vector_watermark, created_at) VALUES ('upsert', 'committed', ?1, ?2)",
                rusqlite::params![new_watermark as i64, crate::storage::now_secs()],
            )?;
            tx.commit()?;
            (file_id, new_seg_ids, old_seg_ids, old_slots)
        };

        let _ = file_id;
        // Deactivate any previous vector slots & update Tantivy BM25F.
        if !old_slots.is_empty() {
            self.vectors.deactivate_slots(&old_slots)?;
        }
        if !old_seg_ids.is_empty() {
            self.lexical.delete_segments(&old_seg_ids)?;
        }
        let mut new_records = Vec::with_capacity(new_seg_ids.len());
        for seg_id in &new_seg_ids {
            if let Some(rec) = self.store.load_segment(*seg_id)? {
                new_records.push(rec);
            }
        }
        self.lexical.upsert_segments(&new_records)?;
        self.lexical.commit()?;

        // Clean up temporary rendered pages / extracted WAVs / video frames.
        for tmp in extracted.temp_files {
            let _ = fs::remove_file(tmp);
        }

        Ok((true, false, false, new_seg_ids.len()))
    }

    /// Remove a deleted file cleanly from SQLite, VectorStore, and Tantivy.
    pub fn remove_path(&mut self, path: &Path) -> Result<bool> {
        let canonical = canonicalize_nfc(path);
        let Some(existing) = self.store.find_file_by_path_or_inode(&canonical, 0, 0)? else {
            return Ok(false);
        };
        let (seg_ids, slots) = self.store.delete_file(existing.id)?;
        if !slots.is_empty() {
            self.vectors.deactivate_slots(&slots)?;
        }
        if !seg_ids.is_empty() {
            self.lexical.delete_segments(&seg_ids)?;
            self.lexical.commit()?;
        }
        Ok(true)
    }

    /// Index an entire folder safely (handling symlink loops, iCloud placeholders, renames,
    /// and pruning files deleted from disk).
    pub fn index_folder(&mut self, root: &Path) -> Result<IndexReport> {
        let start = std::time::Instant::now();
        let files = walk_files_safe(root);
        let mut report = IndexReport {
            files_scanned: files.len(),
            ..Default::default()
        };

        let mut present_canonical: HashSet<String> = HashSet::with_capacity(files.len());
        for path in &files {
            present_canonical.insert(canonicalize_nfc(path));
            match self.index_file(path) {
                Ok((indexed, renamed, skipped, segs)) => {
                    if indexed {
                        report.files_indexed += 1;
                        report.segments_written += segs;
                    } else if renamed {
                        report.files_renamed_in_place += 1;
                    } else if skipped {
                        report.files_skipped_unchanged += 1;
                    }
                }
                Err(_) => {
                    // Individual unreadable/corrupt files are skipped without aborting the folder.
                }
            }
        }

        // Prune previously indexed files under `root` that no longer exist on disk.
        let root_canonical = canonicalize_nfc(root);
        let tracked = self.store.list_tracked_paths_under(&root_canonical)?;
        for (fid, cpath) in tracked {
            if !present_canonical.contains(&cpath) && !Path::new(&cpath).exists() {
                let (seg_ids, slots) = self.store.delete_file(fid)?;
                if !slots.is_empty() {
                    self.vectors.deactivate_slots(&slots)?;
                }
                if !seg_ids.is_empty() {
                    self.lexical.delete_segments(&seg_ids)?;
                    self.lexical.commit()?;
                }
                report.files_removed += 1;
            }
        }

        report.elapsed_secs = start.elapsed().as_secs_f64();
        Ok(report)
    }

    /// Hybrid calibrated search with optional second-stage multimodal reranking.
    pub fn search(
        &mut self,
        query: &str,
        kinds_filter: Option<&HashSet<FileKind>>,
        limit: usize,
    ) -> Result<SearchResponse> {
        let is_code = kinds_filter.is_some_and(|k| k.len() == 1 && k.contains(&FileKind::Code))
            || is_exact_or_identifier_query(query);
        let q_vec = self.embedder.embed_query(query, is_code)?;
        self.search_with_vector(query, &q_vec, kinds_filter, limit)
    }

    pub fn search_with_vector(
        &mut self,
        query: &str,
        query_vec: &[f32],
        kinds_filter: Option<&HashSet<FileKind>>,
        limit: usize,
    ) -> Result<SearchResponse> {
        let dense_hits = self.vectors.search(
            query_vec,
            self.config.vector_mode,
            self.config.binary_candidates,
            self.config.sq8_candidates,
            self.config.sq8_candidates.max(limit * 4),
        )?;
        let lexical_hits = self
            .lexical
            .search_bm25f(query, self.config.lexical_candidates)?;

        // Optional second-stage multimodal reranker over top-K first-stage candidates.
        let mut reranker_map: Option<HashMap<i64, f64>> = None;
        if self.config.rerank_top_k > 0 {
            let first_pass = fuse_and_rank(
                query,
                &dense_hits,
                &lexical_hits,
                &self.store,
                &self.calibration,
                &self.config,
                kinds_filter,
                None,
                self.config.rerank_top_k,
            )?;
            let mut rerank_items = Vec::with_capacity(first_pass.hits.len());
            for h in &first_pass.hits {
                let img = if matches!(h.file_kind, FileKind::Image | FileKind::Screenshot) {
                    Some(h.path.clone())
                } else {
                    None
                };
                rerank_items.push((h.segment_id, format!("{} {}", h.title, h.excerpt), img));
            }
            if !rerank_items.is_empty() {
                let scores = self.embedder.rerank(query, &rerank_items)?;
                if !scores.is_empty() {
                    reranker_map = Some(scores);
                }
            }
        }

        fuse_and_rank(
            query,
            &dense_hits,
            &lexical_hits,
            &self.store,
            &self.calibration,
            &self.config,
            kinds_filter,
            reranker_map.as_ref(),
            limit,
        )
    }

    /// Run faithful DigUp baseline on the same index for head-to-head benchmarking.
    pub fn search_digup_baseline(&mut self, query: &str, limit: usize) -> Result<Vec<BaselineHit>> {
        let q_vec = self.embedder.embed_query(query, false)?;
        search_digup_baseline(query, &q_vec, &self.store, &self.vectors, limit)
    }

    pub fn compact(&mut self) -> Result<usize> {
        let mapping = self.vectors.compact()?;
        let new_wm = self.vectors.len();
        self.store
            .update_vector_slots_after_compact(&mapping, new_wm)?;
        Ok(mapping.len())
    }

    pub fn stats(&self) -> Result<(IndexStats, VectorStoreStats)> {
        Ok((self.store.stats()?, self.vectors.stats()))
    }
}
