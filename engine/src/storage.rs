use crate::config::{FileKind, Modality, ModelSpec};
use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const SCHEMA_VERSION: i64 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileRecord {
    pub id: i64,
    pub path: String,
    pub canonical_path: String,
    pub kind: FileKind,
    pub size: i64,
    pub mtime: f64,
    pub device: u64,
    pub inode: u64,
    pub content_hash: [u8; 32],
    pub state: String,
    pub detail: Option<String>,
    pub info_json: Option<String>,
    pub indexed_at: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewSegment {
    pub kind: String,
    pub modality: Modality,
    pub loc: Option<f64>,
    pub loc_end: Option<f64>,
    pub title: String,
    pub symbols: String,
    pub excerpt: String,
    pub body: String,
    pub ocr_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentRecord {
    pub id: i64,
    pub file_id: i64,
    pub path: String,
    pub file_kind: FileKind,
    pub kind: String,
    pub modality: Modality,
    pub loc: Option<f64>,
    pub loc_end: Option<f64>,
    pub title: String,
    pub symbols: String,
    pub excerpt: String,
    pub body: String,
    pub ocr_text: String,
    pub vector_slot: Option<u64>,
    pub mtime: f64,
    pub size: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolDef {
    pub name: String,
    pub kind: String,
    pub scope: String,
    pub line: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexStats {
    pub files_total: i64,
    pub files_done: i64,
    pub segments_active: i64,
    pub symbols_total: i64,
    pub vector_watermark: u64,
    pub model_fingerprint: String,
}

pub struct MetadataStore {
    db_path: PathBuf,
    conn: Connection,
}

impl MetadataStore {
    pub fn open(dir: &Path, model: &ModelSpec) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let db_path = dir.join("fathom.sqlite");
        let conn = Connection::open(&db_path)
            .with_context(|| format!("opening SQLite index at {}", db_path.display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = FULL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 10000;
             PRAGMA temp_store = MEMORY;",
        )?;
        let mut store = Self { db_path, conn };
        store.migrate(model)?;
        Ok(store)
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    pub fn conn_mut(&mut self) -> &mut Connection {
        &mut self.conn
    }

    fn migrate(&mut self, model: &ModelSpec) -> Result<()> {
        let user_ver: i64 = self
            .conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))?;
        if user_ver > SCHEMA_VERSION {
            bail!(
                "index schema version {} is newer than supported version {}",
                user_ver,
                SCHEMA_VERSION
            );
        }
        if user_ver == 0 {
            self.conn.execute_batch(&format!(
                "BEGIN IMMEDIATE;
                 CREATE TABLE meta (
                     key TEXT PRIMARY KEY,
                     value TEXT NOT NULL
                 );
                 CREATE TABLE files (
                     id INTEGER PRIMARY KEY,
                     path TEXT NOT NULL UNIQUE,
                     canonical_path TEXT NOT NULL,
                     kind TEXT NOT NULL,
                     size INTEGER NOT NULL,
                     mtime REAL NOT NULL,
                     device INTEGER NOT NULL,
                     inode INTEGER NOT NULL,
                     content_hash BLOB NOT NULL,
                     state TEXT NOT NULL DEFAULT 'pending',
                     detail TEXT,
                     info_json TEXT,
                     indexed_at REAL NOT NULL
                 );
                 CREATE INDEX idx_files_dev_ino ON files(device, inode);
                 CREATE INDEX idx_files_canonical ON files(canonical_path);
                 CREATE TABLE segments (
                     id INTEGER PRIMARY KEY,
                     file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
                     kind TEXT NOT NULL,
                     modality TEXT NOT NULL,
                     loc REAL,
                     loc_end REAL,
                     title TEXT NOT NULL DEFAULT '',
                     symbols TEXT NOT NULL DEFAULT '',
                     excerpt TEXT NOT NULL DEFAULT '',
                     body TEXT NOT NULL DEFAULT '',
                     ocr_text TEXT NOT NULL DEFAULT '',
                     vector_slot INTEGER,
                     active INTEGER NOT NULL DEFAULT 1
                 );
                 CREATE INDEX idx_segments_file ON segments(file_id);
                 CREATE INDEX idx_segments_slot ON segments(vector_slot);
                 CREATE TABLE symbols (
                     id INTEGER PRIMARY KEY,
                     file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
                     segment_id INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
                     name TEXT NOT NULL,
                     kind TEXT NOT NULL,
                     scope TEXT NOT NULL DEFAULT '',
                     line INTEGER NOT NULL
                 );
                 CREATE INDEX idx_symbols_name ON symbols(name);
                 CREATE INDEX idx_symbols_file ON symbols(file_id);
                 CREATE TABLE commit_log (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     op TEXT NOT NULL,
                     state TEXT NOT NULL,
                     vector_watermark INTEGER NOT NULL,
                     created_at REAL NOT NULL
                 );
                 INSERT INTO meta(key, value) VALUES ('model_fingerprint', '{}');
                 INSERT INTO meta(key, value) VALUES ('vector_watermark', '0');
                 PRAGMA user_version = {};
                 COMMIT;",
                model.fingerprint().replace('\'', "''"),
                SCHEMA_VERSION
            ))?;
        } else if let Some(stored_fp) = self.get_meta("model_fingerprint")? {
            if stored_fp != model.fingerprint() {
                bail!(
                    "model fingerprint mismatch: index has '{}', requested '{}'. Re-index or pick matching profile.",
                    stored_fp,
                    model.fingerprint()
                );
            }
        }
        Ok(())
    }

    pub fn get_meta(&self, key: &str) -> Result<Option<String>> {
        self.conn
            .query_row("SELECT value FROM meta WHERE key = ?1", [key], |r| r.get(0))
            .optional()
            .map_err(Into::into)
    }

    pub fn set_meta(&self, key: &str, value: &str) -> Result<()> {
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }

    pub fn vector_watermark(&self) -> Result<u64> {
        let v = self
            .get_meta("vector_watermark")?
            .unwrap_or_else(|| "0".to_string());
        Ok(v.parse::<u64>().unwrap_or(0))
    }

    pub fn integrity_check(&self) -> Result<()> {
        let res: String = self
            .conn
            .query_row("PRAGMA integrity_check", [], |r| r.get(0))?;
        if res != "ok" {
            bail!("SQLite integrity_check failed: {}", res);
        }
        Ok(())
    }

    /// Look up a file by canonical path or by `(device, inode)` to detect renames/moves without re-embedding!
    pub fn find_file_by_path_or_inode(
        &self,
        canonical_path: &str,
        device: u64,
        inode: u64,
    ) -> Result<Option<FileRecord>> {
        let by_path = self
            .conn
            .query_row(
                "SELECT id, path, canonical_path, kind, size, mtime, device, inode, content_hash, state, detail, info_json, indexed_at
                 FROM files WHERE canonical_path = ?1",
                params![canonical_path],
                Self::row_to_file,
            )
            .optional()?;
        if by_path.is_some() {
            return Ok(by_path);
        }
        if inode != 0 {
            return self
                .conn
                .query_row(
                    "SELECT id, path, canonical_path, kind, size, mtime, device, inode, content_hash, state, detail, info_json, indexed_at
                     FROM files WHERE device = ?1 AND inode = ?2",
                    params![device as i64, inode as i64],
                    Self::row_to_file,
                )
                .optional()
                .map_err(Into::into);
        }
        Ok(None)
    }

    fn row_to_file(row: &rusqlite::Row<'_>) -> rusqlite::Result<FileRecord> {
        let hash_vec: Vec<u8> = row.get(8)?;
        let mut content_hash = [0u8; 32];
        if hash_vec.len() == 32 {
            content_hash.copy_from_slice(&hash_vec);
        }
        Ok(FileRecord {
            id: row.get(0)?,
            path: row.get(1)?,
            canonical_path: row.get(2)?,
            kind: FileKind::from_str_lossy(&row.get::<_, String>(3)?),
            size: row.get(4)?,
            mtime: row.get(5)?,
            device: row.get::<_, i64>(6)? as u64,
            inode: row.get::<_, i64>(7)? as u64,
            content_hash,
            state: row.get(9)?,
            detail: row.get(10)?,
            info_json: row.get(11)?,
            indexed_at: row.get(12)?,
        })
    }

    /// Rename a tracked file in-place when `(device, inode)` and `content_hash` match — zero re-embedding!
    pub fn update_file_path(
        &mut self,
        file_id: i64,
        new_path: &str,
        new_canonical: &str,
        mtime: f64,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE files SET path = ?1, canonical_path = ?2, mtime = ?3, indexed_at = ?4 WHERE id = ?5",
            params![new_path, new_canonical, mtime, now_secs(), file_id],
        )?;
        Ok(())
    }

    /// Return all active vector slots owned by `file_id` (for tombstoning on delete/update).
    pub fn vector_slots_for_file(&self, file_id: i64) -> Result<Vec<u64>> {
        let mut stmt = self
            .conn
            .prepare("SELECT vector_slot FROM segments WHERE file_id = ?1 AND vector_slot IS NOT NULL AND active = 1")?;
        let rows = stmt
            .query_map([file_id], |r| Ok(r.get::<_, i64>(0)? as u64))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn segment_ids_for_file(&self, file_id: i64) -> Result<Vec<i64>> {
        let mut stmt = self
            .conn
            .prepare("SELECT id FROM segments WHERE file_id = ?1")?;
        let rows = stmt
            .query_map([file_id], |r| r.get::<_, i64>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Delete a file and cascade its segments/symbols; returns old `(segment_ids, vector_slots)`.
    pub fn delete_file(&mut self, file_id: i64) -> Result<(Vec<i64>, Vec<u64>)> {
        let seg_ids = self.segment_ids_for_file(file_id)?;
        let slots = self.vector_slots_for_file(file_id)?;
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute("DELETE FROM files WHERE id = ?1", [file_id])?;
        tx.commit()?;
        Ok((seg_ids, slots))
    }

    /// Atomically upsert a file, its segments, its symbol definitions, and advance `vector_watermark`.
    /// Returns `(file_id, new_segment_ids, old_segment_ids_to_remove_from_fts, old_slots_to_deactivate)`.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_file_atomic(
        &mut self,
        path: &str,
        canonical_path: &str,
        kind: FileKind,
        size: i64,
        mtime: f64,
        device: u64,
        inode: u64,
        content_hash: &[u8; 32],
        info_json: Option<&str>,
        segments: &[NewSegment],
        vector_slots: &[Option<u64>],
        symbols: &[(usize, SymbolDef)], // (segment_index, symbol)
        new_vector_watermark: u64,
    ) -> Result<(i64, Vec<i64>, Vec<i64>, Vec<u64>)> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;

        // Check for existing file at this canonical path or path.
        let existing_id: Option<i64> = tx
            .query_row(
                "SELECT id FROM files WHERE canonical_path = ?1 OR path = ?2",
                params![canonical_path, path],
                |r| r.get(0),
            )
            .optional()?;

        let mut old_seg_ids = Vec::new();
        let mut old_slots = Vec::new();
        if let Some(eid) = existing_id {
            {
                let mut stmt = tx.prepare(
                    "SELECT id, vector_slot FROM segments WHERE file_id = ?1",
                )?;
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
                params![
                    path,
                    canonical_path,
                    kind.as_str(),
                    size,
                    mtime,
                    device as i64,
                    inode as i64,
                    content_hash.as_slice(),
                    info_json,
                    now_secs(),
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
                params![
                    path,
                    canonical_path,
                    kind.as_str(),
                    size,
                    mtime,
                    device as i64,
                    inode as i64,
                    content_hash.as_slice(),
                    info_json,
                    now_secs()
                ],
            )?;
            tx.last_insert_rowid()
        };

        let mut new_seg_ids = Vec::with_capacity(segments.len());
        {
            let mut seg_stmt = tx.prepare(
                "INSERT INTO segments(file_id, kind, modality, loc, loc_end, title, symbols, excerpt, body, ocr_text, vector_slot, active)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, 1)",
            )?;
            for (idx, seg) in segments.iter().enumerate() {
                let slot = vector_slots.get(idx).copied().flatten().map(|s| s as i64);
                seg_stmt.execute(params![
                    file_id,
                    seg.kind,
                    seg.modality.as_str(),
                    seg.loc,
                    seg.loc_end,
                    seg.title,
                    seg.symbols,
                    seg.excerpt,
                    seg.body,
                    seg.ocr_text,
                    slot
                ])?;
                new_seg_ids.push(tx.last_insert_rowid());
            }
        }

        if !symbols.is_empty() {
            let mut sym_stmt = tx.prepare(
                "INSERT INTO symbols(file_id, segment_id, name, kind, scope, line)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            )?;
            for (seg_idx, sym) in symbols {
                if let Some(&seg_id) = new_seg_ids.get(*seg_idx) {
                    sym_stmt.execute(params![
                        file_id,
                        seg_id,
                        sym.name,
                        sym.kind,
                        sym.scope,
                        sym.line as i64
                    ])?;
                }
            }
        }

        tx.execute(
            "INSERT INTO meta(key, value) VALUES ('vector_watermark', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![new_vector_watermark.to_string()],
        )?;
        tx.execute(
            "INSERT INTO commit_log(op, state, vector_watermark, created_at) VALUES ('upsert', 'committed', ?1, ?2)",
            params![new_vector_watermark as i64, now_secs()],
        )?;

        tx.commit()?;
        Ok((file_id, new_seg_ids, old_seg_ids, old_slots))
    }

    pub fn update_vector_slots_after_compact(
        &mut self,
        mapping: &[(i64, u64)],
        new_watermark: u64,
    ) -> Result<()> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        {
            let mut stmt =
                tx.prepare("UPDATE segments SET vector_slot = ?1 WHERE id = ?2")?;
            for &(seg_id, slot) in mapping {
                stmt.execute(params![slot as i64, seg_id])?;
            }
        }
        tx.execute(
            "INSERT INTO meta(key, value) VALUES ('vector_watermark', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![new_watermark.to_string()],
        )?;
        tx.execute(
            "INSERT INTO commit_log(op, state, vector_watermark, created_at) VALUES ('compact', 'committed', ?1, ?2)",
            params![new_watermark as i64, now_secs()],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn load_segment(&self, segment_id: i64) -> Result<Option<SegmentRecord>> {
        self.conn
            .query_row(
                "SELECT s.id, s.file_id, f.path, f.kind, s.kind, s.modality, s.loc, s.loc_end,
                        s.title, s.symbols, s.excerpt, s.body, s.ocr_text, s.vector_slot, f.mtime, f.size
                 FROM segments s JOIN files f ON f.id = s.file_id
                 WHERE s.id = ?1",
                [segment_id],
                Self::row_to_segment,
            )
            .optional()
            .map_err(Into::into)
    }

    pub fn load_all_active_segments(&self) -> Result<Vec<SegmentRecord>> {
        let mut stmt = self.conn.prepare(
            "SELECT s.id, s.file_id, f.path, f.kind, s.kind, s.modality, s.loc, s.loc_end,
                    s.title, s.symbols, s.excerpt, s.body, s.ocr_text, s.vector_slot, f.mtime, f.size
             FROM segments s JOIN files f ON f.id = s.file_id
             WHERE s.active = 1
             ORDER BY s.id",
        )?;
        let rows = stmt
            .query_map([], Self::row_to_segment)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    fn row_to_segment(row: &rusqlite::Row<'_>) -> rusqlite::Result<SegmentRecord> {
        Ok(SegmentRecord {
            id: row.get(0)?,
            file_id: row.get(1)?,
            path: row.get(2)?,
            file_kind: FileKind::from_str_lossy(&row.get::<_, String>(3)?),
            kind: row.get(4)?,
            modality: Modality::from_str_lossy(&row.get::<_, String>(5)?),
            loc: row.get(6)?,
            loc_end: row.get(7)?,
            title: row.get(8)?,
            symbols: row.get(9)?,
            excerpt: row.get(10)?,
            body: row.get(11)?,
            ocr_text: row.get(12)?,
            vector_slot: row.get::<_, Option<i64>>(13)?.map(|v| v as u64),
            mtime: row.get(14)?,
            size: row.get(15)?,
        })
    }

    /// Exact symbol definition lookup (e.g. `retry_with_backoff` -> exact defining segment & line).
    pub fn find_symbol_definitions(&self, name: &str) -> Result<Vec<(i64, i64, usize, String)>> {
        let mut stmt = self.conn.prepare(
            "SELECT file_id, segment_id, line, kind FROM symbols WHERE lower(name) = lower(?1) LIMIT 32",
        )?;
        let rows = stmt
            .query_map([name], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, i64>(2)? as usize,
                    r.get::<_, String>(3)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn list_tracked_paths_under(&self, root_canonical: &str) -> Result<Vec<(i64, String)>> {
        let prefix = if root_canonical.ends_with('/') {
            root_canonical.to_string()
        } else {
            format!("{}/", root_canonical)
        };
        let upper = format!("{}\u{10FFFF}", prefix);
        let mut stmt = self.conn.prepare(
            "SELECT id, canonical_path FROM files WHERE canonical_path >= ?1 AND canonical_path < ?2",
        )?;
        let rows = stmt
            .query_map(params![prefix, upper], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Verify zero orphaned vectors / segments / symbols against the vector store.
    pub fn verify_no_orphans(&self, vector_store_len: u64) -> Result<()> {
        let orphan_segs: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM segments WHERE file_id NOT IN (SELECT id FROM files)",
            [],
            |r| r.get(0),
        )?;
        if orphan_segs > 0 {
            bail!("found {} orphaned segments without parent file", orphan_segs);
        }
        let orphan_syms: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM symbols WHERE segment_id NOT IN (SELECT id FROM segments)",
            [],
            |r| r.get(0),
        )?;
        if orphan_syms > 0 {
            bail!("found {} orphaned symbols without parent segment", orphan_syms);
        }
        let oob_slots: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM segments WHERE vector_slot IS NOT NULL AND vector_slot >= ?1",
            [vector_store_len as i64],
            |r| r.get(0),
        )?;
        if oob_slots > 0 {
            bail!(
                "found {} segments pointing past vector_store length {}",
                oob_slots,
                vector_store_len
            );
        }
        Ok(())
    }

    pub fn stats(&self) -> Result<IndexStats> {
        let files_total: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM files", [], |r| r.get(0))?;
        let files_done: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM files WHERE state = 'done'",
            [],
            |r| r.get(0),
        )?;
        let segments_active: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM segments WHERE active = 1",
            [],
            |r| r.get(0),
        )?;
        let symbols_total: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM symbols", [], |r| r.get(0))?;
        let vector_watermark = self.vector_watermark()?;
        let model_fingerprint = self
            .get_meta("model_fingerprint")?
            .unwrap_or_default();
        Ok(IndexStats {
            files_total,
            files_done,
            segments_active,
            symbols_total,
            vector_watermark,
            model_fingerprint,
        })
    }
}

pub fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}
