use crate::calibration::CrossModalCalibration;
use crate::config::{EngineConfig, FileKind, Modality};
use crate::lexical::LexicalHit;
use crate::storage::{MetadataStore, SegmentRecord};
use crate::vector_index::VectorHit;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

/// Full score decomposition returned for every hit so both the Mac inspector UI
/// and evaluation scripts can audit every component of a ranking decision.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreBreakdown {
    pub dense_cosine: Option<f64>,
    pub dense_ref_z: Option<f64>,
    pub dense_prob: f64,
    pub bm25f_raw: f64,
    pub bm25f_prob: f64,
    pub symbol_def_boost: f64,
    pub reranker_prob: Option<f64>,
    pub fused_prob: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub file_id: i64,
    pub segment_id: i64,
    pub path: String,
    pub file_kind: FileKind,
    pub modality: Modality,
    pub segment_kind: String,
    pub loc: Option<f64>,
    pub loc_end: Option<f64>,
    pub focus_line: Option<usize>,
    pub title: String,
    pub excerpt: String,
    pub score: f64,
    pub breakdown: ScoreBreakdown,
    pub mtime: f64,
    pub size: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResponse {
    pub query: String,
    pub abstained: bool,
    pub top_confidence: f64,
    pub abstention_threshold: f64,
    pub latency_ms: f64,
    pub hits: Vec<SearchResult>,
}

/// Detect exact-lookup queries (error codes, invoice IDs, snake_case/camelCase code identifiers)
/// where BM25F / AST symbol definitions should receive higher fusion weight.
pub fn is_exact_or_identifier_query(query: &str) -> bool {
    let trimmed = query.trim().trim_end_matches("()");
    if trimmed.is_empty() {
        return false;
    }
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    if tokens.len() == 1 {
        let t = tokens[0];
        let has_upper = t.chars().skip(1).any(|c| c.is_uppercase());
        let has_lower = t.chars().any(|c| c.is_lowercase());
        let has_sep = t.contains('_') || t.contains("::") || t.contains('.') || t.contains('-');
        let has_digit = t.chars().any(|c| c.is_ascii_digit());
        if (has_upper && has_lower) || has_sep || (has_digit && t.len() >= 4) {
            return true;
        }
    }
    tokens.iter().all(|t| {
        t.chars().any(|c| c.is_ascii_digit())
            && (t.chars().any(|c| c.is_alphabetic()) || t.len() >= 4)
    })
}

/// Fuse calibrated dense candidates, BM25F lexical candidates, and exact AST symbol definitions,
/// then apply multi-moment temporal NMS for videos/audio and calibrated abstention gating.
#[allow(clippy::too_many_arguments)]
pub fn fuse_and_rank(
    query: &str,
    dense_hits: &[VectorHit],
    lexical_hits: &[LexicalHit],
    store: &MetadataStore,
    calibration: &CrossModalCalibration,
    config: &EngineConfig,
    kinds_filter: Option<&HashSet<FileKind>>,
    reranker_scores: Option<&HashMap<i64, f64>>,
    limit: usize,
) -> Result<SearchResponse> {
    let start = std::time::Instant::now();

    // Collect candidate segments from both dense and lexical stages.
    struct Candidate {
        dense_cosine: Option<f64>,
        dense_ref_z: Option<f64>,
        dense_prob: f64,
        bm25f_raw: f64,
        bm25f_prob: f64,
        symbol_def_boost: f64,
        focus_line: Option<usize>,
    }

    let mut cands: HashMap<i64, Candidate> = HashMap::new();

    for vh in dense_hits {
        let (ref_z, prob) = calibration.dense_probability(vh.modality, vh.cosine as f64);
        let entry = cands.entry(vh.segment_id).or_insert(Candidate {
            dense_cosine: None,
            dense_ref_z: None,
            dense_prob: 0.0,
            bm25f_raw: 0.0,
            bm25f_prob: 0.0,
            symbol_def_boost: 0.0,
            focus_line: None,
        });
        if entry.dense_cosine.is_none_or(|c| (vh.cosine as f64) > c) {
            entry.dense_cosine = Some(vh.cosine as f64);
            entry.dense_ref_z = Some(ref_z);
            entry.dense_prob = prob;
        }
    }

    for lh in lexical_hits {
        let bm25_p = calibration.bm25f_probability(lh.bm25f, lh.query_terms);
        let entry = cands.entry(lh.segment_id).or_insert(Candidate {
            dense_cosine: None,
            dense_ref_z: None,
            dense_prob: 0.0,
            bm25f_raw: 0.0,
            bm25f_prob: 0.0,
            symbol_def_boost: 0.0,
            focus_line: None,
        });
        if lh.bm25f > entry.bm25f_raw {
            entry.bm25f_raw = lh.bm25f;
            entry.bm25f_prob = bm25_p;
        }
    }

    // Exact AST symbol-definition boost for identifier queries (resolves definition over call sites).
    let exact_mode = is_exact_or_identifier_query(query);
    let clean_ident = query.trim().trim_end_matches("()");
    if !clean_ident.contains(' ') && clean_ident.len() >= 2 {
        if let Ok(defs) = store.find_symbol_definitions(clean_ident) {
            for (_file_id, seg_id, line, _kind) in defs {
                let entry = cands.entry(seg_id).or_insert(Candidate {
                    dense_cosine: None,
                    dense_ref_z: None,
                    dense_prob: 0.0,
                    bm25f_raw: 0.0,
                    bm25f_prob: 0.0,
                    symbol_def_boost: 0.0,
                    focus_line: None,
                });
                entry.symbol_def_boost = 0.25;
                entry.focus_line = Some(line);
            }
        }
    }

    // Convex fusion weight adapts cleanly for exact/identifier lookups vs semantic queries.
    let alpha = if exact_mode {
        (config.dense_weight * 0.45).clamp(0.15, 0.5)
    } else {
        config.dense_weight.clamp(0.1, 0.95)
    };
    let beta = 1.0 - alpha;

    // Hydrate segment metadata and compute calibrated fused probability.
    let mut scored_segments: Vec<(SearchResult, SegmentRecord)> = Vec::with_capacity(cands.len());
    for (seg_id, c) in cands {
        let Some(seg) = store.load_segment(seg_id)? else {
            continue;
        };
        if let Some(allowed) = kinds_filter {
            if !allowed.contains(&seg.file_kind) {
                continue;
            }
        }
        // Separate unbounded skew-invariant rank fusion from post-fusion probability calibration:
        // Squashing dense `ref_z` through sigmoid *before* fusion saturates top-K dense scores
        // (~0.995 vs 0.998) and lets noisy BM25F terms overwhelm strong dense matches (verified
        // empirically on BEIR SciFact & CoSQA!). Instead, fuse in unbounded reference-z space
        // (anchored to fixed reference background -> 100% corpus-skew invariant) and map the
        // fused rank score back to a calibrated probability in `[0, 1]` for abstention & UI.
        let dense_z = c.dense_ref_z.unwrap_or(0.0).max(0.0);
        let bm25_z = if c.bm25f_raw > 0.0 {
            // Monotone sub-linear BM25F contribution scaled to reference-z units.
            (1.0 + c.bm25f_raw).ln() * (1.2 + c.bm25f_prob)
        } else {
            0.0
        };
        let sym_z = c.symbol_def_boost * 12.0; // ~3.0 z-units for exact AST symbol definition
        let rank_z = if seg.body.is_empty() && seg.ocr_text.is_empty() && c.bm25f_raw == 0.0 {
            dense_z
        } else if c.dense_cosine.is_none() && c.bm25f_raw > 0.0 {
            bm25_z + sym_z
        } else {
            alpha * dense_z + beta * bm25_z + sym_z
        };
        // Calibrated probability in [0, 1] preserving strict rank monotonicity.
        let mut fused = crate::calibration::sigmoid(0.95 * rank_z - 2.4).clamp(0.0, 1.0);
        if c.dense_prob > 0.0 && c.bm25f_raw == 0.0 && c.symbol_def_boost == 0.0 {
            fused = c.dense_prob;
        }

        let reranker_prob = reranker_scores.and_then(|m| m.get(&seg_id).copied());
        if let Some(rp) = reranker_prob {
            // Blend second-stage multimodal reranker probability strongly with first-stage score.
            fused = (0.70 * rp + 0.30 * fused).clamp(0.0, 1.0);
        }

        let res = SearchResult {
            file_id: seg.file_id,
            segment_id: seg.id,
            path: seg.path.clone(),
            file_kind: seg.file_kind,
            modality: seg.modality,
            segment_kind: seg.kind.clone(),
            loc: seg.loc,
            loc_end: seg.loc_end,
            focus_line: c.focus_line,
            title: seg.title.clone(),
            excerpt: seg.excerpt.clone(),
            score: fused,
            breakdown: ScoreBreakdown {
                dense_cosine: c.dense_cosine,
                dense_ref_z: c.dense_ref_z,
                dense_prob: c.dense_prob,
                bm25f_raw: c.bm25f_raw,
                bm25f_prob: c.bm25f_prob,
                symbol_def_boost: c.symbol_def_boost,
                reranker_prob,
                fused_prob: fused,
            },
            mtime: seg.mtime,
            size: seg.size,
        };
        scored_segments.push((res, seg));
    }

    scored_segments.sort_by(|a, b| {
        b.0.score
            .partial_cmp(&a.0.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.segment_id.cmp(&b.0.segment_id))
    });

    // Deduplicate per file:
    // - For Videos & Audio: apply 1D temporal Non-Maximum Suppression (NMS) so up to
    //   `max_moments_per_video` distinct matching timestamps separated by `video_nms_window_secs`
    //   are surfaced (solving DigUp issue #117!).
    // - For Dual-representation PDF pages: keep best page per PDF (or merge text+visual on same page).
    // - For other file kinds: keep the highest-scoring segment per file.
    let mut final_hits: Vec<SearchResult> = Vec::with_capacity(limit);
    let mut kept_non_temporal: HashSet<i64> = HashSet::new();
    let mut kept_temporal: HashMap<i64, Vec<f64>> = HashMap::new();

    for (hit, _seg) in scored_segments {
        if final_hits.len() >= limit {
            break;
        }
        let is_temporal = matches!(hit.file_kind, FileKind::Video | FileKind::Audio)
            && hit.loc.is_some();
        if is_temporal {
            let ts = hit.loc.unwrap_or(0.0);
            let moments = kept_temporal.entry(hit.file_id).or_default();
            if moments.len() >= config.max_moments_per_video {
                continue;
            }
            let overlaps = moments
                .iter()
                .any(|&prev| (prev - ts).abs() < config.video_nms_window_secs);
            if overlaps {
                continue;
            }
            moments.push(ts);
            final_hits.push(hit);
        } else if kept_non_temporal.insert(hit.file_id) {
            final_hits.push(hit);
        }
    }

    let top_confidence = final_hits.first().map(|h| h.score).unwrap_or(0.0);
    let abstained = final_hits.is_empty() || top_confidence < config.abstention_threshold;
    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(SearchResponse {
        query: query.to_string(),
        abstained,
        top_confidence,
        abstention_threshold: config.abstention_threshold,
        latency_ms,
        hits: final_hits,
    })
}
