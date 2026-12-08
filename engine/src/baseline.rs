use crate::config::{FileKind, Modality};
use crate::lexical::normalize_text;
use crate::storage::MetadataStore;
use crate::vector_index::VectorStore;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

/// Faithful reproduction of ARahim3/DigUp's baseline ranking pipeline (`Searcher.swift`):
/// 1. Brute-force fp16 cosine similarity over every vector in the index.
/// 2. Live-corpus modality-mean-centered z-score (`meaning()`), divided by global std dev (floor 0.02).
/// 3. Unweighted word-coverage fraction `pow(coverage, 1.5)` over whitespace-split lowercase words
///    (no CJK bigram tokenization, no BM25F field weighting).
/// 4. Hard gate `z >= 2.0 || coverage >= 0.5`, fused via `meaningWeight * max(z, 0) + wordsWeight * coverage^1.5`.
/// 5. Single segment per file (no multi-moment temporal NMS).
///
/// Used directly in our ablation & skew-invariance tests so every claim is verified apples-to-apples.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaselineHit {
    pub file_id: i64,
    pub segment_id: i64,
    pub path: String,
    pub file_kind: FileKind,
    pub loc: Option<f64>,
    pub score: f64,
    pub z: f64,
    pub cosine: f64,
    pub coverage: f64,
}

const STOPWORDS: &[&str] = &[
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "and", "or", "my", "me",
    "that", "this", "from", "about", "where", "what", "which", "who", "when", "is", "was",
    "are", "were", "be", "it", "its", "some", "any", "find", "show", "file", "files", "photo",
    "photos", "picture", "image", "images", "screenshot", "screenshots", "video", "videos",
    "pdf", "document", "documents", "recording",
];

fn digup_terms(query: &str) -> Vec<String> {
    let norm = normalize_text(query).to_lowercase();
    let stop: HashSet<&str> = STOPWORDS.iter().copied().collect();
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for part in norm.split(|c: char| !c.is_alphanumeric()) {
        if part.chars().count() >= 2 && !stop.contains(part) && seen.insert(part.to_string()) {
            out.push(part.to_string());
        }
    }
    out
}

fn digup_is_lookup(terms: &[String]) -> bool {
    !terms.is_empty()
        && terms.iter().all(|t| {
            t.chars().any(|c| c.is_ascii_digit())
                && (t.chars().any(|c| c.is_alphabetic()) || t.len() >= 4)
        })
}

/// Faithful port of `Searcher.meaning()` from DigUp's `Searcher.swift`.
pub fn digup_meaning_scores(scores: &[(f32, Modality)]) -> Vec<f64> {
    if scores.is_empty() {
        return Vec::new();
    }
    let mut sums: HashMap<Modality, f64> = HashMap::new();
    let mut counts: HashMap<Modality, usize> = HashMap::new();
    let mut all_sum = 0.0;
    for &(s, m) in scores {
        *sums.entry(m).or_default() += s as f64;
        *counts.entry(m).or_default() += 1;
        all_sum += s as f64;
    }
    let all_mean = all_sum / (scores.len() as f64);
    let mut means: HashMap<Modality, f64> = HashMap::new();
    for (&m, &cnt) in &counts {
        if cnt >= 20 {
            means.insert(m, sums[&m] / cnt as f64);
        } else {
            means.insert(m, all_mean);
        }
    }
    let centered: Vec<f64> = scores
        .iter()
        .map(|&(s, m)| (s as f64) - means.get(&m).copied().unwrap_or(all_mean))
        .collect();
    let mean = centered.iter().sum::<f64>() / (centered.len() as f64);
    let var = centered
        .iter()
        .map(|&c| (c - mean) * (c - mean))
        .sum::<f64>()
        / (centered.len() as f64);
    let std = var.sqrt().max(0.02);
    centered.into_iter().map(|c| (c - mean) / std).collect()
}

pub fn search_digup_baseline(
    query: &str,
    query_vec: &[f32],
    store: &MetadataStore,
    vectors: &VectorStore,
    limit: usize,
) -> Result<Vec<BaselineHit>> {
    let all_vec = vectors.score_all_exact_fp16(query_vec)?;
    let pairs: Vec<(f32, Modality)> = all_vec.iter().map(|h| (h.cosine, h.modality)).collect();
    let zs = digup_meaning_scores(&pairs);

    // Best segment per file by live z-score.
    let mut best_sem: HashMap<i64, (f64, f64, i64)> = HashMap::new();
    for (hit, &z) in all_vec.iter().zip(zs.iter()) {
        let entry = best_sem
            .entry(hit.file_id)
            .or_insert((f64::NEG_INFINITY, 0.0, hit.segment_id));
        if z > entry.0 {
            *entry = (z, hit.cosine as f64, hit.segment_id);
        }
    }

    // Naive whitespace word coverage (as in DigUp's SQLite FTS5 unicode61 without CJK bigrams).
    let terms = digup_terms(query);
    let mut coverage: HashMap<i64, f64> = HashMap::new();
    let mut best_kw_seg: HashMap<i64, i64> = HashMap::new();
    let active_segs = store.load_all_active_segments()?;
    let seg_map: HashMap<i64, _> = active_segs.iter().map(|s| (s.id, s)).collect();

    if !terms.is_empty() {
        let mut file_texts: HashMap<i64, (String, i64)> = HashMap::new();
        for seg in &active_segs {
            let entry = file_texts
                .entry(seg.file_id)
                .or_insert_with(|| (String::new(), seg.id));
            entry.0.push(' ');
            entry.0.push_str(&seg.path.to_lowercase());
            entry.0.push(' ');
            entry.0.push_str(&seg.body.to_lowercase());
            entry.0.push(' ');
            entry.0.push_str(&seg.ocr_text.to_lowercase());
        }
        for (file_id, (txt, first_seg)) in file_texts {
            let words: HashSet<&str> = txt
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| !w.is_empty())
                .collect();
            let matched = terms.iter().filter(|t| words.contains(t.as_str())).count();
            if matched > 0 {
                coverage.insert(file_id, matched as f64 / terms.len() as f64);
                best_kw_seg.insert(file_id, first_seg);
            }
        }
    }

    let z_gate = 2.0;
    let word_weight = 2.0;
    let lookup = digup_is_lookup(&terms);
    let (meaning_w, words_w) = if lookup {
        (0.5, word_weight * 2.0)
    } else {
        (1.0, word_weight)
    };

    let mut candidates: HashSet<i64> = HashSet::new();
    for (&fid, &(z, _, _)) in &best_sem {
        if z >= z_gate {
            candidates.insert(fid);
        }
    }
    for (&fid, &cov) in &coverage {
        if cov >= 0.5 {
            candidates.insert(fid);
        }
    }

    let mut out = Vec::new();
    for fid in candidates {
        let (z, cos, sem_seg) = best_sem
            .get(&fid)
            .copied()
            .unwrap_or((0.0, 0.0, *best_kw_seg.get(&fid).unwrap_or(&0)));
        let cov = coverage.get(&fid).copied().unwrap_or(0.0);
        let score = meaning_w * z.max(0.0) + words_w * cov.powf(1.5);
        let seg_id = if z >= z_gate {
            sem_seg
        } else {
            *best_kw_seg.get(&fid).unwrap_or(&sem_seg)
        };
        if let Some(seg) = seg_map.get(&seg_id) {
            out.push(BaselineHit {
                file_id: fid,
                segment_id: seg_id,
                path: seg.path.clone(),
                file_kind: seg.file_kind,
                loc: seg.loc,
                score,
                z,
                cosine: cos,
                coverage: cov,
            });
        }
    }

    out.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.file_id.cmp(&b.file_id))
    });
    out.truncate(limit);
    Ok(out)
}
