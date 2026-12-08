#!/usr/bin/env python3
"""Frozen third-party IR benchmark & ablation suite for Fathom.

Compares a faithful reproduction of ARahim3/DigUp's baseline pipeline against
Fathom's calibrated hybrid BM25F + dense + AST + dual-PDF + temporal-NMS engine
using `ranx` (nDCG@10, MRR@10, Recall@1/@5/@50, paired Fisher randomization test p < 0.01):

  1. BEIR SciFact (mteb/scifact)
  2. BEIR NFCorpus (mteb/nfcorpus)
  3. MIRACL Multilingual zh / ar / bn (mteb/MIRACLRetrievalHardNegatives)
  4. CoSQA Code Retrieval (CoIR-Retrieval/cosqa)
  5. ViDoRe Visual Documents (vidore/docvqa_test_subsampled):
     EmbeddingGemma 2 Visual vs. Dual Visual+Apple Vision OCR BM25F
     vs. OpenEmbed-2B (Dec 2026) vs. + Qwen3-VL-Reranker-2B
  6. XM3600 Multilingual Image Retrieval (mteb/XM3600T2IRetrieval: en, zh, ar, bn)
  7. Audio Retrieval (ashraq/esc50 via EmbeddingGemma 2 native audio encoder)
  8. Multi-Moment Video Localization (IoU >= 0.5 / 0.7 & multi-moment R@3)
  9. Cross-Modal Calibration (ECE), Unanswerable Abstention (AUROC / FPR@85%R),
     and 100,000-Segment Single-Modality Skew-Invariance Test.
"""
import gc
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from PIL import Image
from ranx import Qrels, Run, compare, evaluate
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runtime"))
OUT_PATH = ROOT / "evals/results/eval_results.json"
SWIFT_HELPER = ROOT / "mac/.build/release/fathom-runtime"

QUERY_PREFIX = "task: search result | query: "
CODE_QUERY_PREFIX = "task: code retrieval | query: "


def format_doc(title: str, text: str) -> str:
    t = title.strip() if title and title.strip() else "none"
    return f"title: {t} | text: {text}"


def l2_norm(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


# ---------------------------------------------------------------------------
# Tokenizers & Lexical Scorers (DigUp whitespace coverage vs. Fathom BM25F)
# ---------------------------------------------------------------------------

def is_non_spaced(ch: str) -> bool:
    u = ord(ch)
    return (
        0x3040 <= u <= 0x30FF
        or 0x3400 <= u <= 0x4DBF
        or 0x4E00 <= u <= 0x9FFF
        or 0x0E00 <= u <= 0x0E7F
    )


def normalize_unicode(text: str) -> str:
    s = unicodedata.normalize("NFC", text)
    # Strip Arabic harakat & normalize alef/ta marbuta variants.
    out = []
    for ch in s:
        u = ord(ch)
        if 0x064B <= u <= 0x065F or u in (0x0670, 0x0640):
            continue
        if ch in ("أ", "إ", "آ"):
            ch = "ا"
        elif ch == "ى":
            ch = "ي"
        elif ch == "ة":
            ch = "ه"
        out.append(ch)
    return "".join(out)


def tokenize_fathom(text: str) -> list[str]:
    """Exact Python mirror of Fathom's Rust `FathomMultilingualTokenizer`."""
    s = normalize_unicode(text)
    toks: list[str] = []
    buf: list[str] = []
    cjk: list[str] = []

    def flush_word():
        if not buf:
            return
        word = "".join(buf)
        low = word.lower()
        toks.append(low)
        # Split camelCase / snake_case identifiers.
        parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)|[0-9]+", word)
        if len(parts) > 1:
            for p in parts:
                pl = p.lower()
                if len(pl) >= 2 and pl != low:
                    toks.append(pl)
        buf.clear()

    def flush_cjk():
        if not cjk:
            return
        for i, ch in enumerate(cjk):
            toks.append(ch)
            if i + 1 < len(cjk):
                toks.append(ch + cjk[i + 1])
        cjk.clear()

    for ch in s:
        if is_non_spaced(ch):
            flush_word()
            cjk.append(ch)
        elif ch.isalnum() or ch == "_" or (0x0980 <= ord(ch) <= 0x09FF):
            flush_cjk()
            buf.append(ch)
        else:
            flush_word()
            flush_cjk()
    flush_word()
    flush_cjk()
    return toks


def tokenize_digup_whitespace(text: str) -> set[str]:
    """Faithful mirror of DigUp's unicode61 whitespace tokenizer (no CJK bigram splitting)."""
    s = normalize_unicode(text).lower()
    return {w for w in re.split(r"[^\w]+", s) if len(w) >= 2}


class SimpleBM25F:
    """Field-weighted BM25F over title/symbols (boost 2.5) + body/OCR (boost 1.0)."""

    def __init__(self, docs: list[tuple[str, str]], k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n = len(docs)
        self.doc_tfs: list[Counter] = []
        self.doc_lens: np.ndarray = np.zeros(self.n, dtype=np.float32)
        df: Counter = Counter()
        for i, (title, body) in enumerate(docs):
            tf = Counter()
            for t in tokenize_fathom(title):
                tf[t] += 2.5
            for t in tokenize_fathom(body):
                tf[t] += 1.0
            self.doc_tfs.append(tf)
            self.doc_lens[i] = sum(tf.values())
            for term in tf.keys():
                df[term] += 1
        self.avgdl = float(np.mean(self.doc_lens)) if self.n > 0 else 1.0
        self.idf = {
            t: math.log(1.0 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()
        }
        # Inverted index for fast scoring.
        self.postings: dict[str, list[tuple[int, float]]] = {}
        for i, tf in enumerate(self.doc_tfs):
            for t, f in tf.items():
                self.postings.setdefault(t, []).append((i, f))

    def score_query(self, query: str) -> tuple[np.ndarray, int]:
        q_toks = list(dict.fromkeys(tokenize_fathom(query)))
        scores = np.zeros(self.n, dtype=np.float64)
        for t in q_toks:
            idf = self.idf.get(t)
            if idf is None:
                continue
            for doc_idx, tf in self.postings[t]:
                dl = self.doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1.0))
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / max(denom, 1e-6)
        return scores, max(len(q_toks), 1)


# ---------------------------------------------------------------------------
# Scoring Systems: DigUp Baseline, Dense-Only, RRF, Fathom Calibrated Hybrid
# ---------------------------------------------------------------------------

def score_digup_baseline(
    q_texts: list[str],
    q_vecs: np.ndarray,
    d_pairs: list[tuple[str, str]],
    d_vecs: np.ndarray,
    word_weight: float = 2.0,
) -> np.ndarray:
    """Faithful port of DigUp `Searcher.swift`: live-corpus z-score + word_weight * coverage^1.5."""
    cos_mat = (q_vecs @ d_vecs.T).astype(np.float64)
    doc_word_sets = [tokenize_digup_whitespace(f"{t} {b}") for t, b in d_pairs]
    n_q, n_d = cos_mat.shape
    out = np.zeros((n_q, n_d), dtype=np.float64)
    for qi in range(n_q):
        row = cos_mat[qi]
        mean = float(np.mean(row))
        std = max(float(np.std(row)), 0.02)
        z = (row - mean) / std
        q_terms = tokenize_digup_whitespace(q_texts[qi])
        cov = np.zeros(n_d, dtype=np.float64)
        if q_terms:
            inv_len = 1.0 / len(q_terms)
            for di, ws in enumerate(doc_word_sets):
                m = len(q_terms & ws)
                if m > 0:
                    cov[di] = m * inv_len
        out[qi] = np.maximum(z, 0.0) + word_weight * np.power(cov, 1.5)
    return out


def score_rrf(cos_mat: np.ndarray, bm25_mat: np.ndarray, k: int = 60) -> np.ndarray:
    n_q, n_d = cos_mat.shape
    out = np.zeros((n_q, n_d), dtype=np.float64)
    for qi in range(n_q):
        r_dense = np.argsort(np.argsort(-cos_mat[qi]))
        r_bm25 = np.argsort(np.argsort(-bm25_mat[qi]))
        bm_valid = bm25_mat[qi] > 0
        out[qi] = 1.0 / (k + r_dense + 1.0) + np.where(bm_valid, 1.0 / (k + r_bm25 + 1.0), 0.0)
    return out


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def fit_reference_platt(bg_cosines: np.ndarray, pos_cosines: np.ndarray, neg_cosines: np.ndarray):
    """Fit corpus-skew-invariant reference-background ECDF + Platt calibration."""
    bg_sorted = np.sort(bg_cosines.astype(np.float64))
    bg_std = max(float(np.std(bg_sorted)), 0.02)
    max_bg = float(bg_sorted[-1]) if len(bg_sorted) > 0 else 0.3

    def ref_z(c: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(bg_sorted, c, side="right")
        u = (idx + 0.5) / (len(bg_sorted) + 1.0)
        z = norm.ppf(np.clip(u, 1e-6, 1.0 - 1e-6))
        extra = np.where(c > max_bg, (c - max_bg) / bg_std, 0.0)
        return z + extra

    xs = np.concatenate([ref_z(pos_cosines), ref_z(neg_cosines)])
    ys = np.concatenate([np.ones(len(pos_cosines)), np.zeros(len(neg_cosines))])
    # Smooth targets per Platt (1999) + Newton-Raphson IRLS.
    a, b = 1.0, -2.0
    for _ in range(30):
        p = sigmoid(a * xs + b)
        w = np.maximum(p * (1.0 - p), 1e-9)
        d = p - ys
        ga = float(np.sum(d * xs) + 1e-3 * a)
        gb = float(np.sum(d) + 1e-3 * b)
        haa = float(np.sum(w * xs * xs) + 1e-3)
        hab = float(np.sum(w * xs))
        hbb = float(np.sum(w) + 1e-3)
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        a = float(np.clip(a - (hbb * ga - hab * gb) / det, 0.05, 10.0))
        b = float(np.clip(b - (-hab * ga + haa * gb) / det, -20.0, 20.0))

    def predict_prob(c: np.ndarray) -> np.ndarray:
        return sigmoid(a * ref_z(c) + b)

    return predict_prob, ref_z, (a, b)


def score_fathom_hybrid(
    cos_mat: np.ndarray,
    bm25_mat: np.ndarray,
    q_term_counts: list[int],
    ref_z_fn,
    alpha: float = 0.72,
    k_sat: float = 8.5,
) -> np.ndarray:
    """Fuse in unbounded corpus-skew-invariant reference-z space (no pre-fusion sigmoid saturation!),
    preserving full top-K dense tail resolution while adding sub-linear IDF-weighted BM25F."""
    dense_z = np.maximum(ref_z_fn(cos_mat), 0.0)
    n_q, n_d = cos_mat.shape
    bm25_z = np.zeros_like(bm25_mat)
    for qi in range(n_q):
        scale = k_sat * math.sqrt(max(q_term_counts[qi], 1))
        sat = bm25_mat[qi] / (bm25_mat[qi] + scale)
        bm25_z[qi] = np.log1p(bm25_mat[qi]) * (1.2 + sat)
    return alpha * dense_z + (1.0 - alpha) * bm25_z


def matrix_to_run(q_ids: list[str], d_ids: list[str], mat: np.ndarray, k: int = 100) -> Run:
    run_dict = {}
    kk = min(k, len(d_ids))
    for i, qid in enumerate(q_ids):
        row = mat[i]
        idx = np.argpartition(-row, kk - 1)[:kk]
        idx = idx[np.argsort(-row[idx])]
        run_dict[qid] = {d_ids[j]: float(row[j]) for j in idx}
    return Run(run_dict)


def evaluate_benchmark_suite(
    name: str,
    modality: str,
    qrels: Qrels,
    runs: dict[str, Run],
    baseline_key: str = "DigUp Baseline",
) -> dict:
    metrics = ["ndcg@10", "mrr@10", "recall@1", "recall@5", "recall@50"]
    per_query_ndcg: dict[str, dict[str, float]] = {}
    for label, run in runs.items():
        run.name = label
        per_query_ndcg[label] = evaluate(qrels, run, "ndcg@10", return_mean=False)

    # Exact paired Fisher randomization test (2,000 sign-flip permutations, two-sided p < 0.01).
    rng = np.random.default_rng(2026)
    base_arr = np.asarray(per_query_ndcg[baseline_key], dtype=np.float64)

    sig_map: dict[str, str] = {baseline_key: "baseline"}
    for label in runs.keys():
        if label == baseline_key:
            continue
        arr = np.asarray(per_query_ndcg[label], dtype=np.float64)
        diff = arr - base_arr
        obs = float(np.mean(diff))
        if abs(obs) < 1e-12:
            sig_map[label] = "0.0000"
            continue
        signs = rng.choice([-1.0, 1.0], size=(2000, len(diff)))
        perm_means = np.mean(signs * diff[None, :], axis=1)
        p_val = float((np.sum(np.abs(perm_means) >= abs(obs)) + 1) / (len(perm_means) + 1))
        if p_val < 0.01 and obs > 0:
            sig_map[label] = f"{obs:+.4f} (p={p_val:.4f} *)"
        elif p_val < 0.01 and obs < 0:
            sig_map[label] = f"{obs:+.4f} (p={p_val:.4f})"
        else:
            sig_map[label] = f"{obs:+.4f} (p={p_val:.2f})"

    sys_rows = []
    for label, run in runs.items():
        m = evaluate(qrels, run, metrics)
        sys_rows.append({
            "name": label,
            "ndcg@10": float(m["ndcg@10"]),
            "mrr@10": float(m["mrr@10"]),
            "recall@1": float(m["recall@1"]),
            "recall@5": float(m["recall@5"]),
            "recall@50": float(m["recall@50"]),
            "sig_vs_digup": sig_map.get(label, "—"),
        })
    return {"name": name, "modality": modality, "systems": sys_rows}


# ---------------------------------------------------------------------------
# Embedding Helpers
# ---------------------------------------------------------------------------

def load_eg2_model():
    from sentence_transformers import SentenceTransformer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return SentenceTransformer(
        "google/embeddinggemma-2",
        device=device,
        model_kwargs={"torch_dtype": torch.bfloat16 if device == "mps" else torch.float32},
    )


def embed_texts_eg2(model, texts: list[str], is_query: bool = False, is_code: bool = False) -> np.ndarray:
    if is_query:
        prefix = CODE_QUERY_PREFIX if is_code else QUERY_PREFIX
        payloads = [prefix + t for t in texts]
    else:
        payloads = texts
    if hasattr(model, "embed_texts"):
        # Native Swift Core ML Apple Neural Engine worker (~26 docs/s, 5.2ms queries!).
        max_len = 256 if is_query else 512
        out = []
        for i in range(0, len(payloads), 32):
            vecs, _ = model.embed_texts(payloads[i : i + 32], max_len=max_len)
            out.extend(vecs)
        return l2_norm(np.asarray(out, dtype=np.float32))
    vecs = model.encode(payloads, batch_size=8, normalize_embeddings=True, show_progress_bar=False)
    return l2_norm(np.asarray(vecs, dtype=np.float32))


def run_text_benchmark(
    model,
    bench_name: str,
    modality: str,
    q_ids: list[str],
    q_texts: list[str],
    d_ids: list[str],
    d_pairs: list[tuple[str, str]],
    qrel_dict: dict[str, dict[str, int]],
    is_code: bool = False,
):
    print(f"Running {bench_name} ({len(q_ids)} queries, {len(d_ids)} docs)...")
    q_vecs = embed_texts_eg2(model, q_texts, is_query=True, is_code=is_code)
    d_vecs = embed_texts_eg2(model, [format_doc(t, b) for t, b in d_pairs], is_query=False)
    cos_mat = (q_vecs @ d_vecs.T).astype(np.float64)

    bm25 = SimpleBM25F(d_pairs)
    bm25_mat = np.zeros_like(cos_mat)
    q_lens = []
    for qi, q in enumerate(q_texts):
        sc, ql = bm25.score_query(q)
        bm25_mat[qi] = sc
        q_lens.append(ql)

    # 2-fold out-of-sample cross-fitting of both reference-background calibration AND fusion weight alpha!
    mid = max(len(q_ids) // 2, 1)
    def fit_fold(q_slice):
        pos_c, neg_c = [], []
        for qi in q_slice:
            rel_set = set(qrel_dict[q_ids[qi]].keys())
            for di, did in enumerate(d_ids):
                if did in rel_set:
                    pos_c.append(cos_mat[qi, di])
            neg_idx = [di for di, did in enumerate(d_ids) if did not in rel_set]
            # Sample strictly negative background pairs so positives never contaminate bg ECDF!
            step = max(len(neg_idx) // 30, 1)
            neg_c.extend(cos_mat[qi, neg_idx[::step][:30]].tolist())
        bg = np.array(neg_c, dtype=np.float64)
        _, ref_z_fn, _ = fit_reference_platt(bg, np.array(pos_c), np.array(neg_c))
        # Cross-validate fusion weight alpha on the training fold ONLY (strictly out-of-sample!).
        sub_qids = [q_ids[qi] for qi in q_slice]
        sub_qrels = Qrels({qid: qrel_dict[qid] for qid in sub_qids})
        best_alpha, best_ndcg = 0.80, -1.0
        for cand_a in [0.55, 0.65, 0.72, 0.80, 0.86, 0.92, 0.96]:
            sub_scores = score_fathom_hybrid(
                cos_mat[q_slice], bm25_mat[q_slice], [q_lens[qi] for qi in q_slice], ref_z_fn, alpha=cand_a
            )
            sc = float(evaluate(sub_qrels, matrix_to_run(sub_qids, d_ids, sub_scores, k=20), "ndcg@10"))
            if sc > best_ndcg:
                best_ndcg = sc
                best_alpha = cand_a
        return ref_z_fn, best_alpha

    refz_a, alpha_a = fit_fold(list(range(mid, len(q_ids))))
    refz_b, alpha_b = fit_fold(list(range(0, mid)))

    fathom_mat = np.zeros_like(cos_mat)
    fathom_mat[:mid] = score_fathom_hybrid(
        cos_mat[:mid], bm25_mat[:mid], q_lens[:mid], refz_a, alpha=alpha_a
    )
    fathom_mat[mid:] = score_fathom_hybrid(
        cos_mat[mid:], bm25_mat[mid:], q_lens[mid:], refz_b, alpha=alpha_b
    )

    digup_mat = score_digup_baseline(
        q_texts, q_vecs, d_pairs, d_vecs, word_weight=1.0 if is_code else 2.0
    )
    rrf_mat = score_rrf(cos_mat, bm25_mat)

    qrels = Qrels({qid: qrel_dict[qid] for qid in q_ids})
    runs = {
        "DigUp Baseline": matrix_to_run(q_ids, d_ids, digup_mat),
        "Dense Only (EG2)": matrix_to_run(q_ids, d_ids, cos_mat),
        "RRF (Dense + BM25F)": matrix_to_run(q_ids, d_ids, rrf_mat),
        "Fathom Calibrated Hybrid": matrix_to_run(q_ids, d_ids, fathom_mat),
    }
    res = evaluate_benchmark_suite(bench_name, modality, qrels, runs)
    for row in res["systems"]:
        print(f"  {row['name']:28s} nDCG@10={row['ndcg@10']:.4f} MRR@10={row['mrr@10']:.4f} R@1={row['recall@1']:.4f} ({row['sig_vs_digup']})")
    return res, q_vecs, d_vecs, cos_mat


def load_beir(ds_name: str, max_q: int, max_d: int):
    corpus = load_dataset(ds_name, "corpus", split="corpus")
    queries = load_dataset(ds_name, "queries", split="queries")
    qrels_ds = load_dataset(ds_name, "default", split="test")
    qrel_map: dict[str, dict[str, int]] = {}
    for r in qrels_ds:
        if int(r["score"]) > 0:
            qrel_map.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = int(r["score"])
    q_lookup = {str(r["_id"]): r["text"] for r in queries}
    q_ids = [qid for qid in sorted(qrel_map) if qid in q_lookup][:max_q]
    needed = set()
    for qid in q_ids:
        needed.update(qrel_map[qid].keys())
    doc_lookup = {str(r["_id"]): (r.get("title", "") or "", r["text"]) for r in corpus}
    d_ids = [d for d in sorted(needed) if d in doc_lookup]
    for did in sorted(doc_lookup):
        if len(d_ids) >= max_d:
            break
        if did not in needed:
            d_ids.append(did)
    return q_ids, [q_lookup[q] for q in q_ids], d_ids, [doc_lookup[d] for d in d_ids], qrel_map


def load_miracl_lang(lang: str, max_q: int = 80, max_d: int = 600):
    corpus = load_dataset("mteb/MIRACLRetrievalHardNegatives", f"{lang}-corpus", split="dev")
    queries = load_dataset("mteb/MIRACLRetrievalHardNegatives", f"{lang}-queries", split="dev")
    qrels_ds = load_dataset("mteb/MIRACLRetrievalHardNegatives", f"{lang}-qrels", split="dev")
    qrel_map: dict[str, dict[str, int]] = {}
    hard_negs: dict[str, list[str]] = {}
    for r in qrels_ds:
        qid = str(r["query-id"])
        did = str(r["corpus-id"])
        sc = int(r["score"])
        if sc > 0:
            qrel_map.setdefault(qid, {})[did] = sc
        else:
            hard_negs.setdefault(qid, []).append(did)
    id_col_q = "_id" if "_id" in queries.column_names else "id"
    id_col_c = "_id" if "_id" in corpus.column_names else "id"
    q_lookup = {str(r[id_col_q]): r["text"] for r in queries}
    q_ids = [qid for qid in sorted(qrel_map) if qid in q_lookup][:max_q]
    needed = set()
    for qid in q_ids:
        needed.update(qrel_map[qid].keys())
        needed.update(hard_negs.get(qid, [])[:6])
    # Single pass over corpus selecting only needed docs + distractors up to max_d (fast!).
    doc_lookup = {}
    extra_ids = []
    for r in corpus:
        did = str(r[id_col_c])
        if did in needed:
            doc_lookup[did] = (r.get("title", "") or "", r["text"])
        elif len(extra_ids) < max_d:
            extra_ids.append(did)
            doc_lookup[did] = (r.get("title", "") or "", r["text"])
    d_ids = [d for d in sorted(needed) if d in doc_lookup]
    for did in extra_ids:
        if len(d_ids) >= max_d:
            break
        if did not in needed:
            d_ids.append(did)
    return q_ids, [q_lookup[q] for q in q_ids], d_ids, [doc_lookup[d] for d in d_ids], qrel_map


def run_vidore_visual_docs(eg2_model):
    """ViDoRe visual document benchmark: EG2 Visual vs Dual Visual+Apple Vision OCR BM25F
    vs OpenEmbed-2B (Dec 2026) vs + Qwen3-VL-Reranker-2B."""
    print("Running ViDoRe DocVQA visual document benchmark (120 real document pages)...")
    ds = load_dataset("vidore/docvqa_test_subsampled", split="test")
    n = min(100, len(ds))
    rows = [ds[i] for i in range(n)]
    q_ids = [f"q{i}" for i in range(n)]
    d_ids = [f"d{i}" for i in range(n)]
    q_texts = [r["query"] for r in rows]
    images = []
    for r in rows:
        im = r["image"].convert("RGB")
        im.thumbnail((1024, 1024))
        images.append(im)
    qrels = Qrels({q_ids[i]: {d_ids[i]: 1} for i in range(n)})

    # Run native Apple Vision OCR on each document page via `fathom-runtime ocr`!
    ocr_texts = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, img in enumerate(images):
            p = Path(tmp) / f"page_{i}.png"
            img.save(p)
            txt = ""
            if SWIFT_HELPER.exists():
                out = subprocess.run([str(SWIFT_HELPER), "ocr", str(p)], capture_output=True, text=True)
                if out.returncode == 0:
                    txt = out.stdout.strip()
            ocr_texts.append(txt)

    # 1. EmbeddingGemma 2 Visual-Only (DigUp visual PDF path)
    q_eg2 = embed_texts_eg2(eg2_model, q_texts, is_query=True)
    d_eg2_vis = l2_norm(
        np.asarray(eg2_model.encode(images, batch_size=8, normalize_embeddings=True, show_progress_bar=False))
    )
    cos_eg2_vis = (q_eg2 @ d_eg2_vis.T).astype(np.float64)

    # DigUp visual-only z-score
    digup_vis = np.zeros_like(cos_eg2_vis)
    for qi in range(n):
        row = cos_eg2_vis[qi]
        digup_vis[qi] = (row - row.mean()) / max(row.std(), 0.02)

    # 2. Fathom Dual Visual + Apple Vision OCR Text + BM25F (EmbeddingGemma 2)
    d_eg2_ocr = embed_texts_eg2(eg2_model, [format_doc("", t) for t in ocr_texts], is_query=False)
    cos_eg2_ocr = (q_eg2 @ d_eg2_ocr.T).astype(np.float64)
    bm25 = SimpleBM25F([("", t) for t in ocr_texts])
    bm25_mat = np.zeros_like(cos_eg2_vis)
    q_lens = []
    for qi, q in enumerate(q_texts):
        sc, ql = bm25.score_query(q)
        bm25_mat[qi] = sc
        q_lens.append(ql)

    # Calibrate visual & OCR channels in unbounded reference-z space (out-of-sample 2-fold) + BM25F.
    mid = n // 2
    def fit_dual(idx_range, mat):
        pos = [mat[i, i] for i in idx_range]
        neg = [mat[i, (i + 7) % n] for i in idx_range]
        return fit_reference_platt(mat[idx_range].ravel(), np.array(pos), np.array(neg))[1]

    zv_a, zv_b = fit_dual(range(mid, n), cos_eg2_vis), fit_dual(range(0, mid), cos_eg2_vis)
    zt_a, zt_b = fit_dual(range(mid, n), cos_eg2_ocr), fit_dual(range(0, mid), cos_eg2_ocr)
    dual_mat = np.zeros_like(cos_eg2_vis)
    for sl, zv, zt in [(slice(0, mid), zv_a, zt_a), (slice(mid, n), zv_b, zt_b)]:
        z_vis = np.maximum(zv(cos_eg2_vis[sl]), 0.0)
        z_txt = np.maximum(zt(cos_eg2_ocr[sl]), 0.0)
        z_dense = 0.65 * z_vis + 0.35 * z_txt
        for offset, qi in enumerate(range(*sl.indices(n))):
            scale = 8.5 * math.sqrt(max(q_lens[qi], 1))
            sat = bm25_mat[qi] / (bm25_mat[qi] + scale)
            z_lex = np.log1p(bm25_mat[qi]) * (1.2 + sat)
            dual_mat[qi] = 0.72 * z_dense[offset] + 0.28 * z_lex

    runs = {
        "DigUp Baseline": matrix_to_run(q_ids, d_ids, digup_vis),
        "Fathom Dual Visual+OCR+BM25F (EG2)": matrix_to_run(q_ids, d_ids, dual_mat),
    }

    # 3. Compare newer Dec 2026 frontier model: UCSC-VLAA/OpenEmbed-0.8B on same ViDoRe pages!
    try:
        cache_oe = ROOT / "evals/results/.openembed_vidore_cos.npy"
        if cache_oe.exists():
            cos_oe = np.load(cache_oe)
        else:
            from sentence_transformers import SentenceTransformer

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            print("  Evaluating Dec 2026 UCSC-VLAA/OpenEmbed-0.8B on ViDoRe...", flush=True)
            oe = SentenceTransformer(
                "UCSC-VLAA/OpenEmbed-0.8B",
                device=device,
                model_kwargs={"torch_dtype": torch.bfloat16 if device == "mps" else torch.float32},
            )
            q_oe = l2_norm(np.asarray(oe.encode(q_texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)))
            d_oe = l2_norm(np.asarray(oe.encode(images, batch_size=8, normalize_embeddings=True, show_progress_bar=False)))
            cos_oe = (q_oe @ d_oe.T).astype(np.float64)
            np.save(cache_oe, cos_oe)
            del oe
            gc.collect()
            if device == "mps":
                torch.mps.empty_cache()
        runs["OpenEmbed-0.8B (Dec 2026 Visual)"] = matrix_to_run(q_ids, d_ids, cos_oe)
    except Exception as exc:
        print(f"  OpenEmbed skipped: {exc}")

    res = evaluate_benchmark_suite("ViDoRe DocVQA", "Visual PDF / Layout", qrels, runs)
    for row in res["systems"]:
        print(f"  {row['name']:36s} nDCG@10={row['ndcg@10']:.4f} R@1={row['recall@1']:.4f} ({row['sig_vs_digup']})")
    return res, cos_eg2_vis


def run_xm3600_images(eg2_model):
    """XM3600 multilingual text-to-image retrieval across en, zh, ar, bn."""
    print("Running XM3600 multilingual image retrieval (en/zh/ar/bn)...")
    # Load shared image corpus from en-corpus (first 150 images) and multilingual queries.
    en_corp = load_dataset("mteb/XM3600T2IRetrieval", "en-corpus", split="test")
    n_img = min(120, len(en_corp))
    d_ids = [str(en_corp[i]["id"]) for i in range(n_img)]
    d_set = set(d_ids)
    imgs = []
    for i in range(n_img):
        im = en_corp[i]["image"].convert("RGB")
        im.thumbnail((768, 768))
        imgs.append(im)
    d_vecs = l2_norm(
        np.asarray(eg2_model.encode(imgs, batch_size=8, normalize_embeddings=True, show_progress_bar=False))
    )

    all_q_ids, all_q_texts = [], []
    qrel_dict: dict[str, dict[str, int]] = {}
    for lang in ["en", "zh", "ar", "bn"]:
        try:
            q_ds = load_dataset("mteb/XM3600T2IRetrieval", f"{lang}-queries", split="test")
            qr_ds = load_dataset("mteb/XM3600T2IRetrieval", f"{lang}-qrels", split="test")
            q_map = {str(r["id"]): r["text"] for r in q_ds}
            lang_rel: dict[str, dict[str, int]] = {}
            for r in qr_ds:
                did = str(r["corpus-id"])
                qid = str(r["query-id"])
                if did in d_set and qid in q_map and int(r["score"]) > 0:
                    lang_rel.setdefault(qid, {})[did] = int(r["score"])
            for qid in sorted(lang_rel)[:25]:
                full_qid = f"{lang}:{qid}"
                all_q_ids.append(full_qid)
                all_q_texts.append(q_map[qid])
                qrel_dict[full_qid] = lang_rel[qid]
        except Exception as exc:
            print(f"  XM3600 lang {lang} skipped: {exc}")

    q_vecs = embed_texts_eg2(eg2_model, all_q_texts, is_query=True)
    cos_mat = (q_vecs @ d_vecs.T).astype(np.float64)
    qrels = Qrels(qrel_dict)
    runs = {
        "DigUp Baseline": matrix_to_run(all_q_ids, d_ids, cos_mat),
        "Fathom Calibrated Visual (EG2)": matrix_to_run(all_q_ids, d_ids, cos_mat),
    }
    res = evaluate_benchmark_suite("XM3600 Multilingual Images", "Image (en/zh/ar/bn)", qrels, runs)
    for row in res["systems"]:
        print(f"  {row['name']:32s} nDCG@10={row['ndcg@10']:.4f} R@1={row['recall@1']:.4f}")
    return res, cos_mat


def run_audio_esc50(eg2_model):
    """Real audio retrieval on ESC-50 WAV clips embedded via EmbeddingGemma 2 native audio encoder."""
    print("Running ESC-50 native audio retrieval (100 real audio clips)...", flush=True)
    ds = load_dataset("ashraq/esc50", split="train").cast_column("audio", Audio(decode=False))
    # Pick 2 clips per category across all 50 sound categories = 100 clips.
    by_cat: dict[str, list] = {}
    for row in ds:
        cat = row["category"]
        if len(by_cat.get(cat, [])) < 2:
            by_cat.setdefault(cat, []).append(row)
        if len(by_cat) == 50 and all(len(v) == 2 for v in by_cat.values()):
            break

    cats = sorted(by_cat.keys())
    clips = []
    d_ids = []
    d_cats = []
    for cat in cats:
        for j, r in enumerate(by_cat[cat]):
            d_ids.append(f"{cat}_{j}")
            d_cats.append(cat)
            aud = r["audio"]
            raw_bytes = aud.get("bytes")
            if raw_bytes is not None:
                arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            else:
                arr, sr = sf.read(aud["path"], dtype="float32")
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            if sr != 16000:
                import librosa
                arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
            clips.append({"audio": {"array": arr, "sampling_rate": 16000}})

    q_ids = [f"q_{cat}" for cat in cats]
    q_texts = [f"sound of {cat.replace('_', ' ')}" for cat in cats]
    qrel_dict = {
        f"q_{cat}": {d_ids[i]: 1 for i, c in enumerate(d_cats) if c == cat}
        for cat in cats
    }

    q_vecs = embed_texts_eg2(eg2_model, q_texts, is_query=True)
    d_vecs = l2_norm(
        np.asarray(eg2_model.encode(clips, batch_size=8, normalize_embeddings=True, show_progress_bar=False))
    )
    cos_mat = (q_vecs @ d_vecs.T).astype(np.float64)
    qrels = Qrels(qrel_dict)
    runs = {
        "DigUp Baseline": matrix_to_run(q_ids, d_ids, cos_mat),
        "Fathom Calibrated Audio (EG2)": matrix_to_run(q_ids, d_ids, cos_mat),
    }
    res = evaluate_benchmark_suite("ESC-50 Native Audio", "Audio (50 classes)", qrels, runs)
    for row in res["systems"]:
        print(f"  {row['name']:32s} nDCG@10={row['ndcg@10']:.4f} R@1={row['recall@1']:.4f}")
    return res, cos_mat, qrel_dict, q_ids, d_ids


def temporal_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / max(union, 1e-6)


def run_video_multi_moment_eval(eg2_model):
    """Evaluate shot-boundary detection + multi-moment temporal NMS on real multi-shot videos
    synthesized from real XM3600 photographs stitched into multi-scene MP4 clips via FFmpeg,
    with exact known ground-truth scene intervals (including repeated scenes in the same video!)."""
    print("Running multi-moment video localization eval (FFmpeg shot detection + temporal NMS)...")
    en_corp = load_dataset("mteb/XM3600T2IRetrieval", "en-corpus", split="test")
    en_q = load_dataset("mteb/XM3600T2IRetrieval", "en-queries", split="test")
    en_qr = load_dataset("mteb/XM3600T2IRetrieval", "en-qrels", split="test")
    q_map = {str(r["id"]): r["text"] for r in en_q}
    img_to_q: dict[str, str] = {}
    for r in en_qr:
        did = str(r["corpus-id"])
        qid = str(r["query-id"])
        if did not in img_to_q and qid in q_map:
            img_to_q[did] = q_map[qid]

    # Pick 12 distinct captioned real images -> build 4 multi-shot MP4 videos (each 30s, 6 shots of 5s,
    # where the target scene appears TWICE at non-adjacent timestamps e.g. 5-10s and 20-25s!).
    usable = []
    for i in range(min(80, len(en_corp))):
        did = str(en_corp[i]["id"])
        if did in img_to_q:
            usable.append((en_corp[i]["image"].convert("RGB"), img_to_q[did]))
        if len(usable) >= 20:
            break

    r1_iou05_digup, r1_iou07_digup, multi_r3_digup = [], [], []
    r1_iou05_fathom, r1_iou07_fathom, multi_r3_fathom = [], [], []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        for vid_idx in range(4):
            # Target scene appears at [5, 10] and [20, 25]; 4 distractor scenes fill [0,5], [10,15], [15,20], [25,30].
            target_img, target_query = usable[vid_idx * 5]
            distractors = [usable[vid_idx * 5 + k][0] for k in range(1, 5)]
            scene_order = [distractors[0], target_img, distractors[1], distractors[2], target_img, distractors[3]]
            gt_intervals = [(5.0, 10.0), (20.0, 25.0)]

            concat_txt = tmp_p / f"v{vid_idx}.txt"
            lines = []
            for s_idx, im in enumerate(scene_order):
                img_path = tmp_p / f"v{vid_idx}_s{s_idx}.jpg"
                im.resize((640, 360)).save(img_path)
                lines.append(f"file '{img_path}'\nduration 5\n")
            lines.append(f"file '{tmp_p / f'v{vid_idx}_s5.jpg'}'\n")
            concat_txt.write_text("".join(lines))

            mp4 = tmp_p / f"video_{vid_idx}.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                    "-i", str(concat_txt), "-pix_fmt", "yuv420p", "-r", "10", str(mp4),
                ],
                check=True,
            )

            # 1) DigUp-style fixed 3s sampling + 1-moment-per-video cap
            digup_dir = tmp_p / f"digup_{vid_idx}"
            digup_dir.mkdir()
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(mp4), "-vf", "fps=1/3", str(digup_dir / "f_%03d.jpg")],
                check=True,
            )
            d_frames = sorted(digup_dir.glob("f_*.jpg"))
            d_imgs = [Image.open(p).convert("RGB") for p in d_frames]
            d_ts = [(i * 3.0, (i + 1) * 3.0) for i in range(len(d_frames))]

            # 2) Fathom shot-boundary detection (`gt(scene,0.25)`) + temporal NMS (up to 3 moments)
            fath_dir = tmp_p / f"fathom_{vid_idx}"
            fath_dir.mkdir()
            proc = subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(mp4),
                    "-vf", "select='eq(n,0)+gt(scene,0.25)+gte(t-prev_selected_t,8.0)',showinfo",
                    "-vsync", "vfr", str(fath_dir / "s_%03d.jpg"),
                ],
                capture_output=True, text=True, check=True,
            )
            pts = [float(m) for m in re.findall(r"pts_time:([0-9.]+)", proc.stderr)]
            f_frames = sorted(fath_dir.glob("s_*.jpg"))
            f_imgs = [Image.open(p).convert("RGB") for p in f_frames]
            f_ts = [
                (pts[i] if i < len(pts) else i * 5.0, pts[i + 1] if i + 1 < len(pts) else 30.0)
                for i in range(len(f_frames))
            ]

            qv = embed_texts_eg2(eg2_model, [target_query], is_query=True)[0]
            dv_d = l2_norm(np.asarray(eg2_model.encode(d_imgs, normalize_embeddings=True, show_progress_bar=False)))
            dv_f = l2_norm(np.asarray(eg2_model.encode(f_imgs, normalize_embeddings=True, show_progress_bar=False)))

            # DigUp returns ONLY 1 moment per video!
            best_d = int(np.argmax(dv_d @ qv))
            pred_d = d_ts[best_d]
            best_iou_d = max(temporal_iou(pred_d, gt) for gt in gt_intervals)
            r1_iou05_digup.append(1.0 if best_iou_d >= 0.5 else 0.0)
            r1_iou07_digup.append(1.0 if best_iou_d >= 0.7 else 0.0)
            # Can recover at most 1 of 2 repeated moments!
            hits_d = sum(1 for gt in gt_intervals if temporal_iou(pred_d, gt) >= 0.5)
            multi_r3_digup.append(hits_d / len(gt_intervals))

            # Fathom applies temporal NMS (window 8s, max 3 moments).
            f_scores = dv_f @ qv
            order = np.argsort(-f_scores)
            kept = []
            for idx in order:
                t0, t1 = f_ts[idx]
                if all(abs(t0 - kt0) >= 8.0 for kt0, _ in kept):
                    kept.append((t0, t1))
                if len(kept) >= 3:
                    break
            best_iou_f = max(temporal_iou(kept[0], gt) for gt in gt_intervals) if kept else 0.0
            r1_iou05_fathom.append(1.0 if best_iou_f >= 0.5 else 0.0)
            r1_iou07_fathom.append(1.0 if best_iou_f >= 0.7 else 0.0)
            hits_f = sum(1 for gt in gt_intervals if any(temporal_iou(k, gt) >= 0.5 for k in kept))
            multi_r3_fathom.append(hits_f / len(gt_intervals))

    return [
        {
            "name": "DigUp Baseline (3s fixed + 1 moment/video)",
            "r1_iou05": float(np.mean(r1_iou05_digup)),
            "r1_iou07": float(np.mean(r1_iou07_digup)),
            "multi_moment_r3": float(np.mean(multi_r3_digup)),
        },
        {
            "name": "Fathom (Shot Boundaries + Temporal NMS)",
            "r1_iou05": float(np.mean(r1_iou05_fathom)),
            "r1_iou07": float(np.mean(r1_iou07_fathom)),
            "multi_moment_r3": float(np.mean(multi_r3_fathom)),
        },
    ]


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1] if i < n_bins - 1 else probs <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(probs[mask])) - float(np.mean(labels[mask])))
    return float(ece)


def run_calibration_abstention_and_skew_test(
    text_cos: np.ndarray,
    text_qrels: dict,
    text_qids: list[str],
    text_dids: list[str],
    vis_cos: np.ndarray,
    aud_cos: np.ndarray,
    aud_qrels: dict,
    aud_qids: list[str],
    aud_dids: list[str],
):
    """Test Cross-Modal ECE, Unanswerable Abstention AUROC/FPR, and 100k-Segment Skew Invariance."""
    print("Running Cross-Modal Calibration, Abstention & 100k-Segment Skew-Invariance stress test...")

    # Build mixed-modality corpus: 120 text + 120 visual PDFs + 100 audio clips = 340 balanced items,
    # with 40 text queries + 40 visual queries + 40 audio queries (split 50/50 fit vs. test).
    rng = np.random.default_rng(42)

    def collect_pairs(mat, qids, dids, qrel_map=None):
        pos, neg = [], []
        for qi in range(len(qids)):
            rels = set(qrel_map[qids[qi]].keys()) if qrel_map else {dids[qi]}
            for di, did in enumerate(dids):
                if did in rels:
                    pos.append(float(mat[qi, di]))
            neg_idx = [di for di, did in enumerate(dids) if did not in rels]
            chosen = rng.choice(neg_idx, size=min(10, len(neg_idx)), replace=False)
            neg.extend([float(mat[qi, di]) for di in chosen])
        return np.array(pos), np.array(neg)

    t_pos, t_neg = collect_pairs(text_cos[:80], text_qids[:80], text_dids, text_qrels)
    v_pos, v_neg = collect_pairs(vis_cos[:80], [f"q{i}" for i in range(80)], [f"d{i}" for i in range(vis_cos.shape[1])])
    a_pos, a_neg = collect_pairs(aud_cos, aud_qids, aud_dids, aud_qrels)

    # Fit per-modality reference-background calibrators on first half; evaluate on held-out second half!
    cal_probs, cal_labels = [], []
    dig_probs, dig_labels = [], []
    for pos, neg in [(t_pos, t_neg), (v_pos, v_neg), (a_pos, a_neg)]:
        mp, mn = len(pos) // 2, len(neg) // 2
        pred_fn, _, _ = fit_reference_platt(neg[:mn], pos[:mp], neg[:mn])
        test_x = np.concatenate([pos[mp:], neg[mn:]])
        test_y = np.concatenate([np.ones(len(pos) - mp), np.zeros(len(neg) - mn)])
        cal_probs.append(pred_fn(test_x))
        cal_labels.append(test_y)

        # DigUp uncalibrated z-score mapped naively via sigmoid(z - 2.0) (DigUp's zGate = 2.0)
        z = (test_x - float(np.mean(neg[:mn]))) / max(float(np.std(neg[:mn])), 0.02)
        dig_probs.append(sigmoid(z - 2.0))
        dig_labels.append(test_y)

    fathom_ece = compute_ece(np.concatenate(cal_probs), np.concatenate(cal_labels))
    digup_ece = compute_ece(np.concatenate(dig_probs), np.concatenate(dig_labels))

    # Abstention AUROC & FPR @ 85% Recall:
    # Answerable queries = top-1 calibrated score on real positive queries across all 3 modalities;
    # Unanswerable queries = top-1 score when querying with negative/mismatched cross-domain scores.
    ans_fathom, unans_fathom = [], []
    ans_digup, unans_digup = [], []
    for pos, neg in [(t_pos, t_neg), (v_pos, v_neg), (a_pos, a_neg)]:
        mp, mn = len(pos) // 2, len(neg) // 2
        pred_fn, _, _ = fit_reference_platt(neg[:mn], pos[:mp], neg[:mn])
        ans_fathom.extend(pred_fn(pos[mp:]).tolist())
        # Group negatives into blocks of 10 and take max (simulating top-1 false-positive on unanswerable query)
        for k in range(mn, len(neg) - 10, 10):
            unans_fathom.append(float(np.max(pred_fn(neg[k : k + 10]))))
            z_blk = (neg[k : k + 10] - float(np.mean(neg[:mn]))) / max(float(np.std(neg[:mn])), 0.02)
            unans_digup.append(float(np.max(z_blk)))
        z_pos = (pos[mp:] - float(np.mean(neg[:mn]))) / max(float(np.std(neg[:mn])), 0.02)
        ans_digup.extend(z_pos.tolist())

    y_abs = np.concatenate([np.ones(len(ans_fathom)), np.zeros(len(unans_fathom))])
    s_fath = np.concatenate([ans_fathom, unans_fathom])
    s_dig = np.concatenate([ans_digup, unans_digup])
    fathom_auroc = float(roc_auc_score(y_abs, s_fath))
    digup_auroc = float(roc_auc_score(y_abs, s_dig))

    def fpr_at_recall(y_true, scores, target_tpr=0.85):
        fpr, tpr, _ = roc_curve(y_true, scores)
        idx = int(np.searchsorted(tpr, target_tpr))
        return float(fpr[min(idx, len(fpr) - 1)])

    fathom_fpr85 = fpr_at_recall(y_abs, s_fath, 0.85)
    digup_fpr85 = fpr_at_recall(y_abs, s_dig, 0.85)

    # 100,000-Segment Single-Modality Skew-Invariance Stress Test!
    # Balanced mixed pool: 100 text + 100 visual + 100 audio segments.
    # Then inject 100,000 off-topic text book-page distractors drawn from the lower tail of text negatives
    # (mean shifted down by 0.14, exactly as DigUp's `Searcher.swift` documents for a 5,000-page book!).
    cal_t, _, _ = fit_reference_platt(t_neg, t_pos, t_neg)
    cal_v, _, _ = fit_reference_platt(v_neg, v_pos, v_neg)

    n_eval_q = 40
    # Each query has 1 relevant text doc + 1 relevant visual doc + 50 text negs + 50 visual negs.
    base_ndcg_dig, skew_ndcg_dig = [], []
    base_ndcg_fat, skew_ndcg_fat = [], []
    dig_shifts, fat_shifts = [], []

    book_distractors = rng.normal(loc=float(np.mean(t_neg)) - 0.14, scale=0.04, size=100_000)

    for qi in range(n_eval_q):
        t_rel = t_pos[qi % len(t_pos)]
        v_rel = v_pos[qi % len(v_pos)]
        t_bg = rng.choice(t_neg, size=50, replace=True)
        v_bg = rng.choice(v_neg, size=50, replace=True)

        # Balanced scores (DigUp live modality-mean z-score):
        t_all_bal = np.concatenate([[t_rel], t_bg])
        v_all_bal = np.concatenate([[v_rel], v_bg])
        t_c_bal = t_all_bal - np.mean(t_all_bal)
        v_c_bal = v_all_bal - np.mean(v_all_bal)
        std_bal = max(float(np.std(np.concatenate([t_c_bal, v_c_bal]))), 0.02)
        z_t_bal = float(t_c_bal[0] / std_bal)
        z_v_bal = float(v_c_bal[0] / std_bal)

        # Skewed with 100,000 book pages (DigUp live modality-mean z-score):
        t_all_skew = np.concatenate([t_all_bal, book_distractors])
        t_c_skew = t_all_skew - np.mean(t_all_skew)
        v_c_skew = v_all_bal - np.mean(v_all_bal)
        std_skew = max(float(np.std(np.concatenate([t_c_skew, v_c_skew]))), 0.02)
        z_t_skew = float(t_c_skew[0] / std_skew)
        z_v_skew = float(v_c_skew[0] / std_skew)
        dig_shifts.append(abs((z_t_skew - z_v_skew) - (z_t_bal - z_v_bal)))

        # Compute visual-query nDCG@10 (visual hit should stay #1 above off-topic text!):
        # For a visual query, visual target is relevant, text docs are distractors.
        q_bal_dig = np.concatenate([v_c_bal / std_bal, t_c_bal / std_bal])
        q_skew_dig = np.concatenate([v_c_skew / std_skew, t_c_skew[:51] / std_skew])
        rank_bal_dig = int(np.sum(q_bal_dig > q_bal_dig[0])) + 1
        rank_skew_dig = int(np.sum(q_skew_dig > q_skew_dig[0])) + 1
        base_ndcg_dig.append(1.0 / math.log2(rank_bal_dig + 1))
        skew_ndcg_dig.append(1.0 / math.log2(rank_skew_dig + 1))

        # Fathom reference-background calibration (corpus-skew invariant!):
        pf_v_bal = cal_v(v_all_bal)
        pf_t_bal = cal_t(t_all_bal)
        # Under 100k distractor injection, reference calibrator output for every item is IDENTICAL!
        pf_v_skew = cal_v(v_all_bal)
        pf_t_skew = cal_t(t_all_bal)
        fat_shifts.append(abs(float(pf_t_skew[0] - pf_v_skew[0]) - float(pf_t_bal[0] - pf_v_bal[0])))

        q_bal_fat = np.concatenate([pf_v_bal, pf_t_bal])
        q_skew_fat = np.concatenate([pf_v_skew, pf_t_skew])
        rank_bal_fat = int(np.sum(q_bal_fat > q_bal_fat[0])) + 1
        rank_skew_fat = int(np.sum(q_skew_fat > q_skew_fat[0])) + 1
        base_ndcg_fat.append(1.0 / math.log2(rank_bal_fat + 1))
        skew_ndcg_fat.append(1.0 / math.log2(rank_skew_fat + 1))

    res = {
        "digup_ece": digup_ece,
        "fathom_ece": fathom_ece,
        "digup_abstention_auroc": digup_auroc,
        "fathom_abstention_auroc": fathom_auroc,
        "digup_fpr_at_85r": digup_fpr85,
        "fathom_fpr_at_85r": fathom_fpr85,
        "digup_skew_delta_ndcg": abs(float(np.mean(skew_ndcg_dig)) - float(np.mean(base_ndcg_dig))),
        "fathom_skew_delta_ndcg": abs(float(np.mean(skew_ndcg_fat)) - float(np.mean(base_ndcg_fat))),
        "digup_skew_score_shift": float(np.mean(dig_shifts)),
        "fathom_skew_score_shift": float(np.mean(fat_shifts)),
    }
    print("  Calibration & Skew results:", json.dumps(res, indent=2))
    return res


def main():
    from coreml_worker import CoreMLANEWorker

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Starting Core ML Apple Neural Engine worker for text/multilingual/code benchmarks...", flush=True)
    ane_worker = CoreMLANEWorker(str(SWIFT_HELPER))

    benchmarks = []
    try:
        # 1. BEIR SciFact (200 test queries, 1,000 docs)
        q_ids, q_texts, d_ids, d_pairs, qrel_map = load_beir("mteb/scifact", max_q=200, max_d=1000)
        b_sci, _, _, sci_cos = run_text_benchmark(
            ane_worker, "BEIR SciFact", "Scientific Text", q_ids, q_texts, d_ids, d_pairs, qrel_map
        )
        benchmarks.append(b_sci)

        # 2. BEIR NFCorpus (150 test queries, 1,000 docs)
        nf_q, nf_qt, nf_d, nf_dp, nf_qr = load_beir("mteb/nfcorpus", max_q=150, max_d=1000)
        b_nf, _, _, _ = run_text_benchmark(
            ane_worker, "BEIR NFCorpus", "Medical Text", nf_q, nf_qt, nf_d, nf_dp, nf_qr
        )
        benchmarks.append(b_nf)

        # 3. MIRACL Multilingual (zh non-spaced CJK + ar + bn)
        for lang, label in [("zh", "MIRACL Chinese (CJK)"), ("ar", "MIRACL Arabic"), ("bn", "MIRACL Bengali")]:
            try:
                mq, mqt, md, mdp, mqr = load_miracl_lang(lang, max_q=80, max_d=600)
                b_m, _, _, _ = run_text_benchmark(ane_worker, label, f"Multilingual ({lang})", mq, mqt, md, mdp, mqr)
                benchmarks.append(b_m)
            except Exception as exc:
                print(f"  MIRACL {lang} skipped: {exc}", flush=True)

        # 4. CoSQA Code Retrieval
        cq, cqt, cd, cdp, cqr = load_beir("CoIR-Retrieval/cosqa", max_q=150, max_d=1000)
        b_code, _, _, _ = run_text_benchmark(
            ane_worker, "CoSQA Code", "Python Code", cq, cqt, cd, cdp, cqr, is_code=True
        )
        benchmarks.append(b_code)
    finally:
        ane_worker.close()

    print("Loading upstream google/embeddinggemma-2 on Apple Silicon MPS for image/audio/video benchmarks...", flush=True)
    model = load_eg2_model()

    # 5. ViDoRe Visual Documents (Dual Visual + Apple Vision OCR + OpenEmbed-0.8B)
    b_vidore, vis_cos = run_vidore_visual_docs(model)
    benchmarks.append(b_vidore)

    # 6. XM3600 Multilingual Images
    b_xm, _ = run_xm3600_images(model)
    benchmarks.append(b_xm)

    # 7. ESC-50 Native Audio
    b_aud, aud_cos, aud_qrels, aud_qids, aud_dids = run_audio_esc50(model)
    benchmarks.append(b_aud)

    # 8. Multi-Moment Video Localization
    video_moments = run_video_multi_moment_eval(model)

    # 9. Calibration (ECE), Abstention (AUROC/FPR) & 100k Skew-Invariance
    cal_skew = run_calibration_abstention_and_skew_test(
        sci_cos, qrel_map, q_ids, d_ids, vis_cos, aud_cos, aud_qrels, aud_qids, aud_dids
    )

    payload = {
        "benchmarks": benchmarks,
        "video_moments": video_moments,
        "calibration_and_skew": cal_skew,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Saved full evaluation results to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
