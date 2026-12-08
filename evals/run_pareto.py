#!/usr/bin/env python3
"""Apple Silicon Runtime & Quantization Pareto Audit for Fathom.

Compares against the upstream bf16 PyTorch oracle (`google/embeddinggemma-2`):
  1. PyTorch bf16 Oracle (MPS)
  2. Core ML Apple Neural Engine (`FluidInference/embeddinggemma-2-coreml` via native Swift `fathom-runtime`)
  3. MLX bf16 (`mlx-community/embeddinggemma-2-bf16`)
  4. MLX 8-bit (`mlx-community/embeddinggemma-2-8bit`)
  5. MLX 4-bit (`mlx-community/embeddinggemma-2-4bit`)
  6. llama.cpp Metal Q8_0 (`ggml-org/embeddinggemma-2-GGUF`)
  7. MRL truncation (768d / 512d / 256d / 128d) + Fathom FWHT MRL-256 SQ4 -> 768d fp16 rescore

Measures: nDCG@10, Delta nDCG@10 vs bf16, Top-100 Kendall's tau, Mean Cosine vs bf16,
Query p50/p95 latency (ms), Indexing Throughput (docs/s), and Peak RSS (MB).
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import psutil
from datasets import load_dataset
from ranx import Qrels, Run, evaluate
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runtime"))

QUERY_PREFIX = "task: search result | query: "


def format_doc(title: str, text: str) -> str:
    t = title.strip() if title and title.strip() else "none"
    return f"title: {t} | text: {text}"


def l2_norm(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


def fwht_rotate_np(vecs: np.ndarray, mrl_dim: int = 256) -> np.ndarray:
    """Exact NumPy mirror of Fathom's Rust `fwht_rotate_mrl` for Pareto auditing."""
    x = l2_norm(vecs[:, :mrl_dim]).copy()
    # Deterministic SplitMix64 Rademacher signs matching Rust vector_index.rs.
    state = 0x9E3779B97F4A7C15
    signs = np.empty(mrl_dim, dtype=np.float32)
    mask64 = (1 << 64) - 1
    for i in range(mrl_dim):
        state = (state + 0x9E3779B97F4A7C15) & mask64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
        z ^= z >> 31
        signs[i] = 1.0 if (z & 1) == 0 else -1.0
    x *= signs[None, :]
    h = 1
    while h < mrl_dim:
        x = x.reshape(-1, mrl_dim // (2 * h), 2, h)
        a = x[:, :, 0, :].copy()
        b = x[:, :, 1, :].copy()
        x[:, :, 0, :] = a + b
        x[:, :, 1, :] = a - b
        x = x.reshape(-1, mrl_dim)
        h *= 2
    x /= np.sqrt(mrl_dim)
    return x


def sq4_quant_dequant(rot: np.ndarray) -> np.ndarray:
    mn = rot.min(axis=-1, keepdims=True)
    mx = rot.max(axis=-1, keepdims=True)
    scale = np.maximum(mx - mn, 1e-8) / 15.0
    q = np.clip(np.round((rot - mn) / scale), 0, 15)
    return mn + q * scale


def eval_embeddings(
    q_ids: list[str],
    d_ids: list[str],
    q_vecs: np.ndarray,
    d_vecs: np.ndarray,
    qrels: Qrels,
    oracle_runs: dict[str, list[str]] | None = None,
) -> tuple[dict, dict[str, list[str]]]:
    scores = q_vecs @ d_vecs.T
    run_dict = {}
    top100_lists = {}
    for i, qid in enumerate(q_ids):
        row = scores[i]
        k = min(100, len(d_ids))
        idx = np.argpartition(-row, k - 1)[:k]
        idx = idx[np.argsort(-row[idx])]
        run_dict[qid] = {d_ids[j]: float(row[j]) for j in idx}
        top100_lists[qid] = [d_ids[j] for j in idx]

    metrics = evaluate(qrels, Run(run_dict), ["ndcg@10", "mrr@10", "recall@10"])
    tau = 1.0
    if oracle_runs is not None:
        taus = []
        for qid in q_ids:
            o_list = oracle_runs[qid]
            r_list = top100_lists[qid]
            # Rank positions over union of top-100.
            union = list(dict.fromkeys(o_list + r_list))
            o_pos = {d: i for i, d in enumerate(o_list)}
            r_pos = {d: i for i, d in enumerate(r_list)}
            default_r = len(union)
            a = [o_pos.get(d, default_r) for d in union]
            b = [r_pos.get(d, default_r) for d in union]
            t, _ = kendalltau(a, b)
            if np.isfinite(t):
                taus.append(float(t))
        tau = float(np.mean(taus)) if taus else 0.0

    return {
        "ndcg@10": float(metrics["ndcg@10"]),
        "mrr@10": float(metrics["mrr@10"]),
        "recall@10": float(metrics["recall@10"]),
        "kendall_tau_top100": tau,
    }, top100_lists


def load_scifact_slice(max_queries: int = 100, max_docs: int = 800):
    corpus_ds = load_dataset("mteb/scifact", "corpus", split="corpus")
    queries_ds = load_dataset("mteb/scifact", "queries", split="queries")
    qrels_ds = load_dataset("mteb/scifact", "default", split="test")

    qrel_map: dict[str, dict[str, int]] = {}
    needed_docs: set[str] = set()
    for row in qrels_ds:
        qid = str(row["query-id"])
        did = str(row["corpus-id"])
        score = int(row["score"])
        if score > 0:
            qrel_map.setdefault(qid, {})[did] = score

    # Deterministic selection of first max_queries that have qrels.
    q_lookup = {str(r["_id"]): r["text"] for r in queries_ds}
    selected_qids = [qid for qid in sorted(qrel_map.keys()) if qid in q_lookup][:max_queries]
    for qid in selected_qids:
        needed_docs.update(qrel_map[qid].keys())

    doc_lookup = {}
    for r in corpus_ds:
        did = str(r["_id"])
        doc_lookup[did] = (r.get("title", "") or "", r["text"])

    selected_dids = sorted(needed_docs)
    for did in sorted(doc_lookup.keys()):
        if len(selected_dids) >= max_docs:
            break
        if did not in needed_docs:
            selected_dids.append(did)

    q_texts = [q_lookup[qid] for qid in selected_qids]
    d_pairs = [doc_lookup[did] for did in selected_dids]
    qrels = Qrels({qid: qrel_map[qid] for qid in selected_qids})
    return selected_qids, q_texts, selected_dids, d_pairs, qrels


def measure_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def run_pytorch_oracle(q_texts, d_pairs):
    import torch
    from sentence_transformers import SentenceTransformer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(
        "google/embeddinggemma-2",
        device=device,
        model_kwargs={"torch_dtype": torch.bfloat16 if device == "mps" else torch.float32},
    )
    # Warmup
    _ = model.encode([QUERY_PREFIX + q_texts[0]], normalize_embeddings=True, show_progress_bar=False)
    if device == "mps":
        torch.mps.synchronize()

    q_lats = []
    q_vecs = []
    for q in q_texts:
        t0 = time.perf_counter()
        v = model.encode([QUERY_PREFIX + q], normalize_embeddings=True, show_progress_bar=False)[0]
        if device == "mps":
            torch.mps.synchronize()
        q_lats.append((time.perf_counter() - t0) * 1000.0)
        q_vecs.append(v)

    doc_strings = [format_doc(t, txt) for t, txt in d_pairs]
    t0 = time.perf_counter()
    d_vecs = model.encode(doc_strings, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
    if device == "mps":
        torch.mps.synchronize()
    doc_elapsed = time.perf_counter() - t0
    rss = measure_rss_mb()

    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()

    return (
        l2_norm(np.array(q_vecs)),
        l2_norm(np.array(d_vecs)),
        {
            "query_p50_ms": float(np.percentile(q_lats, 50)),
            "query_p95_ms": float(np.percentile(q_lats, 95)),
            "index_docs_per_sec": len(doc_strings) / max(doc_elapsed, 1e-6),
            "peak_rss_mb": rss,
        },
    )


def run_mlx_variant(model_id: str, q_texts, d_pairs):
    import mlx.core as mx
    from mlx_vlm import load as mlx_load
    from transformers import AutoTokenizer

    model, proc = mlx_load(model_id)
    tok = getattr(proc, "tokenizer", None) or AutoTokenizer.from_pretrained(model_id)

    def encode_batch(texts: list[str], max_len: int = 512) -> np.ndarray:
        enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="np")
        out = model(**{k: mx.array(v) for k, v in enc.items()})
        emb = getattr(out, "text_embeds", None)
        if emb is None:
            emb = getattr(out, "pooler_output", out[0])
        mx.eval(emb)
        return l2_norm(np.array(emb.astype(mx.float32)))

    # Warmup
    _ = encode_batch([QUERY_PREFIX + q_texts[0]], max_len=256)

    q_lats = []
    q_vecs = []
    for q in q_texts:
        t0 = time.perf_counter()
        v = encode_batch([QUERY_PREFIX + q], max_len=256)[0]
        q_lats.append((time.perf_counter() - t0) * 1000.0)
        q_vecs.append(v)

    doc_strings = [format_doc(t, txt) for t, txt in d_pairs]
    d_chunks = []
    t0 = time.perf_counter()
    for i in range(0, len(doc_strings), 16):
        d_chunks.append(encode_batch(doc_strings[i : i + 16], max_len=512))
    doc_elapsed = time.perf_counter() - t0
    rss = measure_rss_mb()

    del model, proc, tok
    gc.collect()
    mx.clear_cache()

    return (
        l2_norm(np.array(q_vecs)),
        l2_norm(np.vstack(d_chunks)),
        {
            "query_p50_ms": float(np.percentile(q_lats, 50)),
            "query_p95_ms": float(np.percentile(q_lats, 95)),
            "index_docs_per_sec": len(doc_strings) / max(doc_elapsed, 1e-6),
            "peak_rss_mb": rss,
        },
    )


def run_coreml_ane(q_texts, d_pairs):
    from coreml_worker import CoreMLANEWorker

    swift_bin = str(ROOT / "mac/.build/release/fathom-runtime")
    worker = CoreMLANEWorker(swift_bin)
    try:
        # Warmup ANE buckets
        _ = worker.embed_texts([QUERY_PREFIX + q_texts[0]], max_len=256)
        q_lats = []
        q_vecs = []
        for q in q_texts:
            t0 = time.perf_counter()
            vecs, _ = worker.embed_texts([QUERY_PREFIX + q], max_len=256)
            q_lats.append((time.perf_counter() - t0) * 1000.0)
            q_vecs.append(vecs[0])

        doc_strings = [format_doc(t, txt) for t, txt in d_pairs]
        d_vecs = []
        t0 = time.perf_counter()
        for i in range(0, len(doc_strings), 16):
            vecs, _ = worker.embed_texts(doc_strings[i : i + 16], max_len=512)
            d_vecs.extend(vecs)
        doc_elapsed = time.perf_counter() - t0

        # Measure Swift ANE child process RSS too.
        child_rss = 0.0
        try:
            child_rss = psutil.Process(worker.proc.pid).memory_info().rss / (1024 * 1024)
        except Exception:
            pass
        return (
            l2_norm(np.array(q_vecs)),
            l2_norm(np.array(d_vecs)),
            {
                "query_p50_ms": float(np.percentile(q_lats, 50)),
                "query_p95_ms": float(np.percentile(q_lats, 95)),
                "index_docs_per_sec": len(doc_strings) / max(doc_elapsed, 1e-6),
                "peak_rss_mb": child_rss,
            },
        )
    finally:
        worker.close()


def run_llamacpp_metal(q_texts, d_pairs):
    from llamacpp_worker import LlamaCppMetalWorker

    worker = LlamaCppMetalWorker("ggml-org/embeddinggemma-2-GGUF", "embeddinggemma-2-Q8_0.gguf")
    try:
        _ = worker.embed_query(q_texts[0], False)
        q_lats = []
        q_vecs = []
        for q in q_texts:
            t0 = time.perf_counter()
            v = worker.embed_query(q, False)
            q_lats.append((time.perf_counter() - t0) * 1000.0)
            q_vecs.append(v)

        doc_inputs = [{"type": "text", "title": t, "text": txt} for t, txt in d_pairs]
        d_vecs = []
        t0 = time.perf_counter()
        for i in range(0, len(doc_inputs), 16):
            d_vecs.extend(worker.embed_batch(doc_inputs[i : i + 16]))
        doc_elapsed = time.perf_counter() - t0

        child_rss = 0.0
        try:
            child_rss = psutil.Process(worker.proc.pid).memory_info().rss / (1024 * 1024)
        except Exception:
            pass
        return (
            l2_norm(np.array(q_vecs)),
            l2_norm(np.array(d_vecs)),
            {
                "query_p50_ms": float(np.percentile(q_lats, 50)),
                "query_p95_ms": float(np.percentile(q_lats, 95)),
                "index_docs_per_sec": len(doc_inputs) / max(doc_elapsed, 1e-6),
                "peak_rss_mb": child_rss,
            },
        )
    finally:
        worker.close()


def main():
    out_path = ROOT / "evals/results/pareto_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading frozen BEIR SciFact slice (100 queries, 800 docs)...")
    q_ids, q_texts, d_ids, d_pairs, qrels = load_scifact_slice(max_queries=100, max_docs=800)

    results = {"dataset": "mteb/scifact (100q / 800d)", "runtimes": [], "mrl_quantization": []}

    print("[1/6] Running PyTorch bf16 Oracle (google/embeddinggemma-2)...")
    oq, od, o_perf = run_pytorch_oracle(q_texts, d_pairs)
    o_metrics, oracle_runs = eval_embeddings(q_ids, d_ids, oq, od, qrels, oracle_runs=None)
    results["runtimes"].append({
        "name": "PyTorch bf16 Oracle (MPS)",
        "model": "google/embeddinggemma-2",
        "mean_cosine_vs_bf16": 1.0,
        "delta_ndcg@10": 0.0,
        **o_metrics,
        **o_perf,
    })
    print("  Oracle nDCG@10:", round(o_metrics["ndcg@10"], 4), "p50:", round(o_perf["query_p50_ms"], 1), "ms")

    # Evaluate MRL truncation + Fathom FWHT SQ4->fp16 on exact oracle vectors.
    print("[MRL] Auditing Matryoshka & vector quantization Pareto frontier...")
    for dim in [768, 512, 256, 128]:
        qd = l2_norm(oq[:, :dim]).astype(np.float16).astype(np.float32)
        dd = l2_norm(od[:, :dim]).astype(np.float16).astype(np.float32)
        m, _ = eval_embeddings(q_ids, d_ids, qd, dd, qrels, oracle_runs=oracle_runs)
        results["mrl_quantization"].append({
            "name": f"MRL-{dim}d fp16 (brute-force)",
            "ram_mb_at_1m": round(1_000_000 * dim * 2 / (1024 * 1024), 1),
            "delta_ndcg@10": round(m["ndcg@10"] - o_metrics["ndcg@10"], 5),
            **m,
        })

    # Fathom two-stage: FWHT MRL-256 SQ4 coarse top-128 -> exact 768d fp16 rescore!
    q_rot = fwht_rotate_np(oq, 256)
    d_sq4 = sq4_quant_dequant(fwht_rotate_np(od, 256))
    coarse_scores = q_rot @ d_sq4.T
    od_f16 = od.astype(np.float16).astype(np.float32)
    run_two_stage = {}
    ts_top100 = {}
    for i, qid in enumerate(q_ids):
        c_idx = np.argpartition(-coarse_scores[i], 127)[:128]
        exact_s = oq[i] @ od_f16[c_idx].T
        order = np.argsort(-exact_s)[:100]
        ranked = [d_ids[c_idx[j]] for j in order]
        run_two_stage[qid] = {d_ids[c_idx[j]]: float(exact_s[j]) for j in order}
        ts_top100[qid] = ranked
    ts_m = evaluate(qrels, Run(run_two_stage), ["ndcg@10", "mrr@10", "recall@10"])
    taus = []
    for qid in q_ids:
        o_l, r_l = oracle_runs[qid], ts_top100[qid]
        union = list(dict.fromkeys(o_l + r_l))
        op = {d: i for i, d in enumerate(o_l)}
        rp = {d: i for i, d in enumerate(r_l)}
        t, _ = kendalltau([op.get(d, len(union)) for d in union], [rp.get(d, len(union)) for d in union])
        if np.isfinite(t):
            taus.append(float(t))
    results["mrl_quantization"].append({
        "name": "Fathom FWHT MRL-256 SQ4 -> 768d fp16 rescore",
        "ram_mb_at_1m": round(1_000_000 * (136 + 16) / (1024 * 1024), 1),
        "ndcg@10": float(ts_m["ndcg@10"]),
        "mrr@10": float(ts_m["mrr@10"]),
        "recall@10": float(ts_m["recall@10"]),
        "delta_ndcg@10": round(float(ts_m["ndcg@10"]) - o_metrics["ndcg@10"], 5),
        "kendall_tau_top100": float(np.mean(taus)),
    })

    # Runtime comparison against bf16 oracle:
    runners = [
        ("Core ML Apple Neural Engine (fp16)", "FluidInference/embeddinggemma-2-coreml", run_coreml_ane),
        ("MLX bf16 (Apple GPU)", "mlx-community/embeddinggemma-2-bf16", lambda q, d: run_mlx_variant("mlx-community/embeddinggemma-2-bf16", q, d)),
        ("MLX 8-bit (Apple GPU)", "mlx-community/embeddinggemma-2-8bit", lambda q, d: run_mlx_variant("mlx-community/embeddinggemma-2-8bit", q, d)),
        ("MLX 4-bit (Apple GPU)", "mlx-community/embeddinggemma-2-4bit", lambda q, d: run_mlx_variant("mlx-community/embeddinggemma-2-4bit", q, d)),
        ("llama.cpp Metal Q8_0 (DigUp runtime)", "ggml-org/embeddinggemma-2-GGUF", run_llamacpp_metal),
    ]

    for idx, (label, model_id, fn) in enumerate(runners, start=2):
        print(f"[{idx}/6] Running {label}...")
        try:
            rq, rd, perf = fn(q_texts, d_pairs)
            m, _ = eval_embeddings(q_ids, d_ids, rq, rd, qrels, oracle_runs=oracle_runs)
            cos_q = float(np.mean(np.sum(oq * rq, axis=-1)))
            cos_d = float(np.mean(np.sum(od * rd, axis=-1)))
            entry = {
                "name": label,
                "model": model_id,
                "mean_cosine_vs_bf16": round(0.5 * (cos_q + cos_d), 5),
                "delta_ndcg@10": round(m["ndcg@10"] - o_metrics["ndcg@10"], 5),
                **m,
                **perf,
            }
            results["runtimes"].append(entry)
            print(
                f"  nDCG@10={entry['ndcg@10']:.4f} (Δ={entry['delta_ndcg@10']:+.4f}) "
                f"cos={entry['mean_cosine_vs_bf16']:.5f} τ={entry['kendall_tau_top100']:.4f} "
                f"p50={entry['query_p50_ms']:.1f}ms rss={entry['peak_rss_mb']:.0f}MB"
            )
        except Exception as exc:
            print(f"  FAILED {label}: {exc}")
            results["runtimes"].append({"name": label, "model": model_id, "error": str(exc)})

    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved Pareto results to {out_path}")


if __name__ == "__main__":
    main()
