#!/usr/bin/env python3
"""Apple Silicon MLX + MPS pluggable multimodal embedder & optional reranker worker.

Supports:
- `mlx-community/embeddinggemma-2-8bit` / `bf16` / `4bit` (native MLX on Apple Silicon)
- `UCSC-VLAA/OpenEmbed-2B` / `UCSC-VLAA/OpenEmbed-0.8B` (frontier Dec 2026 visual/doc embedder)
- `mistralai/Mistral-Multimodal-Embed-1B` (Clipstral native-res vision + video embedder)
- Optional second-stage multimodal reranker (`Qwen/Qwen3-VL-Reranker-2B`) via `--reranker`.
"""
import argparse
import json
import sys
import numpy as np
import soundfile as sf
from PIL import Image

QUERY_PROMPT = "task: search result | query: "
CODE_QUERY_PROMPT = "task: code retrieval | query: "


def format_doc(title: str, text: str) -> str:
    clean_title = title.strip() if title and title.strip() else "none"
    return f"title: {clean_title} | text: {text}"


def l2_norm(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


class MlxEmbeddingGemma2Backend:
    """Native MLX backend for EmbeddingGemma 2 (bf16 / 8-bit / 4-bit)."""

    def __init__(self, model_id: str):
        import mlx.core as mx
        from mlx_vlm import load as mlx_load
        from transformers import AutoTokenizer

        self.mx = mx
        self.model_id = model_id
        self.model, self.processor = mlx_load(model_id)
        self.tokenizer = getattr(self.processor, "tokenizer", None) or AutoTokenizer.from_pretrained(model_id)
        quant = "bf16"
        if "8bit" in model_id:
            quant = "mlx-8bit"
        elif "4bit" in model_id:
            quant = "mlx-4bit"
        self.spec = {
            "model_id": "google/embeddinggemma-2",
            "revision": "main",
            "runtime": "mlx",
            "quantization": quant,
            "dim": 768,
            "mrl_dim": 256,
            "supports_audio": True,
            "vector_version": 1,
        }

    def _run_model(self, np_inputs: dict) -> np.ndarray:
        mx = self.mx
        mx_inputs = {k: mx.array(v) for k, v in np_inputs.items()}
        out = self.model(**mx_inputs)
        emb = getattr(out, "text_embeds", None)
        if emb is None:
            emb = getattr(out, "pooler_output", None)
        if emb is None:
            emb = out[0] if isinstance(out, (tuple, list)) else out
        mx.eval(emb)
        return l2_norm(np.array(emb.astype(mx.float32)))

    def embed_query(self, query: str, is_code: bool) -> list[float]:
        prefix = CODE_QUERY_PROMPT if is_code else QUERY_PROMPT
        enc = self.tokenizer(
            [prefix + query],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="np",
        )
        return self._run_model(enc)[0].tolist()

    def embed_batch(self, inputs: list[dict]) -> list[list[float]]:
        results: list[list[float] | None] = [None] * len(inputs)
        text_indices: list[int] = []
        text_strings: list[str] = []

        for i, item in enumerate(inputs):
            t = item["type"]
            if t == "text":
                text_indices.append(i)
                text_strings.append(format_doc(item.get("title", ""), item["text"]))
            elif t == "image":
                img = Image.open(item["path"]).convert("RGB")
                enc = self.processor(images=[img], return_tensors="np")
                results[i] = self._run_model(enc)[0].tolist()
            elif t == "audio":
                audio, sr = sf.read(item["path"], dtype="float32")
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                if sr != 16000:
                    import librosa
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
                enc = self.processor(audio=[audio], sampling_rate=16000, return_tensors="np")
                results[i] = self._run_model(enc)[0].tolist()
            else:
                raise ValueError(f"unsupported input type: {t}")

        if text_strings:
            for start in range(0, len(text_strings), 16):
                batch = text_strings[start : start + 16]
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=2048,
                    return_tensors="np",
                )
                vecs = self._run_model(enc)
                for j, v in enumerate(vecs):
                    results[text_indices[start + j]] = v.tolist()

        return [r for r in results if r is not None]


class SentenceTransformerMpsBackend:
    """Apple Silicon MPS backend for OpenEmbed-2B / 0.8B and Mistral-Multimodal-Embed-1B."""

    def __init__(self, model_id: str):
        import torch
        from sentence_transformers import SentenceTransformer

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "mps" else torch.float32
        self.model = SentenceTransformer(
            model_id,
            device=device,
            trust_remote_code=False,
            model_kwargs={"torch_dtype": dtype},
        )
        dim = int(self.model.get_sentence_embedding_dimension() or 1024)
        self.spec = {
            "model_id": model_id,
            "revision": "main",
            "runtime": f"mps-{device}",
            "quantization": "bf16" if dtype == torch.bfloat16 else "fp32",
            "dim": dim,
            "mrl_dim": min(256, dim),
            "supports_audio": False,
            "vector_version": 1,
        }

    def embed_query(self, query: str, is_code: bool) -> list[float]:
        vec = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return vec.astype(np.float32).tolist()

    def embed_batch(self, inputs: list[dict]) -> list[list[float]]:
        out: list[list[float]] = []
        for item in inputs:
            t = item["type"]
            if t == "text":
                payload = f"{item.get('title', '')}\n{item['text']}".strip()
                vec = self.model.encode(
                    [payload],
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )[0]
                out.append(vec.astype(np.float32).tolist())
            elif t == "image":
                img = Image.open(item["path"]).convert("RGB")
                vec = self.model.encode(
                    [img],
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )[0]
                out.append(vec.astype(np.float32).tolist())
            else:
                raise ValueError(f"model {self.spec['model_id']} does not support {t}")
        return out


class QwenVLReranker:
    """Optional second-stage multimodal reranker (`Qwen/Qwen3-VL-Reranker-2B`)."""

    def __init__(self, model_id: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoProcessor

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16 if self.device == "mps" else torch.float32,
        ).to(self.device)
        self.model.eval()

    def score(self, query: str, candidates: list[dict]) -> dict[int, float]:
        torch = self.torch
        scores: dict[int, float] = {}
        with torch.no_grad():
            for item in candidates:
                seg_id = int(item["segment_id"])
                text = item.get("text", "")
                img_path = item.get("image_path")
                if img_path:
                    img = Image.open(img_path).convert("RGB")
                    inputs = self.processor(
                        text=[f"Query: {query}\nDocument: {text}"],
                        images=[img],
                        return_tensors="pt",
                        truncation=True,
                    ).to(self.device)
                else:
                    inputs = self.processor(
                        text=[f"Query: {query}\nDocument: {text}"],
                        return_tensors="pt",
                        truncation=True,
                    ).to(self.device)
                logits = self.model(**inputs).logits.squeeze(-1).float()
                prob = float(torch.sigmoid(logits).mean().item())
                scores[seg_id] = prob
        return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mlx-community/embeddinggemma-2-8bit")
    parser.add_argument("--reranker", default=None)
    args = parser.parse_args()

    if "mlx-community/embeddinggemma-2" in args.model:
        try:
            backend = MlxEmbeddingGemma2Backend(args.model)
        except Exception as exc:
            sys.stderr.write(f"[mlx_worker] MLX loader fallback to MPS oracle: {exc}\n")
            backend = SentenceTransformerMpsBackend("google/embeddinggemma-2")
    else:
        backend = SentenceTransformerMpsBackend(args.model)

    reranker = QwenVLReranker(args.reranker) if args.reranker else None

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
            op = req["op"]
            if op == "info":
                resp = {"ok": True, "spec": backend.spec}
            elif op == "embed_query":
                resp = {
                    "ok": True,
                    "vector": backend.embed_query(req["query"], bool(req.get("is_code", False))),
                }
            elif op == "embed_batch":
                resp = {"ok": True, "vectors": backend.embed_batch(req["inputs"])}
            elif op == "rerank":
                if reranker is None:
                    resp = {"ok": True, "scores": {}}
                else:
                    resp = {
                        "ok": True,
                        "scores": reranker.score(req["query"], req.get("candidates", [])),
                    }
            else:
                resp = {"ok": False, "error": f"unknown op {op}"}
        except Exception as exc:
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
