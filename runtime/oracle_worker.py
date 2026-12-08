#!/usr/bin/env python3
"""Upstream bf16 PyTorch oracle worker for google/embeddinggemma-2.

Serves newline-delimited JSON-RPC over stdin/stdout matching Fathom's
SubprocessEmbedder protocol, using exact upstream prompt prefixes from
`config_sentence_transformers.json` and bfloat16 weights on MPS/CPU.
"""
import argparse
import json
import sys
import numpy as np
import soundfile as sf
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

QUERY_PROMPT = "task: search result | query: "
CODE_QUERY_PROMPT = "task: code retrieval | query: "


def format_doc(title: str, text: str) -> str:
    clean_title = title.strip() if title and title.strip() else "none"
    return f"title: {clean_title} | text: {text}"


def normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return arr / norms


class OracleWorker:
    def __init__(self, model_id: str, device: str):
        self.model_id = model_id
        self.device = device
        dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32
        self.model = SentenceTransformer(
            model_id,
            device=device,
            model_kwargs={"torch_dtype": dtype},
        )
        self.dim = int(self.model.get_sentence_embedding_dimension() or 768)
        self.spec = {
            "model_id": model_id,
            "revision": "main",
            "runtime": f"pytorch-oracle-{device}",
            "quantization": "bf16" if dtype == torch.bfloat16 else "fp32",
            "dim": self.dim,
            "mrl_dim": min(256, self.dim),
            "supports_audio": "embeddinggemma-2" in model_id.lower(),
            "vector_version": 1,
        }

    def embed_query(self, query: str, is_code: bool) -> list[float]:
        prefix = CODE_QUERY_PROMPT if is_code else QUERY_PROMPT
        vec = self.model.encode(
            [prefix + query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return vec.astype(np.float32).tolist()

    def embed_batch(self, inputs: list[dict]) -> list[list[float]]:
        out: list[list[float]] = []
        text_idx: list[int] = []
        text_payloads: list[str] = []
        results: list[list[float] | None] = [None] * len(inputs)

        for i, item in enumerate(inputs):
            t = item["type"]
            if t == "text":
                text_idx.append(i)
                text_payloads.append(format_doc(item.get("title", ""), item["text"]))
            elif t == "image":
                img = Image.open(item["path"]).convert("RGB")
                vec = self.model.encode(
                    [img],
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )[0]
                results[i] = vec.astype(np.float32).tolist()
            elif t == "audio":
                audio, sr = sf.read(item["path"], dtype="float32")
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                if sr != 16000:
                    import librosa
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
                vec = self.model.encode(
                    [{"audio": {"array": audio, "sampling_rate": 16000}}],
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )[0]
                results[i] = vec.astype(np.float32).tolist()
            else:
                raise ValueError(f"unsupported input type: {t}")

        if text_payloads:
            vecs = self.model.encode(
                text_payloads,
                batch_size=16,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            for idx, v in zip(text_idx, vecs):
                results[idx] = v.astype(np.float32).tolist()

        for r in results:
            assert r is not None
            out.append(r)
        return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/embeddinggemma-2")
    parser.add_argument(
        "--device",
        default="mps" if torch.backends.mps.is_available() else "cpu",
    )
    args = parser.parse_args()
    worker = OracleWorker(args.model, args.device)

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
            op = req["op"]
            if op == "info":
                resp = {"ok": True, "spec": worker.spec}
            elif op == "embed_query":
                resp = {
                    "ok": True,
                    "vector": worker.embed_query(req["query"], bool(req.get("is_code", False))),
                }
            elif op == "embed_batch":
                resp = {"ok": True, "vectors": worker.embed_batch(req["inputs"])}
            elif op == "rerank":
                resp = {"ok": True, "scores": {}}
            else:
                resp = {"ok": False, "error": f"unknown op {op}"}
        except Exception as exc:
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
