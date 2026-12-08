#!/usr/bin/env python3
"""llama.cpp Metal worker for ggml-org/embeddinggemma-2-GGUF.

Spawns `llama-server --embedding` on a local ephemeral port using Apple Metal
and bridges Fathom's stdio JSON-RPC protocol to `/v1/embeddings` for head-to-head
runtime benchmarking (Core ML ANE vs. MLX vs. llama.cpp Metal).
"""
import argparse
import atexit
import json
import socket
import subprocess
import sys
import time
import urllib.request
import numpy as np
from huggingface_hub import hf_hub_download

QUERY_PROMPT = "task: search result | query: "
CODE_QUERY_PROMPT = "task: code retrieval | query: "


def pick_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def l2_norm(v: list[float]) -> list[float]:
    arr = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(arr))
    return (arr / max(n, 1e-12)).tolist()


class LlamaCppMetalWorker:
    def __init__(self, repo: str, gguf_file: str):
        model_path = hf_hub_download(repo_id=repo, filename=gguf_file)
        self.port = pick_port()
        self.proc = subprocess.Popen(
            [
                "llama-server",
                "-m",
                model_path,
                "--embedding",
                "--pooling",
                "mean",
                "-ngl",
                "99",
                "-c",
                "8192",
                "-b",
                "8192",
                "-ub",
                "8192",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        atexit.register(self.close)
        # Wait for health check.
        for _ in range(120):
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{self.port}/health", timeout=1
                ) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.25)
        else:
            raise RuntimeError("llama-server failed to become healthy")

        quant = "gguf-q8_0" if "Q8_0" in gguf_file else "gguf-bf16"
        self.spec = {
            "model_id": "google/embeddinggemma-2",
            "revision": "main",
            "runtime": "llama.cpp-metal",
            "quantization": quant,
            "dim": 768,
            "mrl_dim": 256,
            "supports_audio": False,
            "vector_version": 1,
        }

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        payload = json.dumps({"input": texts}).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        data = sorted(body["data"], key=lambda x: x["index"])
        return [l2_norm(item["embedding"]) for item in data]

    def embed_query(self, query: str, is_code: bool) -> list[float]:
        prefix = CODE_QUERY_PROMPT if is_code else QUERY_PROMPT
        return self._embed_texts([prefix + query])[0]

    def embed_batch(self, inputs: list[dict]) -> list[list[float]]:
        texts = []
        for item in inputs:
            if item["type"] != "text":
                raise ValueError(f"llama-server text-only worker got {item['type']}")
            title = item.get("title", "").strip() or "none"
            texts.append(f"title: {title} | text: {item['text'][:3000]}")
        out = []
        for i in range(0, len(texts), 8):
            out.extend(self._embed_texts(texts[i : i + 8]))
        return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="ggml-org/embeddinggemma-2-GGUF")
    parser.add_argument("--file", default="embeddinggemma-2-Q8_0.gguf")
    args = parser.parse_args()
    worker = LlamaCppMetalWorker(args.repo, args.file)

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
