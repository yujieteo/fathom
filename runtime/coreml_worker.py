#!/usr/bin/env python3
"""Core ML Apple Neural Engine worker bridge.

Uses the exact upstream `tokenizer.json` from `FluidInference/embeddinggemma-2-coreml`
(zero BPE/Unigram drift across CJK/Arabic/Bengali) and delegates 100% of neural
execution to our native Swift `fathom-runtime coreml-ane` process running
`EmbeddingGemma2Text.mlpackage` on the Apple Neural Engine.
"""
import argparse
import atexit
import json
import os
import subprocess
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

QUERY_PROMPT = "task: search result | query: "
CODE_QUERY_PROMPT = "task: code retrieval | query: "


def format_doc(title: str, text: str) -> str:
    clean = title.strip() if title and title.strip() else "none"
    return f"title: {clean} | text: {text}"


class CoreMLANEWorker:
    def __init__(self, swift_bin: str, model_repo: str = "FluidInference/embeddinggemma-2-coreml"):
        snap_dir = Path(
            snapshot_download(
                repo_id=model_repo,
                allow_patterns=[
                    "config.json",
                    "tokenizer.json",
                    "embeddings.bf16",
                    "EmbeddingGemma2Text.mlpackage/*",
                    "EmbeddingGemma2Text.mlpackage/**/*",
                ],
            )
        )
        # Materialize dereferenced `.mlpackage` once so CoreML's compiler never chokes on HF symlinks.
        cache_dir = Path.home() / "Library/Caches/Fathom/coreml-eg2"
        if not (cache_dir / "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin").exists():
            import shutil
            cache_dir.mkdir(parents=True, exist_ok=True)
            for item in ["config.json", "tokenizer.json", "embeddings.bf16", "EmbeddingGemma2Text.mlpackage"]:
                src = snap_dir / item
                dst = cache_dir / item
                if dst.exists() or dst.is_symlink():
                    if dst.is_dir():
                        shutil.rmtree(dst)
                    else:
                        dst.unlink()
                if src.is_dir():
                    shutil.copytree(src, dst, symlinks=False)
                else:
                    shutil.copy2(src, dst, follow_symlinks=True)
        self.model_dir = cache_dir
        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self.bos_id = 2
        self.eos_id = 1
        self.proc = subprocess.Popen(
            [swift_bin, "coreml-ane", str(self.model_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        atexit.register(self.close)
        # Handshake.
        self._call({"op": "ping"})
        self.spec = {
            "model_id": "google/embeddinggemma-2",
            "revision": "main",
            "runtime": "coreml-ane",
            "quantization": "fp16-ane",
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

    def _call(self, payload: dict) -> dict:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("fathom-runtime coreml-ane exited unexpectedly")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "unknown CoreML ANE error"))
        return resp

    def _tokenize(self, text: str, max_len: int = 512) -> list[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        ids = [self.bos_id] + ids[: max_len - 2] + [self.eos_id]
        return ids

    def embed_texts(self, texts: list[str], max_len: int = 512) -> tuple[list[list[float]], float]:
        seqs = [self._tokenize(t, max_len=max_len) for t in texts]
        resp = self._call({"op": "embed", "token_ids": seqs})
        return resp["vectors"], float(resp.get("latency_ms", 0.0))

    def embed_query(self, query: str, is_code: bool) -> list[float]:
        prefix = CODE_QUERY_PROMPT if is_code else QUERY_PROMPT
        vecs, _ = self.embed_texts([prefix + query], max_len=256)
        return vecs[0]

    def embed_batch(self, inputs: list[dict]) -> list[list[float]]:
        texts = [format_doc(i.get("title", ""), i["text"]) for i in inputs]
        vecs, _ = self.embed_texts(texts, max_len=512)
        return vecs


def main():
    parser = argparse.ArgumentParser()
    default_bin = str(Path(__file__).resolve().parent.parent / "mac/.build/release/fathom-runtime")
    parser.add_argument("--swift-bin", default=default_bin)
    parser.add_argument("--repo", default="FluidInference/embeddinggemma-2-coreml")
    args = parser.parse_args()
    worker = CoreMLANEWorker(args.swift_bin, args.repo)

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
