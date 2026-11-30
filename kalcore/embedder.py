"""Pure-CPU dual-backend text embedder for Lamellar KAL Hybrid RAG.

Backends:
  - 'ollama': calls a local Ollama embedding endpoint (e.g., http://127.0.0.1:11434, model bge-m3,
              with options={"num_gpu": 0} for 0 MiB GPU VRAM).
  - 'onnx':   optional pure-CPU fastembed (ONNX Runtime) for public users without Ollama.
  - 'auto':   uses 'ollama' if embed_url responds, else 'onnx' if installed, else 'none'.
  - 'none':   disables vector search cleanly (graceful FTS5-only fallback).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

DEFAULT_OLLAMA_EMBED_URL = os.environ.get("KAL_EMBED_URL", "http://127.0.0.1:11434")
DEFAULT_OLLAMA_EMBED_MODEL = os.environ.get("KAL_EMBED_MODEL", "bge-m3")
DEFAULT_ONNX_MODEL = os.environ.get("KAL_ONNX_MODEL", "BAAI/bge-small-zh-v1.5")


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr))
        return (arr / n) if n > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32)


def vec_to_blob(vec: np.ndarray) -> bytes:
    arr = _l2_normalize(np.asarray(vec, dtype=np.float32).reshape(-1))
    return arr.tobytes()


def blob_to_vec(blob: bytes, dim: int = 0) -> np.ndarray:
    arr = np.frombuffer(blob, dtype=np.float32)
    if dim and arr.size != dim:
        return np.zeros(0, dtype=np.float32)
    return arr


class PureCPUEmbedder:
    """Zero-GPU text embedder with graceful fallback to None (FTS5-only)."""

    def __init__(
        self,
        backend: str = "auto",
        embed_url: str | None = None,
        embed_model: str | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.requested_backend = (backend or "auto").strip().lower()
        self.embed_url = (embed_url or DEFAULT_OLLAMA_EMBED_URL).rstrip("/")
        self.embed_model = embed_model or DEFAULT_OLLAMA_EMBED_MODEL
        self.timeout = float(timeout)
        self._resolved_backend: str | None = None
        self._onnx_model: Any = None

    @property
    def backend(self) -> str:
        if self._resolved_backend is None:
            self._resolved_backend = self._detect()
        return self._resolved_backend

    def _probe_ollama(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.embed_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _probe_onnx(self) -> bool:
        try:
            import fastembed  # noqa: F401
            return True
        except Exception:
            return False

    def _detect(self) -> str:
        req = self.requested_backend
        if req == "none":
            return "none"
        if req == "ollama":
            return "ollama" if self._probe_ollama() else "none"
        if req == "onnx":
            return "onnx" if self._probe_onnx() else "none"
        # auto: prefer local pure-CPU ollama-embed-cpu, then fastembed ONNX, else none
        if self._probe_ollama():
            return "ollama"
        if self._probe_onnx():
            return "onnx"
        return "none"

    def available(self) -> bool:
        if np is None:
            return False
        return self.backend != "none"

    def _embed_ollama(self, texts: list[str]) -> list[np.ndarray] | None:
        if not texts:
            return []
        payload = json.dumps(
            {
                "model": self.embed_model,
                "input": [t[:4000] for t in texts],
                "options": {"num_gpu": 0},
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.embed_url}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            embs = data.get("embeddings")
            if not isinstance(embs, list) or len(embs) != len(texts):
                return None
            return [_l2_normalize(np.asarray(e, dtype=np.float32)) for e in embs]
        except Exception:
            return None

    def _embed_onnx(self, texts: list[str]) -> list[np.ndarray] | None:
        if not texts:
            return []
        try:
            if self._onnx_model is None:
                from fastembed import TextEmbedding

                model_name = self.embed_model if "/" in self.embed_model else DEFAULT_ONNX_MODEL
                self._onnx_model = TextEmbedding(model_name=model_name)
            vecs = list(self._onnx_model.embed([t[:2000] for t in texts]))
            return [_l2_normalize(np.asarray(v, dtype=np.float32)) for v in vecs]
        except Exception:
            return None

    def embed_batch(self, texts: list[str]) -> list[np.ndarray] | None:
        if not texts:
            return []
        bk = self.backend
        if bk == "ollama":
            return self._embed_ollama(texts)
        if bk == "onnx":
            return self._embed_onnx(texts)
        return None

    def embed_one(self, text: str) -> np.ndarray | None:
        res = self.embed_batch([text])
        if res and len(res) == 1:
            return res[0]
        return None


def make_embedder(kal_opts: dict[str, Any] | None = None) -> PureCPUEmbedder:
    o = kal_opts or {}
    return PureCPUEmbedder(
        backend=str(o.get("embedder") or "auto"),
        embed_url=o.get("embed_url") or DEFAULT_OLLAMA_EMBED_URL,
        embed_model=o.get("embed_model") or DEFAULT_OLLAMA_EMBED_MODEL,
        timeout=float(o.get("embed_timeout", 15.0)),
    )
