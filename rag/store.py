from __future__ import annotations

import json
import os
from typing import List, Tuple

import faiss
import numpy as np

from rag.chunking import Chunk


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    return v / n


class FaissChunkIndex:
    def __init__(self, dim: int, chunks: List[Chunk], vectors: np.ndarray) -> None:
        self.chunks = chunks
        self.dim = dim
        mat = vectors.astype("float32")
        mat = _normalize(mat)
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(mat)
        self._vectors = mat

    def search(self, query_vec: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        q = query_vec.astype("float32").reshape(1, -1)
        q = _normalize(q)
        scores, idx = self.index.search(q, k)
        return scores[0], idx[0]

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        faiss.write_index(self.index, os.path.join(directory, "index.faiss"))
        meta = [{"document": c.document, "page": c.page, "text": c.text, "chunk_id": c.chunk_id} for c in self.chunks]
        with open(os.path.join(directory, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, directory: str) -> "FaissChunkIndex":
        index = faiss.read_index(os.path.join(directory, "index.faiss"))
        with open(os.path.join(directory, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        chunks = [Chunk(**m) for m in meta]
        obj = object.__new__(cls)
        obj.chunks = chunks
        obj.dim = index.d
        obj.index = index
        obj._vectors = None
        return obj
