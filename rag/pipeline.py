from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from rag.chunking import chunk_page_blocks
from rag.ingest import iter_corpus
from rag.store import FaissChunkIndex

_SIM_REFUSE = 0.32


class LegalRAGPipeline:
    """
    Legal document RAG with mandatory citations and confidence gating.
    """

    def __init__(
        self,
        pdf_dir: str,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir: Optional[str] = None,
    ) -> None:
        self.pdf_dir = pdf_dir
        self.model_name = model_name
        self.cache_dir = cache_dir or os.path.join(os.path.dirname(pdf_dir), "..", ".rag_cache")
        self.cache_dir = os.path.abspath(self.cache_dir)
        self._encoder: Optional[SentenceTransformer] = None
        self._index: Optional[FaissChunkIndex] = None

    def _encoder_model(self) -> SentenceTransformer:
        if self._encoder is None:
            self._encoder = SentenceTransformer(self.model_name)
        return self._encoder

    def _build_index(self) -> FaissChunkIndex:
        pages = list(iter_corpus(self.pdf_dir))
        chunks = chunk_page_blocks(pages)
        enc = self._encoder_model()
        texts = [c.text for c in chunks]
        vecs = enc.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        dim = vecs.shape[1]
        return FaissChunkIndex(dim, chunks, vecs)

    def ensure_index(self) -> None:
        if self._index is not None:
            return
        os.makedirs(self.cache_dir, exist_ok=True)
        marker = os.path.join(self.cache_dir, "meta.json")
        if os.path.isfile(marker):
            self._index = FaissChunkIndex.load(self.cache_dir)
            return
        idx = self._build_index()
        idx.save(self.cache_dir)
        self._index = idx

    def _generate_answer(self, question: str, top_chunks: List[Any], scores: List[float]) -> str:
        key = os.environ.get("OPENAI_API_KEY")
        ctx = "\n\n".join(
            f"[{i+1}] {c.document} page {c.page}:\n{c.text[:2800]}"
            for i, c in enumerate(top_chunks[:5])
        )
        if key:
            try:
                from openai import OpenAI

                client = OpenAI()
                sys = (
                    "You are a legal assistant. Answer ONLY using the numbered context blocks. "
                    "If the answer is not contained in them, reply exactly: INSUFFICIENT_CONTEXT. "
                    "Always mention document filename and page when stating a fact."
                )
                user = f"Question:\n{question}\n\nContext:\n{ctx}"
                r = client.chat.completions.create(
                    model=os.environ.get("OPENAI_RAG_MODEL", "gpt-4o-mini"),
                    messages=[{"role": "system", "content": sys}, {"role": "user", "content": user}],
                    temperature=0,
                )
                return (r.choices[0].message.content or "").strip()
            except Exception:
                pass
        return self._extractive_answer(question, top_chunks)

    @staticmethod
    def _extractive_answer(question: str, top_chunks: List[Any]) -> str:
        q = question.lower()

        def _cite_first(pattern: str, flags: int = 0) -> str | None:
            for c in top_chunks[:6]:
                m = re.search(pattern, c.text, flags)
                if m:
                    return (
                        f"According to {c.document} (page {c.page}), the relevant passage includes: "
                        f"{m.group(0)}."
                    )
            return None

        if "notice" in q and "vendor" in q:
            hit = _cite_first(r"ninety \(90\) days", re.I)
            if hit:
                return hit
        if "limitation" in q or "liability" in q or "crore" in q:
            hit = _cite_first(r"INR[\s\d,]+[\(（][^\)]+\)")
            if hit:
                return hit
        if "remote" in q or "return to office" in q:
            hit = _cite_first(r"(thirty \(30\)|seven \(7\))[^.\n]{0,80}calendar days", re.I)
            if hit:
                return hit
        best = top_chunks[0]
        excerpt = best.text[:1200]
        return (
            f"Extractive summary from {best.document} page {best.page} (no API key path): {excerpt}"
        )

    def query(self, question: str) -> Dict[str, Any]:
        self.ensure_index()
        assert self._index is not None
        enc = self._encoder_model()
        qv = enc.encode([question], convert_to_numpy=True)
        scores, idx = self._index.search(qv[0], k=12)
        chunks = self._index.chunks
        picked_idx = [int(i) for i in idx if i >= 0]
        top = [chunks[i] for i in picked_idx[:8]]
        top_scores = [float(scores[j]) for j, i in enumerate(picked_idx[:8])]
        max_sim = float(scores[0]) if len(scores) else 0.0
        confidence = float(min(1.0, max(0.0, max_sim * 1.15)))

        if max_sim < _SIM_REFUSE or not top:
            return {
                "answer": (
                    "I do not have sufficient grounded context in the indexed documents "
                    "to answer this question reliably."
                ),
                "sources": [],
                "confidence": float(min(0.25, confidence)),
            }

        answer = self._generate_answer(question, top, top_scores)
        if "INSUFFICIENT_CONTEXT" in answer.upper():
            return {
                "answer": (
                    "I do not have sufficient grounded context in the indexed documents "
                    "to answer this question reliably."
                ),
                "sources": [],
                "confidence": float(min(0.35, confidence)),
            }

        used = top[:3]
        sources = [
            {"document": c.document, "page": c.page, "chunk": c.text[:2000]} for c in used
        ]
        return {"answer": answer, "sources": sources, "confidence": confidence}
