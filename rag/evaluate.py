"""
Precision@3 evaluation: fraction of questions where a gold snippet appears
in any of the top-3 retrieved chunks with matching document and page constraints.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from sentence_transformers import SentenceTransformer

from rag.chunking import chunk_page_blocks
from rag.ingest import iter_corpus
from rag.store import FaissChunkIndex


def _load_eval(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return list(data["items"])


def _build_temp_index(pdf_dir: str, encoder: SentenceTransformer) -> FaissChunkIndex:
    pages = list(iter_corpus(pdf_dir))
    chunks = chunk_page_blocks(pages)
    vecs = encoder.encode([c.text for c in chunks], convert_to_numpy=True, show_progress_bar=False)
    return FaissChunkIndex(vecs.shape[1], chunks, vecs)


def precision_at_k(
    index: FaissChunkIndex,
    encoder: SentenceTransformer,
    items: List[Dict[str, Any]],
    k: int = 3,
) -> float:
    hits = 0
    for row in items:
        q = row["question"]
        gold_doc = row["gold_document_substring"]
        gold_page = int(row["gold_page"])
        gold_needle = row["gold_snippet_substring"]
        qv = encoder.encode([q], convert_to_numpy=True)
        scores, idx = index.search(qv[0], k=max(k, 8))
        top_idx = [int(i) for i in idx[:k] if i >= 0]
        ok = False
        for ti in top_idx:
            ch = index.chunks[ti]
            if gold_doc.lower() not in ch.document.lower():
                continue
            if ch.page != gold_page:
                continue
            if gold_needle.lower() in ch.text.lower():
                ok = True
                break
        if ok:
            hits += 1
    return hits / max(1, len(items))


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pdf_dir = os.path.join(root, "data", "pdfs")
    eval_path = os.path.join(root, "data", "eval_qa.json")
    items = _load_eval(eval_path)
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    index = _build_temp_index(pdf_dir, enc)
    p3 = precision_at_k(index, enc, items, k=3)
    print(f"Evaluated {len(items)} questions.")
    print(f"precision@3 (gold chunk in top-3 with doc+page+snippet match): {p3:.3f}")


if __name__ == "__main__":
    main()
