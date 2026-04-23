from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List

from rag.ingest import PageBlock


@dataclass
class Chunk:
    document: str
    page: int
    text: str
    chunk_id: str


_WORD_RE = re.compile(r"\S+")


def _words(text: str) -> List[str]:
    return _WORD_RE.findall(text)


def chunk_page_blocks(
    pages: Iterable[PageBlock],
    window_words: int = 320,
    stride_words: int = 240,
) -> List[Chunk]:
    """
    Overlapping word windows: window 320, stride 240 => 80-word overlap.
    """
    chunks: List[Chunk] = []
    for pb in pages:
        words = _words(pb.text)
        if not words:
            continue
        start = 0
        idx = 0
        while start < len(words):
            slice_w = words[start : start + window_words]
            if not slice_w:
                break
            body = " ".join(slice_w)
            cid = f"{pb.document}::p{pb.page}::c{idx}"
            chunks.append(Chunk(document=pb.document, page=pb.page, text=body, chunk_id=cid))
            idx += 1
            if start + window_words >= len(words):
                break
            start += stride_words
    return chunks
