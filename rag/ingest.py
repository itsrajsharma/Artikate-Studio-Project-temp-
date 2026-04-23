from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterator, List

import fitz  # PyMuPDF


@dataclass
class PageBlock:
    document: str
    page: int
    text: str


def extract_pages(pdf_path: str) -> List[PageBlock]:
    doc_name = os.path.basename(pdf_path)
    out: List[PageBlock] = []
    with fitz.open(pdf_path) as doc:
        for i in range(doc.page_count):
            page = doc.load_page(i)
            text = page.get_text("text") or ""
            text = " ".join(text.split())
            if text.strip():
                out.append(PageBlock(document=doc_name, page=i + 1, text=text.strip()))
    return out


def iter_corpus(pdf_dir: str) -> Iterator[PageBlock]:
    for name in sorted(os.listdir(pdf_dir)):
        if not name.lower().endswith(".pdf"):
            continue
        yield from extract_pages(os.path.join(pdf_dir, name))
