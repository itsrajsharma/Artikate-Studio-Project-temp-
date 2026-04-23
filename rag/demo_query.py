"""Example queries against LegalRAGPipeline."""
from __future__ import annotations

import json
import os

from rag.pipeline import LegalRAGPipeline


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pdf_dir = os.path.join(root, "data", "pdfs")
    pipeline = LegalRAGPipeline(pdf_dir=pdf_dir)
    q1 = "What is the notice period in the NDA signed with Vendor X?"
    r1 = pipeline.query(question=q1)
    print("Q:", q1)
    print(json.dumps(r1, indent=2, ensure_ascii=False))
    q2 = "What is the capital of Mars in the year 3000 according to our contracts?"
    r2 = pipeline.query(question=q2)
    print("\nQ (should refuse / low confidence):", q2)
    print(json.dumps(r2, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
