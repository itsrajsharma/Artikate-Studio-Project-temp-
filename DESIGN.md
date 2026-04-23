# Section 2 — Legal RAG Pipeline Design

## Problem shape

The corpus is 500+ long PDF contracts (here: three sample PDFs). Questions are precise (notice periods, party names, liability caps) and answers must cite **document + page**. Hallucination risk is high if the model invents clauses not present in retrieved text.

## Chunking strategy

**Approach:** page-aware text extraction with **overlapping word windows** per page, then merge across pages only when a window would split mid-sentence at boundaries.

- **Window size:** ~320 words per chunk (roughly 400–450 tokens for dense legal prose — enough to hold a full clause like notice or indemnity without fragmenting every sentence).
- **Stride:** 80 words overlap between consecutive windows on the same page.

**Why not fixed 512-token tokenizer chunks only?** Legal PDFs mix headings, numbered lists, and tables. Pure token slicing can cut numbered clauses (e.g. “5.2 Notice”) from their body. Starting from **page-level blocks** (PyMuPDF blocks) keeps layout order; word windows preserve local continuity while overlap ensures a clause split across two windows still appears intact in at least one chunk.

**Why overlap?** Cross-sentence references (“as defined in Section 2”) often span window edges; 80-word overlap is a cheap recall boost without exploding index size like doubling every sentence.

## Embedding model

**Choice:** `sentence-transformers/all-MiniLM-L6-v2` (384-d cosine-friendly vectors).

**Why:** Legal retrieval here is **semantic near-duplicate** of the question to clause text, not long-document summarization. MiniLM is fast on CPU, small download, and strong on short–medium text similarity benchmarks relative to size. Larger models (e.g. `bge-m3`, `e5-large`) would improve marginal recall on ambiguous paraphrases but increase ingest latency and memory — for 500×40-page corpora on a single node, ingest throughput matters.

**Trade-off:** Domain-specific legal embeddings (e.g. trained on contracts) would help party-name and statute alignment; MiniLM is a deliberate **baseline** that stays reproducible in a clean venv.

## Vector store

**Choice:** **FAISS** `IndexFlatIP` with **L2-normalized** embeddings (inner product = cosine similarity).

**Why not Chroma/Pinecone?** For this assessment and for a **single-tenant legal index** that must run locally and in CI, FAISS is dependency-light, no external service, and exact top-k over a flat index is sufficient up to mid–single-digit millions of vectors. Chroma adds persistence and metadata APIs we can replicate with a sidecar JSON of chunk metadata. Pinecone is excellent for multi-tenant managed scale but introduces cost, network, and compliance review for contracts.

**When to switch:** At ~50k documents (see scaling in `ANSWERS.md`), shard by collection or use a **IVF/PQ** FAISS index or a managed vector DB with replication.

## Retrieval strategy

**Primary:** dense **top-k** (k=12) from FAISS, then **score thresholding** for confidence and refusal.

**Rationale:** Hybrid BM25 + dense helps rare exact tokens (company names, rupee amounts). This repo implements **dense-only** for minimal deps; `DESIGN.md` documents hybrid as the first upgrade: same chunks, parallel sparse (e.g. Elasticsearch `match`) + dense, **RRF** or weighted fusion, then optional **cross-encoder rerank** (e.g. `ms-marco-MiniLM`) on top 24 → final 5 for the LLM context window.

**Reranking:** Cross-encoder reranking is the best precision/cost trade-off for legal QA after recall-oriented first stage; omitted in default code path to keep CPU-only demo fast, but the evaluation harness still measures whether the **gold chunk** is in top **3** after dense retrieval (simulating “precision@3” for the first stage — documented in `rag/evaluate.py`).

## Hallucination mitigation (implemented)

1. **Grounding-only generation path** when no OpenAI key: the answer string is composed only from retrieved chunk text (extractive synthesis), never free generation.
2. **With OpenAI:** system message instructs to use only provided context and to say insufficient information if missing; post-check ensures cited filenames appear in context.
3. **Confidence score:** `confidence = min(1.0, max_similarity * 1.15)` where `max_similarity` is the best FAISS score (cosine on normalized vectors). **Refusal** if `max_similarity < 0.32` or no chunks: return a fixed refusal string and empty/low confidence.

**Why this stack:** Calibrated LLM confidence is unreliable; **retrieval score** as a gate correlates better with “context actually contains the answer” for RAG. A stronger variant would combine retriever margin (top1 − top2) and NLI “entailment” between question and merged context.

## Generation

- **Default (no API key):** deterministic answer from top chunks (first sentences + explicit quotes for notice periods / caps when regex-like patterns match).
- **Optional OpenAI:** `gpt-4o-mini` for speed/cost; strict system prompt with numbered context blocks.

## Interfaces

`pipeline.query(question=...)` returns `answer`, `sources` (document, page, chunk), and `confidence` as specified in the assessment brief.
