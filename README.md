# Artikate ML Engineer Technical Assessment

Complete submission for Sections 1–4. Setup should take under five minutes on a machine with Python 3.10+.

## Quick setup

```bash
cd artikate-assessment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS
pip install -r requirements.txt
```

### Optional: OpenAI (RAG generation)

For neural generation instead of extractive answers, set:

```bash
set OPENAI_API_KEY=sk-...       # Windows CMD
$env:OPENAI_API_KEY="sk-..."   # PowerShell
```

If `OPENAI_API_KEY` is unset, the RAG pipeline answers **only** from retrieved chunks using a deterministic extractive composer (still grounded, with citations).

### One-time assets

Sample PDFs and classifier artefacts:

```bash
python scripts/generate_sample_pdfs.py
python scripts/build_classifier.py
```

`build_classifier.py` fine-tunes DistilBERT on synthetic training JSON and saves `models/distilbert-tickets/` (first run may take several minutes on CPU).

The first RAG query builds `.rag_cache/` at the repository root (FAISS + metadata); it is gitignored.

## Run Section 2 (RAG)

```bash
python -m rag.demo_query
```

Evaluation harness (precision@3):

```bash
python -m rag.evaluate
```

## Run Section 3 (classifier)

Metrics and confusion matrix:

```bash
python -m classifier.evaluate
```

Latency constraint test (20 tickets, \<500 ms each):

```bash
pytest tests/test_classifier_latency.py -v
```

## Repository layout

| Path | Purpose |
|------|---------|
| `ANSWERS.md` | Section 1 diagnosis, Section 3 justification & confusion analysis, Section 2 scaling, Section 4 (two questions) |
| `DESIGN.md` | Section 2 RAG architecture and trade-offs |
| `rag/` | Ingestion, chunking, embeddings, FAISS, query pipeline |
| `classifier/` | DistilBERT ticket classifier |
| `data/pdfs/` | Sample contracts (generated) |
| `data/eval_qa.json` | 10 manual Q–A pairs for RAG eval |
| `data/eval_tickets_verified.json` | Export via `python scripts/export_eval_json.py` (same rows as `classifier/verified_eval_data.py`) |
| `data/train_tickets_synthetic.json` | 1,000 synthetic training examples (programmatic templates; see `ANSWERS.md`) |

## Optional Section 5 (Loom)

Not recorded here. After you run `python -m rag.demo_query`, `python -m rag.evaluate`, and a refusal example, add your Loom link in this section of the README.
