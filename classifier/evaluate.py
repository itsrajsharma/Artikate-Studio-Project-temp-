"""Report accuracy, per-class F1, confusion matrix on verified eval set."""
from __future__ import annotations

import os
import sys

import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from classifier.verified_eval_data import VERIFIED_TICKETS

LABELS = ["billing", "technical_issue", "feature_request", "complaint", "other"]


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = os.path.join(root, "models", "distilbert-tickets")
    if not os.path.isfile(os.path.join(model_dir, "config.json")):
        print("Model not found. Run: python scripts/build_classifier.py", file=sys.stderr)
        sys.exit(1)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    texts = [v["text"] for v in VERIFIED_TICKETS]
    gold = [v["label"] for v in VERIFIED_TICKETS]
    enc = tokenizer(texts, truncation=True, padding=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits.numpy()
    pred_ids = logits.argmax(axis=-1)
    pred = [LABELS[i] for i in pred_ids]
    acc = accuracy_score(gold, pred)
    print(f"Verified eval size: {len(gold)}")
    print(f"Accuracy: {acc:.4f}")
    print("\nPer-class metrics:\n")
    print(classification_report(gold, pred, labels=LABELS, digits=3, zero_division=0))
    cm = confusion_matrix(gold, pred, labels=LABELS)
    print("Confusion matrix (rows=true, cols=pred):")
    print(LABELS)
    print(cm)
    # Top confused pair
    pairs = {}
    for i, lt in enumerate(LABELS):
        for j, lp in enumerate(LABELS):
            if i != j and cm[i, j] > 0:
                pairs[(lt, lp)] = int(cm[i, j])
    if pairs:
        top = sorted(pairs.items(), key=lambda kv: -kv[1])[:3]
        print("\nTop misclassification pairs (true, pred) -> count:")
        for (a, b), c in top:
            print(f"  {a} -> {b}: {c}")


if __name__ == "__main__":
    main()
