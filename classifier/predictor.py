from __future__ import annotations

import json
import os
import time
from typing import Dict, List

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


LABELS = ["billing", "technical_issue", "feature_request", "complaint", "other"]


class TicketClassifier:
    def __init__(self, model_dir: str) -> None:
        self.model_dir = model_dir
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()
        with open(os.path.join(model_dir, "label_mapping.json"), encoding="utf-8") as f:
            m = json.load(f)
        self.id2label: Dict[int, str] = {int(k): v for k, v in m["id2label"].items()}

    @classmethod
    def load(cls, model_dir: str | None = None) -> "TicketClassifier":
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = model_dir or os.path.join(root, "models", "distilbert-tickets")
        return cls(path)

    def predict(self, text: str) -> str:
        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self.model(**enc).logits
            pred_id = int(torch.argmax(logits, dim=-1).item())
        return self.id2label[pred_id]

    def predict_batch(self, texts: List[str]) -> List[str]:
        return [self.predict(t) for t in texts]

    @staticmethod
    def benchmark_latency(texts: List[str], model_dir: str | None = None) -> float:
        """Returns worst-case per-item latency in seconds."""
        clf = TicketClassifier.load(model_dir)
        worst = 0.0
        for t in texts:
            t0 = time.perf_counter()
            _ = clf.predict(t)
            worst = max(worst, time.perf_counter() - t0)
        return worst
