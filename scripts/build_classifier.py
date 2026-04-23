"""
Fine-tune DistilBERT on synthetic tickets and save to models/distilbert-tickets/.
Run from repo root after: python scripts/generate_train_data.py
"""
from __future__ import annotations

import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from classifier.verified_eval_data import VERIFIED_TICKETS

LABELS = ["billing", "technical_issue", "feature_request", "complaint", "other"]
MODEL_NAME = "distilbert-base-uncased"


def main() -> None:
    root = ROOT
    train_path = os.path.join(root, "data", "train_tickets_synthetic.json")
    out_dir = os.path.join(root, "models", "distilbert-tickets")
    os.makedirs(out_dir, exist_ok=True)

    with open(train_path, encoding="utf-8") as f:
        rows = json.load(f)
    texts = [r["text"] for r in rows]
    labels_str = [r["label"] for r in rows]
    label2id = {l: i for i, l in enumerate(LABELS)}
    y = [label2id[s] for s in labels_str]

    x_tr, x_va, y_tr, y_va = train_test_split(texts, y, test_size=0.1, random_state=42, stratify=y)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label={i: l for i, l in enumerate(LABELS)},
        label2id=label2id,
    )

    def tok(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)

    ds_tr = Dataset.from_dict({"text": x_tr, "labels": y_tr}).map(tok, batched=True)
    ds_va = Dataset.from_dict({"text": x_va, "labels": y_va}).map(tok, batched=True)
    ds_tr.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    ds_va.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    args = TrainingArguments(
        output_dir=os.path.join(out_dir, "trainer_ckpt"),
        learning_rate=5e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=2,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="no",
        load_best_model_at_end=False,
        logging_steps=50,
        report_to=[],
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(labels, preds)}

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds_tr,
        eval_dataset=ds_va,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    tokenizer.save_pretrained(out_dir)
    trainer.save_model(out_dir)
    with open(os.path.join(out_dir, "label_mapping.json"), "w", encoding="utf-8") as f:
        json.dump({"id2label": {str(i): l for i, l in enumerate(LABELS)}, "label2id": label2id}, f, indent=2)

    # Quick sanity on verified eval
    clf_texts = [v["text"] for v in VERIFIED_TICKETS]
    clf_labels = [v["label"] for v in VERIFIED_TICKETS]
    enc = tokenizer(clf_texts, truncation=True, padding=True, max_length=128, return_tensors="pt")
    model.eval()
    with torch.no_grad():
        logits = model(**enc).logits.numpy()
    preds = [LABELS[int(i)] for i in logits.argmax(axis=-1)]
    print("Holdout verified accuracy:", accuracy_score(clf_labels, preds))
    print(classification_report(clf_labels, preds, labels=LABELS, zero_division=0))


if __name__ == "__main__":
    random.seed(42)
    torch.manual_seed(42)
    main()
