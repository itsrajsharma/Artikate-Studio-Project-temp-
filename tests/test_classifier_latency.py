from __future__ import annotations

import os
import time

import pytest

from classifier.predictor import TicketClassifier

TWENTY = [
    "Double charge on invoice 9921 for March.",
    "Export to CSV does nothing in the reports tab.",
    "Please add SAML SCIM group push.",
    "This outage cost us revenue and nobody owned the incident.",
    "What is your data residency story for Canada?",
    "ACH return R03 on batch 12; need guidance.",
    "App crashes on launch after iOS 17.4 update.",
    "We want Terraform modules for retention policies.",
    "Support closed our sev1 without RCA; unacceptable.",
    "Send updated SOC2 bridge letter for Q2.",
    "Tax exempt cert uploaded but May invoices still taxed.",
    "GraphQL reportsConnection times out at 30s.",
    "Request private link for warehouse connector.",
    "Documentation contradicts the API for webhooks.",
    "Can interns get read-only seats without billing?",
    "Invoice currency USD but entity bills EUR.",
    "Search indexer stale after bulk edits.",
    "Add dark mode to analytics dashboards.",
    "SLA credits math looks wrong on statement.",
    "Please confirm subprocessors changed this quarter.",
]


@pytest.mark.skipif(
    not os.path.isfile(
        os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "models",
            "distilbert-tickets",
            "config.json",
        )
    ),
    reason="Fine-tuned model not built yet; run python scripts/build_classifier.py",
)
def test_predictions_are_valid_labels_and_under_500ms():
    clf = TicketClassifier.load()
    labels = {"billing", "technical_issue", "feature_request", "complaint", "other"}
    for t in TWENTY:
        t0 = time.perf_counter()
        p = clf.predict(t)
        dt = time.perf_counter() - t0
        assert p in labels
        assert dt < 0.5, f"Latency {dt:.3f}s exceeded 500ms for: {t[:60]}"
