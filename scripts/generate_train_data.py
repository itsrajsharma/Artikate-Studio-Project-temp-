"""
Programmatic synthetic training data (not LLM-generated).
Run: python scripts/generate_train_data.py
"""
from __future__ import annotations

import json
import os
import random

LABELS = ["billing", "technical_issue", "feature_request", "complaint", "other"]

TEMPLATES = {
    "billing": [
        "My card ending in {d} was charged {amt} twice on {m}.",
        "Invoice #{d} shows the wrong tax; I need a corrected PDF for {m}.",
        "Refund not received after cancellation on {m}; subscription id {d}.",
        "We were billed {amt} but our plan should be the starter tier.",
        "ACH transfer for invoice {d} failed; bank shows debit but portal unpaid.",
    ],
    "technical_issue": [
        "The export to CSV button does nothing when clicked on build {d}.",
        "App crashes on launch after update {d} on Windows 11.",
        "API endpoint /v1/reports returns 500 for tenant {d} since {m}.",
        "Single sign-on loops forever after selecting org {d}.",
        "Webhook deliveries stopped around {m}; retries show timeout.",
    ],
    "feature_request": [
        "Please add dark mode to the analytics dashboard for Q{d}.",
        "We need bulk invite by CSV for more than {amt} users.",
        "Can you expose audit logs via GraphQL for tenant {d}?",
        "Requesting SAML attribute mapping for role {d}.",
        "It would help to pin saved filters per project {d}.",
    ],
    "complaint": [
        "This is unacceptable — support has ignored my case since {m}.",
        "I'm extremely frustrated; outage cost us revenue on {m}.",
        "Your agent promised a fix in 24h and nothing happened (ticket {d}).",
        "Terrible experience onboarding; docs were wrong for {d}.",
        "Very disappointed with billing accuracy for invoice {d}.",
    ],
    "other": [
        "What are your office hours in IST for {m}?",
        "Can I get a copy of your SOC2 report for vendor review {d}?",
        "Do you offer on-site training workshops in {m}?",
        "Please forward this message to your legal team regarding {d}.",
        "Where can I download the brand guidelines PDF revision {d}?",
    ],
}


def synth(n_per_class: int = 200, seed: int = 42) -> list:
    rng = random.Random(seed)
    rows = []
    for label in LABELS:
        tmpls = TEMPLATES[label]
        for i in range(n_per_class):
            t = tmpls[i % len(tmpls)]
            text = t.format(d=rng.randint(1000, 9999), m=rng.choice(["Jan", "Feb", "Mar", "Apr"]), amt=rng.randint(9, 299))
            rows.append({"text": text, "label": label})
    rng.shuffle(rows)
    return rows


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, "data", "train_tickets_synthetic.json")
    data = synth(200)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print("Wrote", out, "count", len(data))


if __name__ == "__main__":
    main()
