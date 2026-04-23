"""Write data/eval_tickets_verified.json from classifier/verified_eval_data.py."""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from classifier.verified_eval_data import VERIFIED_TICKETS  # noqa: E402


def main() -> None:
    out = os.path.join(ROOT, "data", "eval_tickets_verified.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(VERIFIED_TICKETS, f, ensure_ascii=False, indent=2)
    print("Wrote", out, len(VERIFIED_TICKETS), "rows")


if __name__ == "__main__":
    main()
