"""
Generate three sample legal-style PDFs for Section 2 RAG testing.
Run from repo root: python scripts/generate_sample_pdfs.py
"""
from __future__ import annotations

import os
import sys

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def build_nda_vendor_x(path: str) -> None:
    c = canvas.Canvas(path, pagesize=letter)
    w, h = letter
    y = h - 72
    c.setFont("Helvetica-Bold", 14)
    c.drawString(72, y, "NON-DISCLOSURE AGREEMENT")
    y -= 28
    c.setFont("Helvetica", 11)
    lines = [
        "Parties: Artikate Studio (Disclosing Party) and Vendor X (Receiving Party).",
        "Effective Date: January 10, 2024.",
        "",
        "1. Confidential Information. All technical, commercial, and pricing data disclosed",
        "   orally or in writing shall be treated as confidential unless marked otherwise.",
        "",
        "2. Term and Termination. This Agreement commences on the Effective Date and continues",
        "   until terminated. Either party may terminate this NDA for convenience by providing",
        "   written notice of ninety (90) days to the other party. Obligations regarding",
        "   previously disclosed Confidential Information survive for five (5) years after",
        "   termination.",
        "",
        "3. Limitation of Liability. Except for breaches of confidentiality, each party's",
        "   aggregate liability under this NDA shall not exceed INR 50,00,000 (fifty lakh rupees).",
    ]
    for line in lines:
        c.drawString(72, y, line[:95])
        y -= 14
        if y < 100:
            c.showPage()
            y = h - 72
            c.setFont("Helvetica", 11)
    c.save()


def build_msa_acme(path: str) -> None:
    c = canvas.Canvas(path, pagesize=letter)
    w, h = letter
    y = h - 72
    c.setFont("Helvetica-Bold", 14)
    c.drawString(72, y, "MASTER SERVICES AGREEMENT — ACME LOGISTICS")
    y -= 28
    c.setFont("Helvetica", 11)
    lines = [
        "This Master Services Agreement (MSA) governs professional services between Artikate",
        "Studio and Acme Logistics Pvt. Ltd.",
        "",
        "4. LIMITATION OF LIABILITY. Notwithstanding any other provision, except for",
        "   indemnities for third-party IP claims, each party's total aggregate liability",
        "   arising out of or related to this MSA shall not exceed INR 1,00,00,000 (one crore",
        "   rupees). The foregoing cap does not apply to gross negligence or willful misconduct.",
        "",
        "5. Indemnity. Each party shall defend and indemnify the other against third-party",
        "   claims arising from material breach, subject to prompt written notice.",
        "",
        "6. Governing Law. This MSA is governed by the laws of India. Courts at Gurugram shall",
        "   have exclusive jurisdiction.",
    ]
    for line in lines:
        c.drawString(72, y, line[:95])
        y -= 14
    c.showPage()
    y = h - 72
    c.setFont("Helvetica", 11)
    c.drawString(72, y, "Schedule A — Prior NDAs referenced: NDA with Vendor X dated 2024-01-10.")
    c.save()


def build_policy_handbook(path: str) -> None:
    c = canvas.Canvas(path, pagesize=letter)
    w, h = letter
    y = h - 72
    c.setFont("Helvetica-Bold", 14)
    c.drawString(72, y, "EMPLOYEE REMOTE WORK POLICY")
    y -= 28
    c.setFont("Helvetica", 11)
    lines = [
        "1. Eligibility. Employees classified as L4 and above may request permanent remote work.",
        "",
        "2. Equipment Security. Company laptops must run full-disk encryption and MDM profiles.",
        "",
        "3. Notice for Return to Office. The Company may require return-to-office with at least",
        "   thirty (30) calendar days written notice, except in emergencies where seven (7)",
        "   days notice may apply with HR approval.",
        "",
        "4. Data Handling. Customer contracts stored in the legal drive must not be copied to",
        "   personal devices. Refer to the NDA template for confidentiality standards.",
    ]
    for line in lines:
        c.drawString(72, y, line[:95])
        y -= 14
    c.save()


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, "data", "pdfs")
    _ensure_dir(out)
    build_nda_vendor_x(os.path.join(out, "NDA_Vendor_X.pdf"))
    build_msa_acme(os.path.join(out, "MSA_Acme.pdf"))
    build_policy_handbook(os.path.join(out, "Remote_Work_Policy.pdf"))
    print("Wrote:", out)


if __name__ == "__main__":
    main()
    sys.exit(0)
