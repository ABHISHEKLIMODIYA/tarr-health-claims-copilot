from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database import Claim
from app.services.clause_reasoner import load_policy_clauses

logger = logging.getLogger(__name__)


def answer_claim_question(
    db: Session,
    claim: Claim,
    question: str,
    settings: Optional[Settings] = None,
) -> Dict[str, Any]:
    """Bonus: Grounded Q&A chat scoped strictly to one claim's documents & policy."""
    settings = settings or get_settings()
    clauses_db = load_policy_clauses()
    plan_entry = clauses_db.get(claim.policy_plan or "Starr Smart Health") or {}
    clause_map = plan_entry.get("clauses") or {}

    pages_ctx = [
        {
            "filename": p.filename,
            "doc_type": p.doc_type,
            "page_number": p.page_number,
            "language": p.language,
            "text": (p.ocr_text or "")[:1500],
        }
        for p in claim.pages
    ]
    lines_ctx = [
        {
            "description": li.description,
            "billed": li.billed_amount,
            "deducted": li.deducted_amount,
            "payable": li.payable_amount,
            "reason": li.reason,
            "clause": li.clause,
        }
        for li in claim.line_items
    ]
    fraud_ctx = [
        {"flag": f.flag_type, "severity": f.severity, "summary": f.summary}
        for f in claim.fraud_signals
    ]
    cited_quotes = {c: clause_map[c] for c in (claim.cited_clauses or []) if c in clause_map}

    if settings.gemini_enabled:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=settings.GEMINI_API_KEY)
            prompt = (
                "You are an expert claims copilot helping a Starr Health claims officer review ONE specific claim. "
                "Answer ONLY from the claim context below. If a detail is not present in the documents, say so clearly. "
                "Always cite document filenames (e.g. [scan_04.pdf]) or policy clause numbers (e.g. [Clause 4.2]). "
                "Keep the answer concise and factual.\n\n"
                f"CLAIM: {claim.claim_id} | Policy: {claim.policy_number} ({claim.policy_plan})\n"
                f"Patient: {claim.patient_name}, Age: {claim.patient_age}, Diagnosis: {claim.diagnosis}\n"
                f"Dates: {claim.admission_date} to {claim.discharge_date}\n"
                f"Decision: {claim.auto_decision} | Billed: INR {claim.total_billed} | Payable: INR {claim.auto_payable_amount}\n"
                f"Rule Breakdown: {json.dumps(claim.rule_breakdown)}\n"
                f"Fraud Signals: {json.dumps(fraud_ctx)}\n"
                f"Line Items: {json.dumps(lines_ctx)}\n"
                f"Cited Policy Clauses: {json.dumps(cited_quotes)}\n"
                f"Documents OCR:\n{json.dumps(pages_ctx)}\n\n"
                f"OFFICER QUESTION: {question}"
            )
            resp = client.models.generate_content(
                model=settings.GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.1, max_output_tokens=500),
            )
            if resp.text and resp.text.strip():
                citations = [
                    {"type": "clause", "ref": c} for c in (claim.cited_clauses or [])
                ] + [
                    {"type": "document", "ref": p.filename, "doc_type": p.doc_type}
                    for p in claim.pages
                    if p.filename.lower() in resp.text.lower() or p.doc_type in ("bill", "discharge")
                ][:4]
                return {"answer": resp.text.strip(), "citations": citations}
        except Exception as exc:
            logger.warning("Gemini claim chat failed (%s); falling back to grounded lookup", exc)

    # Deterministic grounded fallback answer (works offline without API key)
    q = question.lower()
    citations: List[Dict[str, Any]] = []
    answer_parts: List[str] = []

    if any(k in q for k in ("why", "deduct", "reduce", "payable", "amount", "calculate", "break")):
        bd = claim.rule_breakdown or {}
        answer_parts.append(
            f"For **{claim.claim_id}**, total line-item billed is **INR {(claim.total_billed or 0):,.0f}** "
            f"and recommended payable is **INR {(claim.auto_payable_amount or 0):,.0f}** (**{(claim.auto_decision or '').upper()}**)."
        )
        if bd.get("non_payable_deduction", 0) > 0:
            answer_parts.append(f"- Non-payable items deducted: **INR {bd['non_payable_deduction']:,.0f}** [Clause 5.1].")
            citations.append({"type": "clause", "ref": "5.1"})
        if bd.get("proportionate_ratio", 1.0) < 1.0:
            answer_parts.append(
                f"- Proportionate deduction ratio **{bd['proportionate_ratio']*100:.2f}%** applied because room rent "
                f"INR {bd.get('actual_room_rate_per_day', 0):,.0f}/day exceeds limit INR {bd.get('room_rent_limit_per_day', 0):,.0f}/day "
                f"(deduction INR {bd.get('room_and_proportionate_deduction', 0):,.0f}) [Clauses 4.1, 4.2]."
            )
            citations.extend([{"type": "clause", "ref": "4.1"}, {"type": "clause", "ref": "4.2"}])
        if bd.get("sub_limit_deduction", 0) > 0:
            answer_parts.append(f"- Sub-limit cap: {bd.get('sub_limit_applied')} (deduction INR {bd['sub_limit_deduction']:,.0f}) [Clause 4.3].")
            citations.append({"type": "clause", "ref": "4.3"})
        if bd.get("copay_deduction", 0) > 0:
            answer_parts.append(f"- Co-pay {int(round(bd['copay_rate']*100))}%: **INR {bd['copay_deduction']:,.0f}** [Clause 6.1].")
            citations.append({"type": "clause", "ref": "6.1"})

    elif any(k in q for k in ("fraud", "flag", "suspicious", "tamper", "mismatch", "duplicate", "query")):
        if fraud_ctx:
            answer_parts.append(f"Found **{len(fraud_ctx)} fraud/quality signal(s)** [Clause 7.4]:")
            for f in fraud_ctx:
                answer_parts.append(f"- `{f['flag']}` ({f['severity']}): {f['summary']}")
            citations.append({"type": "clause", "ref": "7.4"})
        else:
            answer_parts.append("No fraud or document inconsistency flags were detected on this claim.")

    elif any(k in q for k in ("prescription", "medicine", "rx", "drug", "hindi", "tablet")):
        rx_pages = [p for p in claim.pages if p.doc_type == "prescription"]
        if rx_pages:
            for p in rx_pages:
                answer_parts.append(f"From prescription **[{p.filename}]**:\n{p.ocr_text[:600]}")
                citations.append({"type": "document", "ref": p.filename, "doc_type": "prescription"})
        else:
            answer_parts.append("No prescription page was classified in this claim.")

    elif any(k in q for k in ("lab", "blood", "platelet", "wbc", "haemoglobin", "hemoglobin", "creatinine")):
        lab_pages = [p for p in claim.pages if p.doc_type == "lab"]
        if lab_pages:
            for p in lab_pages:
                answer_parts.append(f"From lab report **[{p.filename}]**:\n{p.ocr_text[:600]}")
                citations.append({"type": "document", "ref": p.filename, "doc_type": "lab"})
        else:
            answer_parts.append("No lab report page was found in this claim.")

    elif any(k in q for k in ("policy", "clause", "limit", "waiting", "copay", "co-pay", "sum insured")):
        answer_parts.append(
            f"Policy **{claim.policy_number}** is **{claim.policy_plan}** with Sum Insured **INR {(claim.policy_sum_insured or 0):,.0f}** "
            f"(first policy start: `{claim.policy_first_start_date or 'N/A'}`)."
        )
        for c, txt in cited_quotes.items():
            answer_parts.append(f"- **Clause {c}**: {txt}")
            citations.append({"type": "clause", "ref": c})

    else:
        answer_parts.append(
            f"**{claim.claim_id}** ({claim.patient_name}, Age {claim.patient_age}) — "
            f"Diagnosis: **{claim.diagnosis}**, Stay: `{claim.admission_date}` to `{claim.discharge_date}`, "
            f"Total Billed: **INR {(claim.total_billed or 0):,.0f}**, Recommended Payable: **INR {(claim.auto_payable_amount or 0):,.0f}** "
            f"(Decision: **{(claim.auto_decision or '').upper()}**). "
            f"Documents: {', '.join(f'{p.filename} ({p.doc_type})' for p in claim.pages)}."
        )
        if claim.fraud_flags:
            answer_parts.append(f"Fraud flags: `{', '.join(claim.fraud_flags)}`.")
        for p in claim.pages[:3]:
            citations.append({"type": "document", "ref": p.filename, "doc_type": p.doc_type})

    return {"answer": "\n".join(answer_parts), "citations": citations}
