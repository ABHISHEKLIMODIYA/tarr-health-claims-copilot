from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


@lru_cache
def load_policy_clauses(path: Optional[str] = None) -> Dict[str, Any]:
    p = Path(path or get_settings().POLICY_CLAUSES_PATH)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_clause_reasoning(
    plan_name: str,
    decision: str,
    payable_amount: float,
    total_billed: float,
    cited_clauses: List[str],
    rule_breakdown: Dict[str, Any],
    fraud_signals: List[Dict[str, Any]],
    summary_fields: Dict[str, Any],
    settings: Optional[Settings] = None,
) -> Tuple[str, int, int]:
    """Generate human-readable adjudication narrative with exact policy clause citations.

    Uses Gemini when GEMINI_API_KEY is configured; otherwise returns a crisp deterministic
    cited explanation directly quoting the policy wording.
    Returns (reasoning_text, input_tokens, output_tokens).
    """
    settings = settings or get_settings()
    clauses_db = load_policy_clauses()
    plan_entry = clauses_db.get(plan_name) or clauses_db.get("Starr Smart Health") or {}
    clause_map = plan_entry.get("clauses") or {}
    uin = plan_entry.get("uin", "")

    relevant_quotes = {c: clause_map[c] for c in cited_clauses if c in clause_map}

    if settings.gemini_enabled:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=settings.GEMINI_API_KEY)
            prompt = (
                "You are a senior health insurance claims adjudicator at Starr Health (India). "
                "Write a concise, audit-ready adjudication explanation (4-6 sentences) based STRICTLY "
                "on the deterministic rule calculation and exact policy clauses provided below. "
                "DO NOT change the payable amount or decision. Cite clause numbers (e.g. [Clause 4.2]).\n\n"
                f"Plan: {plan_name} (UIN: {uin})\n"
                f"Patient: {summary_fields.get('patient_name')} | Diagnosis: {summary_fields.get('diagnosis')}\n"
                f"Decision: {decision.upper()} | Total Billed: INR {total_billed:,.2f} | Payable: INR {payable_amount:,.2f}\n"
                f"Rule Breakdown: {json.dumps(rule_breakdown)}\n"
                f"Fraud/Quality Signals: {json.dumps(fraud_signals)}\n"
                f"Policy Clauses: {json.dumps(relevant_quotes)}\n"
            )
            resp = client.models.generate_content(
                model=settings.GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.1, max_output_tokens=450),
            )
            usage = getattr(resp, "usage_metadata", None)
            in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            if resp.text and resp.text.strip():
                return resp.text.strip(), in_tok, out_tok
        except Exception as exc:
            logger.warning("Gemini clause reasoning failed (%s); using deterministic citation text", exc)

    # Deterministic grounded explanation with exact policy citations
    ct_label = rule_breakdown.get("claim_type", "inpatient")
    rv_label = rule_breakdown.get("rules_version", "1.0.0")
    net_val = rule_breakdown.get("network")
    net_label = "Non-Network" if net_val is False else ("Network" if net_val is True else "Unknown (treated as Network)")

    lines: List[str] = [
        f"Under **{plan_name}** (UIN `{uin}`, Rules **v{rv_label}**), this **{ct_label.upper()}** claim "
        f"({net_label} hospital) for **{summary_fields.get('patient_name') or 'member'}** "
        f"({summary_fields.get('diagnosis') or 'treatment'}) is recommended as **{decision.upper()}** "
        f"with a net payable amount of **INR {payable_amount:,.0f}** against total line-item billed amount of "
        f"**INR {total_billed:,.0f}**."
    ]
    if rule_breakdown.get("waiting_period_rejection"):
        lines.append(f"- **Waiting Period Rejection**: {rule_breakdown['waiting_period_rejection']}.")
    if rule_breakdown.get("general_exclusion_rejection"):
        lines.append(f"- **Exclusion Rejection**: {rule_breakdown['general_exclusion_rejection']}.")
    if rule_breakdown.get("daycare_room_waiver_applied"):
        lines.append(
            "- **Day-Care Room Waiver [Clause 4.4]**: Room-rent capping and proportionate deduction do not apply to day-care procedures."
        )
    if rule_breakdown.get("non_payable_deduction", 0) > 0:
        lines.append(
            f"- **Non-Payable Items [Clause 5.1]**: Deducted INR {rule_breakdown['non_payable_deduction']:,.0f}."
        )
    if rule_breakdown.get("proportionate_ratio", 1.0) < 1.0:
        lines.append(
            f"- **Room Rent & Proportionate Deduction [Clauses 4.1, 4.2]**: Room rent billed at "
            f"INR {rule_breakdown.get('actual_room_rate_per_day', 0):,.0f}/day exceeds limit of "
            f"INR {rule_breakdown.get('room_rent_limit_per_day', 0):,.0f}/day; ratio "
            f"{rule_breakdown['proportionate_ratio']*100:.2f}% applied to associated clinical charges "
            f"(deduction INR {rule_breakdown.get('room_and_proportionate_deduction', 0):,.0f})."
        )
    if rule_breakdown.get("sub_limit_deduction", 0) > 0:
        lines.append(
            f"- **Sub-Limit Cap [Clause 4.3]**: {rule_breakdown.get('sub_limit_applied')} applied after prior deductions "
            f"(deduction INR {rule_breakdown['sub_limit_deduction']:,.0f})."
        )
    if rule_breakdown.get("copay_deduction", 0) > 0:
        base_pct = int(round((rule_breakdown.get("base_copay_rate") or 0) * 100))
        nn_pct = int(round((rule_breakdown.get("non_network_copay_rate") or 0) * 100))
        eff_pct = int(round((rule_breakdown.get("copay_rate") or 0) * 100))
        cap_note = " — capped at 30%" if rule_breakdown.get("copay_cap_applied") else ""
        if nn_pct > 0 and base_pct > 0:
            detail = f"base {base_pct}% [Clause 6.1] + non-network {nn_pct}% [Clause 6.2]{cap_note}"
        elif nn_pct > 0:
            detail = f"non-network hospital {nn_pct}% [Clause 6.2]"
        else:
            detail = f"plan/age co-pay {eff_pct}% [Clause 6.1]"
        lines.append(
            f"- **Co-Payment ({eff_pct}%)**: {detail} → deducted INR {rule_breakdown['copay_deduction']:,.0f}."
        )
    if fraud_signals:
        for sig in fraud_signals:
            lines.append(f"- **Flagged for Officer Review [Clause {sig.get('clause', '7.4')}]**: {sig['summary']}")

    if relevant_quotes:
        lines.append("\n**Cited Policy Clauses:**")
        for c, txt in relevant_quotes.items():
            lines.append(f"> **Clause {c}**: {txt}")

    return "\n".join(lines), 0, 0
