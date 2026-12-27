from __future__ import annotations

import datetime as dt
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from app.config import get_settings


@lru_cache
def load_policy_rules(path: Optional[str] = None) -> Dict[str, Any]:
    rules_path = Path(path or get_settings().POLICY_RULES_PATH)
    with open(rules_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_plan_config(plan_name: Optional[str], rules: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
    plans = rules.get("plans") or {}
    if not plan_name:
        return "Starr Smart Health", plans["Starr Smart Health"]
    low = plan_name.strip().lower()
    for canonical, cfg in plans.items():
        if low == canonical.lower():
            return canonical, cfg
        for alias in cfg.get("aliases") or []:
            if alias.lower() in low:
                return canonical, cfg
    return "Starr Smart Health", plans["Starr Smart Health"]


def categorize_line_item(description: str, rules: Dict[str, Any]) -> tuple[str, bool]:
    """Return (category, is_non_payable)."""
    low = re.sub(r"[^a-z0-9\s.]", " ", (description or "").lower())
    low = re.sub(r"\s+", " ", low).strip()

    # Check non-payables (Clause 5.1) first
    for alias in (rules.get("non_payable_items") or {}).get("aliases") or []:
        if alias in low:
            return "non_payable", True

    # Check medical categories for proportionate deduction (Clause 4.2)
    cat_kws = (rules.get("proportionate_deduction") or {}).get("category_keywords") or {}
    for category, kws in cat_kws.items():
        for kw in kws:
            if kw in low:
                return category, False

    return "other", False


def _parse_iso(s: Optional[str]) -> Optional[dt.date]:
    if not s:
        return None
    try:
        return dt.date.fromisoformat(str(s).strip()[:10])
    except ValueError:
        return None


def _months_between(start: dt.date, end: dt.date) -> float:
    return (end - start).days / 30.4375


def _age_at_admission(dob: Optional[str], adm: Optional[dt.date], fallback_age: Optional[int]) -> Optional[int]:
    if dob and adm:
        d = _parse_iso(dob)
        if d:
            return adm.year - d.year - ((adm.month, adm.day) < (d.month, d.day))
    return fallback_age


def resolve_rule_version(adm_date: Optional[dt.date], rules: Dict[str, Any]) -> Dict[str, Any]:
    """Select the active policy-year rule version by admission_date (M7 cut-off: 2027-01-01)."""
    versions = rules.get("rule_versions") or {}
    v1 = versions.get("v1") or {
        "version": "1.0.0",
        "effective_from": "2000-01-01",
        "effective_to": "2026-12-31",
        "daycare_waives_room_rent": False,
        "non_network_copay_enabled": False,
        "non_network_copay_rate": 0.0,
        "max_total_copay_rate": 1.0,
    }
    if not adm_date:
        return v1

    for _key, cfg in sorted(versions.items(), key=lambda kv: str(kv[1].get("effective_from", "")), reverse=True):
        eff_from = _parse_iso(cfg.get("effective_from"))
        eff_to = _parse_iso(cfg.get("effective_to"))
        if eff_from and adm_date < eff_from:
            continue
        if eff_to and adm_date > eff_to:
            continue
        return cfg
    return v1


def classify_claim_type(
    summary_fields: Dict[str, Any],
    discharge_text: str = "",
    requested_claim_type: Optional[str] = None,
    rules: Optional[Dict[str, Any]] = None,
) -> tuple[str, str]:
    """Deterministically classify claim as 'daycare' or 'inpatient' (M7).

    Returns (claim_type, detection_reason).
    Treats a claim as 'daycare' when:
      - Explicitly submitted as 'daycare' / 'day_care', OR
      - Discharge summary / clinical text mentions 'day care' or 'day-care', OR
      - Admission date and discharge date are the same calendar date.
    """
    rules = rules or load_policy_rules()
    req = (requested_claim_type or "").strip().lower().replace("-", "").replace("_", "")
    if req == "daycare":
        return "daycare", "Explicitly marked as day-care claim"

    adm = _parse_iso(summary_fields.get("admission_date"))
    dis = _parse_iso(summary_fields.get("discharge_date"))
    if adm and dis and adm == dis:
        return "daycare", f"Same-day admission and discharge ({adm})"

    dc_cfg = (rules.get("claim_types") or {}).get("daycare") or {}
    phrases = dc_cfg.get("detection_phrases") or ["day care", "day-care", "daycare"]
    haystack = " ".join(
        [
            discharge_text or "",
            str(summary_fields.get("procedure") or ""),
            str(summary_fields.get("diagnosis") or ""),
            str(summary_fields.get("room_type") or ""),
        ]
    ).lower()
    for ph in phrases:
        if ph.lower() in haystack:
            return "daycare", f"Discharge summary/documents indicate '{ph}'"

    return "inpatient", "Standard in-patient hospitalisation (>= 24h)"


def adjudicate_claim(
    line_items: List[Dict[str, Any]],
    summary_fields: Dict[str, Any],
    policy: Optional[Dict[str, Any]],
    fraud_signals: List[Dict[str, Any]],
    claim_type: Optional[str] = "inpatient",
    network: Optional[bool] = True,
    discharge_text: str = "",
    rules: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Deterministic, date-versioned adjudication engine (M3 + M7).

    Policy-year versioning by admission_date:
      - v1.0 (< 2027-01-01): Baseline rules (no day-care room waiver, no non-network co-pay)
      - v2.0 (>= 2027-01-01):
          1. Day-care claims waive room-rent cap & proportionate deduction (clauses 4.1, 4.2)
          2. Non-network hospitals carry 15% co-pay stacked on age/plan co-pay, capped at 30% (clause 6.2)

    Applies in exact policy wording order:
      1. Waiting periods (3.1 initial 30d except accidents, 3.2 specific 24m) — skipped on impossible_dates
      2. General exclusions (5.2 cosmetic / self-inflicted / outside India)
      3. Non-payable items (5.1)
      4. Room rent cap (4.1) & proportionate deduction (4.2) — waived for day-care in v2.0
      5. Procedure sub-limits (4.3 cataract) — after other deductions
      6. Sum insured cap (1.3)
      7. Co-payment (6.1 base/age + 6.2 non-network 15% in v2.0, capped at 30%)
      8. Fraud / quality signals (7.4) -> decision = "query"
    """
    rules = rules or load_policy_rules()
    settings = get_settings()
    policy = policy or {}

    plan_name, plan_cfg = resolve_plan_config(policy.get("plan"), rules)
    sum_insured = float(policy.get("sum_insured") or 500_000)
    diagnosis = str(summary_fields.get("diagnosis") or "")
    procedure = str(summary_fields.get("procedure") or "")
    diag_low = f"{diagnosis} {procedure}".lower()

    adm_date = _parse_iso(summary_fields.get("admission_date"))
    pol_start = _parse_iso(policy.get("first_policy_start_date"))
    age = _age_at_admission(policy.get("dob"), adm_date, policy.get("age") or summary_fields.get("patient_age"))

    # Resolve date-versioned rules (v1.0 before 2027-01-01, v2.0 on/after 2027-01-01)
    rv = resolve_rule_version(adm_date, rules)
    rules_version = str(rv.get("version") or "1.0.0")
    daycare_waives_rr = bool(rv.get("daycare_waives_room_rent", False))
    non_net_enabled = bool(rv.get("non_network_copay_enabled", False))
    non_net_rate = float(rv.get("non_network_copay_rate", 0.0))
    non_net_clause = str(rv.get("non_network_copay_clause", "6.2"))
    max_copay_rate = float(rv.get("max_total_copay_rate", 1.0))

    # Classify claim type deterministically ("inpatient" | "daycare")
    detected_claim_type, claim_type_reason = classify_claim_type(
        summary_fields=summary_fields,
        discharge_text=discharge_text,
        requested_claim_type=claim_type,
        rules=rules,
    )
    is_daycare = detected_claim_type == "daycare"
    # Normalize unknown network to True (no penalty) unless explicitly False
    is_non_network = network is False

    total_billed = round(sum(float(li["billed_amount"]) for li in line_items), 2)
    cited_clauses: set[str] = set()
    reasons: List[str] = [f"Claim type: {detected_claim_type} ({claim_type_reason}; rules v{rules_version})"]
    if is_daycare:
        cited_clauses.add("1.1")

    breakdown: Dict[str, Any] = {
        "rules_version": rules_version,
        "plan": plan_name,
        "uin": plan_cfg.get("uin"),
        "sum_insured": sum_insured,
        "claim_type": detected_claim_type,
        "claim_type_reason": claim_type_reason,
        "daycare_room_waiver_applied": False,
        "network": network,
        "member_age_at_admission": age,
        "total_billed": total_billed,
        "non_payable_deduction": 0.0,
        "room_rent_limit_per_day": None,
        "actual_room_rate_per_day": None,
        "proportionate_ratio": 1.0,
        "room_and_proportionate_deduction": 0.0,
        "sub_limit_applied": None,
        "sub_limit_deduction": 0.0,
        "sum_insured_deduction": 0.0,
        "base_copay_rate": 0.0,
        "non_network_copay_rate": 0.0,
        "raw_combined_copay_rate": 0.0,
        "copay_cap_applied": False,
        "copay_rate": 0.0,
        "copay_deduction": 0.0,
        "waiting_period_rejection": None,
        "general_exclusion_rejection": None,
        "final_payable": 0.0,
    }

    # --- Step 1: Check waiting periods (3.1 & 3.2) ---
    # Skip waiting-period rejection when dates themselves are flagged as impossible/inconsistent
    # so suspicious claims route to "query" for officer review rather than auto-rejecting.
    has_impossible_dates = any(s.get("flag_type") == "impossible_dates" for s in fraud_signals)
    wp_cfg = rules.get("waiting_periods") or {}
    is_accident = any(kw in diag_low for kw in wp_cfg.get("accident_keywords") or [])
    if not has_impossible_dates and adm_date and pol_start and adm_date >= pol_start:
        days_since_start = (adm_date - pol_start).days
        months_since_start = _months_between(pol_start, adm_date)

        # 3.1 Initial 30-day waiting period (accidents exempt)
        if not is_accident and days_since_start < int(wp_cfg.get("initial_days", 30)):
            clause = wp_cfg.get("initial_clause", "3.1")
            cited_clauses.add(clause)
            msg = f"Initial waiting period of {wp_cfg.get('initial_days', 30)} days not completed ({days_since_start} days since policy start {pol_start}) (clause {clause})"
            reasons.append(msg)
            breakdown["waiting_period_rejection"] = msg
            return _rejected_result(line_items, breakdown, cited_clauses, reasons, detected_claim_type, rules_version)

        # 3.2 Specific 24-month waiting period
        specific_match = next(
            (kw for kw in wp_cfg.get("specific_conditions") or [] if kw in diag_low),
            None,
        )
        if specific_match and months_since_start < int(wp_cfg.get("specific_months", 24)):
            clause = wp_cfg.get("specific_clause", "3.2")
            cited_clauses.add(clause)
            msg = f"Specific waiting period of {wp_cfg.get('specific_months', 24)} months for {specific_match} not completed ({months_since_start:.1f} months since {pol_start}) (clause {clause})"
            reasons.append(msg)
            breakdown["waiting_period_rejection"] = msg
            return _rejected_result(line_items, breakdown, cited_clauses, reasons, detected_claim_type, rules_version)

    # --- Step 2: General exclusions (5.2) ---
    ex_cfg = rules.get("general_exclusions") or {}
    ex_hit = next((kw for kw in ex_cfg.get("keywords") or [] if kw in diag_low), None)
    if ex_hit:
        clause = ex_cfg.get("clause", "5.2")
        cited_clauses.add(clause)
        msg = f"Excluded condition/treatment '{ex_hit}' under general exclusions (clause {clause})"
        reasons.append(msg)
        breakdown["general_exclusion_rejection"] = msg
        return _rejected_result(line_items, breakdown, cited_clauses, reasons, detected_claim_type, rules_version)

    # --- Step 3: Determine room rent limit (4.1) & proportionate ratio (4.2) ---
    rr_cfg = plan_cfg.get("room_rent") or {}
    room_type = str(summary_fields.get("room_type") or "Single room")
    is_icu = "icu" in room_type.lower()

    if rr_cfg.get("mode") == "percent_sum_insured":
        pct = float(rr_cfg.get("icu_pct", 0.02) if is_icu else rr_cfg.get("normal_pct", 0.01))
        room_limit_per_day = round(sum_insured * pct, 2)
    else:
        room_limit_per_day = float(
            rr_cfg.get("icu_limit", 12000) if is_icu else rr_cfg.get("normal_limit", 6000)
        )

    actual_room_rate = summary_fields.get("room_rate_per_day")
    stay_days = summary_fields.get("stay_days")
    room_rent_billed = sum(
        float(li["billed_amount"])
        for li in line_items
        if categorize_line_item(li["description"], rules)[0] == "room_rent"
    )
    if not actual_room_rate and room_rent_billed > 0 and stay_days and stay_days > 0:
        actual_room_rate = round(room_rent_billed / stay_days, 2)

    prop_ratio = 1.0
    if is_daycare and daycare_waives_rr:
        # M7 (v2.0): Day-care procedures are exempt from room-rent cap & proportionate deduction
        breakdown["daycare_room_waiver_applied"] = True
        cited_clauses.add("4.4")
        reasons.append("Day-care procedure exempt from room-rent cap & proportionate deduction (clause 4.4)")
    elif actual_room_rate and actual_room_rate > room_limit_per_day + 0.01:
        prop_ratio = room_limit_per_day / float(actual_room_rate)
        cited_clauses.add(rr_cfg.get("clause", "4.1"))
        cited_clauses.add((rules.get("proportionate_deduction") or {}).get("clause", "4.2"))

    breakdown["room_rent_limit_per_day"] = room_limit_per_day
    breakdown["actual_room_rate_per_day"] = actual_room_rate
    breakdown["proportionate_ratio"] = round(prop_ratio, 6)

    affected_cats = set((rules.get("proportionate_deduction") or {}).get("affected_categories") or [])

    # --- Step 4: Per-line deductions (5.1 non-payables, 4.1 room cap, 4.2 proportionate) ---
    evaluated_items: List[Dict[str, Any]] = []
    non_payable_total = 0.0
    room_prop_total = 0.0
    subtotal_after_lines = 0.0

    for idx, li in enumerate(line_items):
        desc = str(li.get("description") or "Item")
        billed = round(float(li.get("billed_amount") or 0.0), 2)
        cat, is_np = categorize_line_item(desc, rules)

        if is_np:
            ded = billed
            pay = 0.0
            ded_type = "non_payable"
            clause = "5.1"
            reason = "Non-payable item excluded under clause 5.1"
            cited_clauses.add("5.1")
            non_payable_total += ded
        elif prop_ratio < 1.0 and cat == "room_rent":
            pay = round(billed * prop_ratio, 2)
            ded = round(billed - pay, 2)
            ded_type = "room_rent_cap"
            clause = "4.1"
            reason = (
                f"Room rent capped at INR {room_limit_per_day:,.0f}/day "
                f"(actual INR {actual_room_rate:,.0f}/day; ratio {prop_ratio:.4f}) (clauses 4.1, 4.2)"
            )
            room_prop_total += ded
        elif prop_ratio < 1.0 and cat in affected_cats:
            pay = round(billed * prop_ratio, 2)
            ded = round(billed - pay, 2)
            ded_type = "proportionate"
            clause = "4.2"
            reason = (
                f"Proportionate deduction applied ({prop_ratio*100:.2f}% payable) due to room rent exceeding "
                f"INR {room_limit_per_day:,.0f}/day limit (clause 4.2)"
            )
            room_prop_total += ded
        else:
            pay = billed
            ded = 0.0
            ded_type = "none"
            clause = "4.4" if (is_daycare and daycare_waives_rr and cat in (affected_cats | {"room_rent"})) else "2.1"
            if is_daycare and daycare_waives_rr and cat in (affected_cats | {"room_rent"}):
                reason = "Day-care claim: room-rent cap & proportionate deduction waived (clause 4.4)"
            elif cat in ("pharmacy", "implants", "consumables", "diagnostics") and prop_ratio < 1.0:
                reason = "Exempt from proportionate deduction per clause 4.2 — payable in full"
            else:
                reason = "Payable as per policy (clause 2.1)"

        subtotal_after_lines += pay
        evaluated_items.append(
            {
                "page_id": li.get("page_id"),
                "line_index": li.get("line_index", idx),
                "description": desc,
                "category": cat,
                "billed_amount": billed,
                "deducted_amount": round(ded, 2),
                "payable_amount": round(pay, 2),
                "deduction_type": ded_type,
                "reason": reason,
                "clause": clause,
                "bbox": li.get("bbox"),
            }
        )

    breakdown["non_payable_deduction"] = round(non_payable_total, 2)
    breakdown["room_and_proportionate_deduction"] = round(room_prop_total, 2)

    payable = subtotal_after_lines

    # --- Step 5: Procedure sub-limits (4.3 cataract) ---
    for sub_name, sub_cfg in (plan_cfg.get("sub_limits") or {}).items():
        if any(kw in diag_low for kw in sub_cfg.get("keywords") or []):
            limit_amt = float(sub_cfg.get("amount") or 0)
            clause = sub_cfg.get("clause", "4.3")
            cited_clauses.add(clause)
            if payable > limit_amt:
                sub_ded = round(payable - limit_amt, 2)
                breakdown["sub_limit_applied"] = f"{sub_name.title()} sub-limit INR {int(limit_amt):,}"
                breakdown["sub_limit_deduction"] = sub_ded
                scale = limit_amt / payable if payable > 0 else 0
                for item in evaluated_items:
                    if item["payable_amount"] > 0:
                        new_p = round(item["payable_amount"] * scale, 2)
                        item["deducted_amount"] = round(item["billed_amount"] - new_p, 2)
                        item["payable_amount"] = new_p
                        item["deduction_type"] = "sub_limit"
                        item["clause"] = clause
                        item["reason"] = f"{item['reason']}; capped by {sub_name} sub-limit INR {int(limit_amt):,} (clause {clause})"
                payable = limit_amt
                reasons.append(f"{sub_name.title()} sub-limit INR {int(limit_amt):,} (clause {clause})")

    # --- Step 6: Sum insured cap (1.3) ---
    if payable > sum_insured:
        si_ded = round(payable - sum_insured, 2)
        breakdown["sum_insured_deduction"] = si_ded
        payable = sum_insured
        cited_clauses.add("1.3")
        reasons.append(f"Capped at sum insured INR {int(sum_insured):,} (clause 1.3)")

    # --- Step 7: Co-payment (6.1 base/age + M7 6.2 non-network 15%, capped at 30%) ---
    base_copay_rate = 0.0
    copay_clause = (plan_cfg.get("copay") or {}).get("clause", "6.1")
    for rule in (plan_cfg.get("copay") or {}).get("rules") or []:
        rtype = rule.get("type")
        if rtype == "always":
            base_copay_rate += float(rule.get("rate") or 0)
        elif rtype == "age_gte" and age is not None and age >= int(rule.get("min_age", 61)):
            base_copay_rate += float(rule.get("rate") or 0)

    applied_non_net_rate = non_net_rate if (non_net_enabled and is_non_network) else 0.0
    raw_combined = round(base_copay_rate + applied_non_net_rate, 6)
    effective_copay_rate = min(raw_combined, max_copay_rate)
    cap_applied = raw_combined > max_copay_rate + 1e-9

    breakdown["base_copay_rate"] = base_copay_rate
    breakdown["non_network_copay_rate"] = applied_non_net_rate
    breakdown["raw_combined_copay_rate"] = raw_combined
    breakdown["copay_cap_applied"] = cap_applied

    if effective_copay_rate > 0 and payable > 0:
        copay_ded = round(payable * effective_copay_rate, 2)
        payable = round(payable - copay_ded, 2)
        breakdown["copay_rate"] = effective_copay_rate
        breakdown["copay_deduction"] = copay_ded

        if base_copay_rate > 0:
            cited_clauses.add(copay_clause)
        if applied_non_net_rate > 0:
            cited_clauses.add(non_net_clause)

        if applied_non_net_rate > 0 and base_copay_rate > 0:
            if cap_applied:
                reasons.append(
                    f"Co-pay {int(round(effective_copay_rate * 100))}% (base {int(round(base_copay_rate*100))}% clause {copay_clause} + "
                    f"non-network {int(round(applied_non_net_rate*100))}% clause {non_net_clause} = "
                    f"{int(round(raw_combined*100))}%, capped at {int(round(max_copay_rate*100))}%)"
                )
            else:
                reasons.append(
                    f"Co-pay {int(round(effective_copay_rate * 100))}% (base {int(round(base_copay_rate*100))}% clause {copay_clause} + "
                    f"non-network {int(round(applied_non_net_rate*100))}% clause {non_net_clause})"
                )
        elif applied_non_net_rate > 0:
            reasons.append(f"Non-network hospital co-pay {int(round(applied_non_net_rate * 100))}% (clause {non_net_clause})")
        else:
            reasons.append(f"Co-pay {int(round(effective_copay_rate * 100))}% (clause {copay_clause})")

        for item in evaluated_items:
            if item["payable_amount"] > 0:
                new_p = round(item["payable_amount"] * (1.0 - effective_copay_rate), 2)
                item["deducted_amount"] = round(item["billed_amount"] - new_p, 2)
                item["payable_amount"] = new_p
                item["reason"] = f"{item['reason']}; {int(round(effective_copay_rate*100))}% co-pay"

    final_payable = float(round(payable))
    breakdown["final_payable"] = final_payable

    # --- Step 8: Determine decision (approve | partial | reject | query) ---
    tolerance = float(
        rules.get("approve_deduction_tolerance_ratio", settings.APPROVE_DEDUCTION_TOLERANCE_RATIO)
    )
    high_flags = [s for s in fraud_signals if s.get("severity") in ("high", "medium")]
    if high_flags:
        decision = "query"
        cited_clauses.add("7.4")
        flag_msgs = []
        for s in high_flags:
            if s["flag_type"] == "total_mismatch":
                flag_msgs.append("Bill total does not match its line items (clause 7.4)")
            elif s["flag_type"] == "impossible_dates":
                flag_msgs.append("Discharge date before admission date or conflicting dates on documents (clause 7.4)")
            elif s["flag_type"] == "duplicate_bill":
                flag_msgs.append("Duplicate bill detected across submissions (clause 7.4)")
            elif s["flag_type"] == "name_age_mismatch":
                flag_msgs.append("Patient name or age mismatch across documents/policy (clause 7.4)")
            else:
                flag_msgs.append(f"{s['summary']} (clause 7.4)")
        reasons = flag_msgs + reasons
    elif total_billed <= 0 or final_payable <= 0:
        decision = "reject"
    elif (
        (total_billed - final_payable) / total_billed <= tolerance
        and prop_ratio >= 1.0
        and effective_copay_rate == 0
        and not breakdown["sub_limit_applied"]
    ):
        decision = "approve"
    else:
        decision = "partial"

    if not any("Payable as per policy" in r for r in reasons):
        reasons.append("Payable as per policy")

    return {
        "decision": decision,
        "payable_amount": final_payable,
        "claim_type": detected_claim_type,
        "rules_version": rules_version,
        "reason": "; ".join(dict.fromkeys(reasons)),
        "cited_clauses": sorted(cited_clauses),
        "line_items": evaluated_items,
        "rule_breakdown": breakdown,
    }


def _rejected_result(
    line_items: List[Dict[str, Any]],
    breakdown: Dict[str, Any],
    cited_clauses: set[str],
    reasons: List[str],
    claim_type: str,
    rules_version: str,
) -> Dict[str, Any]:
    clause = next(iter(cited_clauses), "3.1")
    reason_text = "; ".join(reasons)
    evaluated = []
    for idx, li in enumerate(line_items):
        billed = round(float(li.get("billed_amount") or 0.0), 2)
        evaluated.append(
            {
                "page_id": li.get("page_id"),
                "line_index": li.get("line_index", idx),
                "description": str(li.get("description") or "Item"),
                "category": "rejected",
                "billed_amount": billed,
                "deducted_amount": billed,
                "payable_amount": 0.0,
                "deduction_type": "waiting_period" if clause.startswith("3.") else "exclusion",
                "reason": reason_text,
                "clause": clause,
                "bbox": li.get("bbox"),
            }
        )
    breakdown["final_payable"] = 0.0
    return {
        "decision": "reject",
        "payable_amount": 0.0,
        "claim_type": claim_type,
        "rules_version": rules_version,
        "reason": reason_text,
        "cited_clauses": sorted(cited_clauses),
        "line_items": evaluated,
        "rule_breakdown": breakdown,
    }
