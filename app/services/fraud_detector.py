from __future__ import annotations

import datetime as dt
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.database import Claim, ClaimPage
from app.services.document_processor import hamming_distance_hex


def _norm_text(s: Optional[str]) -> str:
    if not s:
        return ""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _norm_name(s: Optional[str]) -> str:
    if not s:
        return ""
    cleaned = re.sub(r"\b(mr|mrs|ms|shri|smt|dr)\.?\b", "", s.lower())
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _name_similarity(a: str, b: str) -> float:
    na, nb = _norm_name(a), _norm_name(b)
    if not na or not nb:
        return 1.0
    if na == nb:
        return 1.0
    return SequenceMatcher(None, na, nb).ratio()


def _parse_iso(s: Optional[str]) -> Optional[dt.date]:
    if not s:
        return None
    try:
        return dt.date.fromisoformat(str(s).strip()[:10])
    except ValueError:
        return None


def _age_on_date(dob: dt.date, on_date: dt.date) -> int:
    return on_date.year - dob.year - ((on_date.month, on_date.day) < (dob.month, dob.day))


def detect_fraud_signals(
    db: Session,
    claim_pk: str,
    claim_id: str,
    summary_fields: Dict[str, Any],
    doc_observations: List[Dict[str, Any]],
    pages_meta: List[Dict[str, Any]],
    printed_total: Optional[float],
    computed_total: Optional[float],
    policy: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Run M4 fraud & quality checks.

    Returns list of signal dicts with exact flag_type values:
    duplicate_bill | impossible_dates | total_mismatch | name_age_mismatch
    """
    signals: List[Dict[str, Any]] = []
    seen_flags: set[str] = set()

    def add_signal(flag_type: str, severity: str, summary: str, evidence: Dict[str, Any]):
        signals.append(
            {
                "flag_type": flag_type,
                "severity": severity,
                "summary": summary,
                "evidence": evidence,
                "clause": "7.4",
            }
        )
        seen_flags.add(flag_type)

    # ------------------------------------------------------------------
    # 1. total_mismatch (bill printed total != sum of extracted line items)
    # ------------------------------------------------------------------
    if printed_total is not None and computed_total is not None and computed_total > 0:
        diff = round(printed_total - computed_total, 2)
        if abs(diff) > 10.0:
            add_signal(
                "total_mismatch",
                "high",
                f"Bill printed total INR {printed_total:,.2f} does not match sum of line items INR {computed_total:,.2f} (diff: INR {diff:+,.2f}).",
                {
                    "printed_total": printed_total,
                    "computed_total": computed_total,
                    "difference": diff,
                },
            )

    # ------------------------------------------------------------------
    # 2. impossible_dates (discharge < admission, stay > 180d, cross-doc conflict)
    # ------------------------------------------------------------------
    adm_dates: List[tuple[str, dt.date]] = []
    dis_dates: List[tuple[str, dt.date]] = []

    for obs in doc_observations:
        label = f"{obs.get('doc_type')}:{obs.get('filename')}"
        ad = _parse_iso(obs.get("admission_date"))
        dd = _parse_iso(obs.get("discharge_date"))
        if ad:
            adm_dates.append((label, ad))
        if dd:
            dis_dates.append((label, dd))
        if ad and dd:
            if dd < ad:
                add_signal(
                    "impossible_dates",
                    "high",
                    f"Discharge date ({dd}) is before admission date ({ad}) on {label}.",
                    {"document": label, "admission_date": str(ad), "discharge_date": str(dd)},
                )
            elif (dd - ad).days > 180:
                add_signal(
                    "impossible_dates",
                    "medium",
                    f"Implausible hospital stay of {(dd - ad).days} days ({ad} to {dd}) on {label}.",
                    {"document": label, "stay_days": (dd - ad).days},
                )

    if "impossible_dates" not in seen_flags:
        m_ad = _parse_iso(summary_fields.get("admission_date"))
        m_dd = _parse_iso(summary_fields.get("discharge_date"))
        if m_ad and m_dd and m_dd < m_ad:
            add_signal(
                "impossible_dates",
                "high",
                f"Merged discharge date ({m_dd}) is before admission date ({m_ad}).",
                {"admission_date": str(m_ad), "discharge_date": str(m_dd)},
            )

    if "impossible_dates" not in seen_flags:
        unique_adm = {d for _, d in adm_dates}
        unique_dis = {d for _, d in dis_dates}
        if len(unique_adm) > 1 or len(unique_dis) > 1:
            add_signal(
                "impossible_dates",
                "high",
                "Admission or discharge dates disagree across submitted documents.",
                {
                    "admission_dates": [{k: str(v)} for k, v in adm_dates],
                    "discharge_dates": [{k: str(v)} for k, v in dis_dates],
                },
            )

    # ------------------------------------------------------------------
    # 3. name_age_mismatch (cross-document AND vs SOAP core policy record)
    # ------------------------------------------------------------------
    names = [
        (f"{o.get('doc_type')}:{o.get('filename')}", o.get("patient_name"))
        for o in doc_observations
        if o.get("patient_name")
    ]
    ages = [
        (f"{o.get('doc_type')}:{o.get('filename')}", int(o["patient_age"]))
        for o in doc_observations
        if o.get("patient_age") is not None
    ]

    # Compare document names pairwise
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            sim = _name_similarity(names[i][1], names[j][1])
            if sim < 0.72:
                add_signal(
                    "name_age_mismatch",
                    "high",
                    f"Patient name mismatch between {names[i][0]} ('{names[i][1]}') and {names[j][0]} ('{names[j][1]}').",
                    {"doc_a": names[i], "doc_b": names[j], "similarity": round(sim, 3)},
                )
                break
        if "name_age_mismatch" in seen_flags:
            break

    # Compare document ages pairwise
    if "name_age_mismatch" not in seen_flags and len(ages) >= 2:
        for i in range(len(ages)):
            for j in range(i + 1, len(ages)):
                if abs(ages[i][1] - ages[j][1]) >= 2:
                    add_signal(
                        "name_age_mismatch",
                        "high",
                        f"Patient age mismatch between {ages[i][0]} ({ages[i][1]}) and {ages[j][0]} ({ages[j][1]}).",
                        {"doc_a": ages[i], "doc_b": ages[j]},
                    )
                    break
            if "name_age_mismatch" in seen_flags:
                break

    # Compare against core policy record from SOAP
    if policy and "name_age_mismatch" not in seen_flags:
        pol_name = policy.get("member_name")
        doc_name = summary_fields.get("patient_name")
        if pol_name and doc_name and _name_similarity(pol_name, doc_name) < 0.72:
            add_signal(
                "name_age_mismatch",
                "high",
                f"Document patient name ('{doc_name}') does not match policy member ('{pol_name}').",
                {"document_name": doc_name, "policy_member_name": pol_name},
            )
        elif policy.get("age") is not None and summary_fields.get("patient_age") is not None:
            p_age = int(policy["age"])
            d_age = int(summary_fields["patient_age"])
            if abs(p_age - d_age) >= 2:
                add_signal(
                    "name_age_mismatch",
                    "high",
                    f"Document patient age ({d_age}) does not match policy member age ({p_age}).",
                    {"document_age": d_age, "policy_age": p_age},
                )
        elif policy.get("dob") and summary_fields.get("admission_date") and summary_fields.get("patient_age") is not None:
            dob = _parse_iso(policy["dob"])
            adm = _parse_iso(summary_fields["admission_date"])
            if dob and adm:
                expected_age = _age_on_date(dob, adm)
                d_age = int(summary_fields["patient_age"])
                if abs(expected_age - d_age) >= 2:
                    add_signal(
                        "name_age_mismatch",
                        "high",
                        f"Document age ({d_age}) does not match DOB-derived age ({expected_age}) on admission.",
                        {"document_age": d_age, "dob_age": expected_age, "dob": str(dob)},
                    )

    # ------------------------------------------------------------------
    # 4. duplicate_bill (intra-claim & cross-claim bill_no / dHash / tuple)
    # ------------------------------------------------------------------
    bill_pages_cur = [p for p in pages_meta if p.get("doc_type") == "bill"]
    # Intra-claim duplicate bill check
    if len(bill_pages_cur) > 1:
        for i in range(len(bill_pages_cur)):
            for j in range(i + 1, len(bill_pages_cur)):
                pa, pb = bill_pages_cur[i], bill_pages_cur[j]
                same_sha = pa.get("sha256") and pa.get("sha256") == pb.get("sha256")
                near_hash = pa.get("dhash") and pb.get("dhash") and hamming_distance_hex(pa["dhash"], pb["dhash"]) <= 6
                if same_sha or near_hash:
                    add_signal(
                        "duplicate_bill",
                        "high",
                        f"Duplicate bill page detected inside claim ({pa.get('filename')} and {pb.get('filename')}).",
                        {"scope": "intra_claim", "files": [pa.get("filename"), pb.get("filename")]},
                    )
                    break
            if "duplicate_bill" in seen_flags:
                break

    # Cross-claim bill number match
    cur_bill_no = _norm_text(summary_fields.get("bill_number"))
    if "duplicate_bill" not in seen_flags and cur_bill_no and len(cur_bill_no) >= 5:
        other_claims = (
            db.query(Claim)
            .filter(Claim.id != claim_pk, Claim.claim_id != claim_id, Claim.bill_number.isnot(None))
            .all()
        )
        for oc in other_claims:
            if _norm_text(oc.bill_number) == cur_bill_no:
                add_signal(
                    "duplicate_bill",
                    "high",
                    f"Bill number '{summary_fields.get('bill_number')}' was already submitted under claim {oc.claim_id}.",
                    {
                        "scope": "cross_claim_bill_no",
                        "matched_claim_id": oc.claim_id,
                        "bill_number": summary_fields.get("bill_number"),
                    },
                )
                break

    # Cross-claim perceptual hash match on bill pages
    if "duplicate_bill" not in seen_flags and bill_pages_cur:
        other_bill_pages = (
            db.query(ClaimPage, Claim.claim_id)
            .join(Claim, ClaimPage.claim_pk == Claim.id)
            .filter(
                ClaimPage.claim_pk != claim_pk,
                Claim.claim_id != claim_id,
                ClaimPage.doc_type == "bill",
                ClaimPage.dhash.isnot(None),
            )
            .all()
        )
        for pa in bill_pages_cur:
            dh = pa.get("dhash")
            if not dh:
                continue
            for obp, oc_id in other_bill_pages:
                dist = hamming_distance_hex(dh, obp.dhash)
                if dist <= 6:
                    add_signal(
                        "duplicate_bill",
                        "high",
                        f"Bill image '{pa.get('filename')}' visually matches bill '{obp.filename}' in claim {oc_id} (dHash distance {dist}).",
                        {
                            "scope": "cross_claim_dhash",
                            "matched_claim_id": oc_id,
                            "matched_file": obp.filename,
                            "hamming_distance": dist,
                        },
                    )
                    break
            if "duplicate_bill" in seen_flags:
                break

    # Cross-claim identical (patient_name, admission_date, computed_total/total_billed)
    if "duplicate_bill" not in seen_flags:
        cur_name = _norm_name(summary_fields.get("patient_name"))
        cur_adm = summary_fields.get("admission_date")
        cur_amt = computed_total or printed_total
        if cur_name and cur_adm and cur_amt and cur_amt > 0:
            cands = (
                db.query(Claim)
                .filter(
                    Claim.id != claim_pk,
                    Claim.claim_id != claim_id,
                    Claim.admission_date == cur_adm,
                )
                .all()
            )
            for oc in cands:
                oc_amt = oc.computed_total or oc.total_billed or oc.printed_total or 0
                if _norm_name(oc.patient_name) == cur_name and abs(float(oc_amt) - float(cur_amt)) <= 5.0:
                    add_signal(
                        "duplicate_bill",
                        "high",
                        f"Duplicate claim/bill matching {oc.claim_id} (same patient, admission date {cur_adm}, and amount INR {cur_amt:,.2f}).",
                        {
                            "scope": "cross_claim_signature",
                            "matched_claim_id": oc.claim_id,
                            "admission_date": cur_adm,
                            "amount": cur_amt,
                        },
                    )
                    break

    return signals
