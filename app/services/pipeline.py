from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database import (
    AuditLog,
    Claim,
    ClaimLineItem,
    ClaimPage,
    FraudSignal,
    PolicyCache,
    SoapSubmission,
    new_id,
    utcnow,
)
from app.services.clause_reasoner import generate_clause_reasoning
from app.services.document_processor import (
    compute_sha256,
    hamming_distance_hex,
    render_file_to_images,
)
from app.services.fraud_detector import detect_fraud_signals
from app.services.ocr_extractor import merge_claim_extractions, process_page
from app.services.rules_engine import adjudicate_claim
from app.services.soap_client import SoapFaultError, get_soap_client

logger = logging.getLogger(__name__)


def _download_file(url: str, dest_dir: Path, idx: int) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    parsed = urlparse(url)
    raw_name = Path(parsed.path).name or f"file_{idx}.pdf"
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", raw_name)
    out_path = dest_dir / safe_name
    if out_path.exists():
        out_path = dest_dir / f"{idx}_{safe_name}"

    with httpx.Client(timeout=45.0, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
    return out_path


def fetch_policy_with_cache(
    db: Session,
    claim_pk: str,
    policy_number: Optional[str],
    id_fallback: Optional[Dict[str, Any]],
    settings: Settings,
) -> Optional[Dict[str, Any]]:
    if not policy_number:
        if id_fallback and id_fallback.get("plan"):
            return id_fallback
        return None

    # Check local cache first (fast, resilient during SOAP latency/outages)
    cached = db.query(PolicyCache).filter(PolicyCache.policy_number == policy_number).first()
    if cached:
        return {
            "policy_number": cached.policy_number,
            "plan": cached.plan,
            "member_name": cached.member_name,
            "age": cached.age,
            "gender": cached.gender,
            "dob": cached.dob,
            "sum_insured": cached.sum_insured,
            "first_policy_start_date": cached.first_policy_start_date,
        }

    if not settings.SOAP_ENABLED:
        return id_fallback or None

    req_id = new_id("pol_")
    soap = get_soap_client()
    try:
        policy, latency_ms = soap.get_policy(policy_number)
        db.add(
            PolicyCache(
                policy_number=policy["policy_number"],
                plan=policy.get("plan"),
                member_name=policy.get("member_name"),
                age=policy.get("age"),
                gender=policy.get("gender"),
                dob=policy.get("dob"),
                sum_insured=policy.get("sum_insured"),
                first_policy_start_date=policy.get("first_policy_start_date"),
                raw_response=policy.get("raw") or {},
            )
        )
        db.add(
            SoapSubmission(
                claim_pk=claim_pk,
                request_id=req_id,
                operation="GetPolicy",
                status="success",
                request_payload={"PolicyNumber": policy_number},
                response_payload=policy.get("raw") or {},
                latency_ms=latency_ms,
            )
        )
        db.commit()
        return policy
    except SoapFaultError as exc:
        logger.warning("SOAP GetPolicy failed for %s: %s", policy_number, exc)
        db.add(
            SoapSubmission(
                claim_pk=claim_pk,
                request_id=req_id,
                operation="GetPolicy",
                status="failed",
                request_payload={"PolicyNumber": policy_number},
                error_message=str(exc),
            )
        )
        db.commit()
        return id_fallback or None
    except Exception as exc:
        logger.warning("SOAP GetPolicy error for %s: %s", policy_number, exc)
        return id_fallback or None


def run_claim_pipeline(
    db: Session,
    claim_pk: str,
    file_urls: Optional[List[str]] = None,
    local_files: Optional[List[Path]] = None,
    settings: Optional[Settings] = None,
) -> Claim:
    """End-to-end synchronous claim processing pipeline executed by async worker."""
    settings = settings or get_settings()
    claim = db.query(Claim).filter(Claim.id == claim_pk).first()
    if not claim:
        raise ValueError(f"Claim record not found: {claim_pk}")

    t_total_start = time.perf_counter()
    latencies: Dict[str, float] = {}
    total_in_tokens = 0
    total_out_tokens = 0

    claim.status = "processing"
    claim.progress = 10
    claim.current_step = "ingesting_files"
    claim.error_message = None
    db.commit()

    claim_dir = settings.storage_path / claim.id
    uploads_dir = claim_dir / "uploads"
    pages_dir = claim_dir / "pages"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    pages_dir.mkdir(parents=True, exist_ok=True)

    # Clear prior derived artifacts if retrying
    db.query(ClaimPage).filter(ClaimPage.claim_pk == claim.id).delete()
    db.query(ClaimLineItem).filter(ClaimLineItem.claim_pk == claim.id).delete()
    db.query(FraudSignal).filter(FraudSignal.claim_pk == claim.id).delete()
    db.commit()

    # 1. Gather local file paths (download URLs if provided)
    t0 = time.perf_counter()
    gathered: List[Path] = []
    if local_files:
        for p in local_files:
            if p.exists():
                gathered.append(p)
    if file_urls:
        for i, url in enumerate(file_urls):
            if url.startswith("http://") or url.startswith("https://"):
                gathered.append(_download_file(url, uploads_dir, i))
            else:
                local_p = Path(url)
                if local_p.exists():
                    gathered.append(local_p)
    if not gathered:
        # Check if uploads already exist on disk (e.g. job retry)
        gathered = sorted(p for p in uploads_dir.iterdir() if p.is_file())
    if not gathered:
        raise ValueError("No claim documents available for processing.")
    latencies["ingest_download_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    # 2. Render pages to PNG & detect intra-claim duplicates
    claim.progress = 25
    claim.current_step = "rendering_pages"
    db.commit()

    t0 = time.perf_counter()
    rendered_pages: List[Dict[str, Any]] = []
    seen_sha: Dict[str, str] = {}
    seen_dhash: List[tuple[str, str]] = []

    for fpath in gathered:
        f_sha = compute_sha256(fpath)
        try:
            r_pages = render_file_to_images(fpath, pages_dir, dpi=180)
        except Exception as exc:
            logger.warning("Skipping unreadable file %s in claim %s: %s", fpath.name, claim.claim_id, exc)
            db.add(
                AuditLog(
                    claim_pk=claim.id,
                    actor="system",
                    action="file_render_warning",
                    details={"filename": fpath.name, "error": str(exc)[:300]},
                )
            )
            continue
        for rp in r_pages:
            pid = new_id("pg_")
            is_dup = False
            dup_of = None
            if f_sha in seen_sha and len(r_pages) == 1:
                is_dup = True
                dup_of = seen_sha[f_sha]
            else:
                for prev_pid, prev_dh in seen_dhash:
                    if hamming_distance_hex(rp["dhash"], prev_dh) <= 10:
                        is_dup = True
                        dup_of = prev_pid
                        break
            if not is_dup:
                seen_sha[f_sha] = pid
                seen_dhash.append((pid, rp["dhash"]))
            rendered_pages.append(
                {
                    "id": pid,
                    "filename": fpath.name,
                    "page_number": rp["page_number"],
                    "file_path": str(fpath),
                    "image_path": str(rp["image_path"]),
                    "sha256": f_sha,
                    "dhash": rp["dhash"],
                    "is_duplicate": is_dup,
                    "duplicate_of_page_id": dup_of,
                }
            )
    if not rendered_pages:
        raise ValueError("No readable PDF/image pages could be rendered from the uploaded documents.")
    latencies["render_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    # 3. OCR, page classification & structured extraction
    claim.progress = 45
    claim.current_step = "ocr_and_extraction"
    db.commit()

    t0 = time.perf_counter()
    engines_used: set[str] = set()
    page_records: List[Dict[str, Any]] = []
    for idx, rp in enumerate(rendered_pages):
        res = process_page(Path(rp["image_path"]), rp["filename"], settings=settings)
        total_in_tokens += res.get("input_tokens", 0)
        total_out_tokens += res.get("output_tokens", 0)
        engines_used.add(res.get("ocr_engine", "local_rapidocr"))

        cp = ClaimPage(
            id=rp["id"],
            claim_pk=claim.id,
            filename=rp["filename"],
            page_number=rp["page_number"],
            file_path=rp["file_path"],
            image_path=rp["image_path"],
            sha256=rp["sha256"],
            dhash=rp["dhash"],
            is_duplicate=rp["is_duplicate"],
            duplicate_of_page_id=rp["duplicate_of_page_id"],
            doc_type=res["doc_type"],
            classification_confidence=res["classification_confidence"],
            is_handwritten=res["is_handwritten"],
            language=res["language"],
            ocr_text=res["ocr_text"],
            ocr_blocks=res["ocr_blocks"],
            extracted_json=res["extracted"],
            ocr_engine=res["ocr_engine"],
        )
        db.add(cp)
        page_records.append(
            {
                **rp,
                "doc_type": res["doc_type"],
                "classification_confidence": res["classification_confidence"],
                "is_handwritten": res["is_handwritten"],
                "language": res["language"],
                "ocr_text": res["ocr_text"],
                "extracted": res["extracted"],
            }
        )
        claim.progress = 45 + int(25 * ((idx + 1) / max(len(rendered_pages), 1)))
        db.commit()
    latencies["ocr_extract_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    # Merge extractions across pages
    merged = merge_claim_extractions(page_records)
    summary_fields = merged["fields"]
    if not claim.policy_number and summary_fields.get("policy_number"):
        claim.policy_number = summary_fields["policy_number"]

    # 4. Lookup member policy via SOAP core adapter (M6)
    claim.progress = 72
    claim.current_step = "soap_policy_lookup"
    db.commit()

    t0 = time.perf_counter()
    policy = fetch_policy_with_cache(
        db=db,
        claim_pk=claim.id,
        policy_number=claim.policy_number,
        id_fallback=merged.get("id_fallback"),
        settings=settings,
    )
    latencies["soap_policy_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    # 5. Fraud & quality signal detection (M4)
    claim.progress = 80
    claim.current_step = "fraud_detection"
    db.commit()

    t0 = time.perf_counter()
    fraud_signals = detect_fraud_signals(
        db=db,
        claim_pk=claim.id,
        claim_id=claim.claim_id,
        summary_fields=summary_fields,
        doc_observations=merged["doc_observations"],
        pages_meta=page_records,
        printed_total=merged["printed_total"],
        computed_total=merged["computed_total"],
        policy=policy,
    )
    latencies["fraud_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    # 6. Deterministic policy rules engine (M3 + M7 date-versioned)
    claim.progress = 86
    claim.current_step = "rules_adjudication"
    db.commit()

    discharge_text = "\n".join(
        p.get("ocr_text", "") for p in page_records if p.get("doc_type") in ("discharge", "bill", "other")
    )
    t0 = time.perf_counter()
    adj = adjudicate_claim(
        line_items=merged["line_items"],
        summary_fields=summary_fields,
        policy=policy,
        fraud_signals=fraud_signals,
        claim_type=claim.claim_type,
        network=claim.network,
        discharge_text=discharge_text,
    )
    latencies["rules_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    # 7. Clause reasoning with citations (M3)
    claim.progress = 92
    claim.current_step = "clause_reasoning"
    db.commit()

    t0 = time.perf_counter()
    reasoning, r_in_tok, r_out_tok = generate_clause_reasoning(
        plan_name=adj["rule_breakdown"]["plan"],
        decision=adj["decision"],
        payable_amount=adj["payable_amount"],
        total_billed=merged["total_billed"] or 0.0,
        cited_clauses=adj["cited_clauses"],
        rule_breakdown=adj["rule_breakdown"],
        fraud_signals=fraud_signals,
        summary_fields=summary_fields,
        settings=settings,
    )
    total_in_tokens += r_in_tok
    total_out_tokens += r_out_tok
    latencies["clause_reasoning_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    # 8. Persist everything + audit trail
    for li in adj["line_items"]:
        db.add(
            ClaimLineItem(
                claim_pk=claim.id,
                page_id=li.get("page_id"),
                line_index=li["line_index"],
                description=li["description"],
                category=li["category"],
                billed_amount=li["billed_amount"],
                deducted_amount=li["deducted_amount"],
                payable_amount=li["payable_amount"],
                deduction_type=li["deduction_type"],
                reason=li["reason"],
                clause=li["clause"],
                bbox=li.get("bbox"),
            )
        )

    fraud_flag_names: List[str] = []
    for sig in fraud_signals:
        db.add(
            FraudSignal(
                claim_pk=claim.id,
                flag_type=sig["flag_type"],
                severity=sig["severity"],
                summary=sig["summary"],
                evidence=sig["evidence"],
                clause=sig.get("clause", "7.4"),
            )
        )
        if sig["flag_type"] not in fraud_flag_names:
            fraud_flag_names.append(sig["flag_type"])

    if policy:
        claim.policy_plan = policy.get("plan")
        claim.policy_member_name = policy.get("member_name")
        claim.policy_age = policy.get("age")
        claim.policy_gender = policy.get("gender")
        claim.policy_dob = policy.get("dob")
        claim.policy_sum_insured = policy.get("sum_insured")
        claim.policy_first_start_date = policy.get("first_policy_start_date")

    claim.patient_name = summary_fields.get("patient_name")
    claim.patient_age = summary_fields.get("patient_age")
    claim.patient_gender = summary_fields.get("patient_gender")
    claim.admission_date = summary_fields.get("admission_date")
    claim.discharge_date = summary_fields.get("discharge_date")
    claim.diagnosis = summary_fields.get("diagnosis")
    claim.procedure = summary_fields.get("procedure")
    claim.hospital_name = summary_fields.get("hospital_name")
    claim.bill_number = summary_fields.get("bill_number")
    claim.room_type = summary_fields.get("room_type")
    claim.room_rate_per_day = summary_fields.get("room_rate_per_day")
    claim.stay_days = summary_fields.get("stay_days")
    claim.printed_total = merged["printed_total"]
    claim.computed_total = merged["computed_total"]
    claim.total_billed = merged["total_billed"]
    claim.field_sources = merged["field_sources"]
    claim.language_detected = merged["language_detected"]

    claim.claim_type = adj.get("claim_type", "inpatient")
    claim.rules_version = adj.get("rules_version", "1.0.0")
    claim.auto_decision = adj["decision"]
    claim.auto_payable_amount = adj["payable_amount"]
    claim.auto_reason = adj["reason"]
    claim.clause_reasoning = reasoning
    claim.cited_clauses = adj["cited_clauses"]
    claim.rule_breakdown = adj["rule_breakdown"]
    claim.fraud_flags = fraud_flag_names

    claim.ocr_provider_used = ",".join(sorted(engines_used))
    claim.input_tokens = total_in_tokens
    claim.output_tokens = total_out_tokens
    claim.cost_inr = settings.estimate_cost_inr(total_in_tokens, total_out_tokens)
    claim.latency_ms = latencies
    claim.total_latency_ms = round((time.perf_counter() - t_total_start) * 1000, 1)

    claim.status = "ready"
    claim.progress = 100
    claim.current_step = "ready"
    claim.completed_at = utcnow()

    db.add(
        AuditLog(
            claim_pk=claim.id,
            actor="copilot",
            action="auto_adjudicated",
            details={
                "decision": claim.auto_decision,
                "payable_amount": claim.auto_payable_amount,
                "total_billed": claim.total_billed,
                "claim_type": claim.claim_type,
                "rules_version": claim.rules_version,
                "network": claim.network,
                "fraud_flags": claim.fraud_flags,
                "cited_clauses": claim.cited_clauses,
                "ocr_engine": claim.ocr_provider_used,
                "cost_inr": claim.cost_inr,
                "total_latency_ms": claim.total_latency_ms,
            },
        )
    )
    db.commit()
    db.refresh(claim)
    return claim


def re_adjudicate_claim(
    db: Session,
    claim: Claim,
    network: Optional[bool] = None,
    claim_type: Optional[str] = None,
    actor: str = "officer",
    reason: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> Claim:
    """Re-run deterministic rules + clause reasoning without re-running OCR (e.g., when officer sets network status)."""
    settings = settings or get_settings()
    if network is not None:
        claim.network = network
    if claim_type is not None:
        claim.claim_type = claim_type

    raw_items = [
        {
            "page_id": li.page_id,
            "line_index": li.line_index,
            "description": li.description,
            "billed_amount": li.billed_amount,
            "bbox": li.bbox,
        }
        for li in sorted(claim.line_items, key=lambda x: x.line_index)
    ]
    summary_fields = {
        "patient_name": claim.patient_name,
        "patient_age": claim.patient_age,
        "patient_gender": claim.patient_gender,
        "admission_date": claim.admission_date,
        "discharge_date": claim.discharge_date,
        "diagnosis": claim.diagnosis,
        "procedure": claim.procedure,
        "room_type": claim.room_type,
        "room_rate_per_day": claim.room_rate_per_day,
        "stay_days": claim.stay_days,
    }
    policy = {
        "plan": claim.policy_plan,
        "member_name": claim.policy_member_name,
        "age": claim.policy_age,
        "gender": claim.policy_gender,
        "dob": claim.policy_dob,
        "sum_insured": claim.policy_sum_insured,
        "first_policy_start_date": claim.policy_first_start_date,
    }
    fraud_signals = [
        {
            "flag_type": f.flag_type,
            "severity": f.severity,
            "summary": f.summary,
            "evidence": f.evidence,
            "clause": f.clause,
        }
        for f in claim.fraud_signals
    ]
    discharge_text = "\n".join(p.ocr_text or "" for p in claim.pages if p.doc_type in ("discharge", "bill", "other"))

    adj = adjudicate_claim(
        line_items=raw_items,
        summary_fields=summary_fields,
        policy=policy,
        fraud_signals=fraud_signals,
        claim_type=claim_type if claim_type is not None else claim.claim_type,
        network=claim.network,
        discharge_text=discharge_text,
    )
    reasoning, _in_tok, _out_tok = generate_clause_reasoning(
        plan_name=adj["rule_breakdown"]["plan"],
        decision=adj["decision"],
        payable_amount=adj["payable_amount"],
        total_billed=claim.total_billed or 0.0,
        cited_clauses=adj["cited_clauses"],
        rule_breakdown=adj["rule_breakdown"],
        fraud_signals=fraud_signals,
        summary_fields=summary_fields,
        settings=settings,
    )

    db.query(ClaimLineItem).filter(ClaimLineItem.claim_pk == claim.id).delete()
    for li in adj["line_items"]:
        db.add(
            ClaimLineItem(
                claim_pk=claim.id,
                page_id=li.get("page_id"),
                line_index=li["line_index"],
                description=li["description"],
                category=li["category"],
                billed_amount=li["billed_amount"],
                deducted_amount=li["deducted_amount"],
                payable_amount=li["payable_amount"],
                deduction_type=li["deduction_type"],
                reason=li["reason"],
                clause=li["clause"],
                bbox=li.get("bbox"),
            )
        )

    old_pay = claim.auto_payable_amount
    old_dec = claim.auto_decision
    claim.claim_type = adj.get("claim_type", "inpatient")
    claim.rules_version = adj.get("rules_version", "1.0.0")
    claim.auto_decision = adj["decision"]
    claim.auto_payable_amount = adj["payable_amount"]
    claim.auto_reason = adj["reason"]
    claim.clause_reasoning = reasoning
    claim.cited_clauses = adj["cited_clauses"]
    claim.rule_breakdown = adj["rule_breakdown"]

    db.add(
        AuditLog(
            claim_pk=claim.id,
            actor=f"officer:{actor}",
            action="re_adjudicated",
            details={
                "reason": reason or "Updated network / claim_type attributes",
                "network": claim.network,
                "claim_type": claim.claim_type,
                "rules_version": claim.rules_version,
                "old_decision": old_dec,
                "new_decision": claim.auto_decision,
                "old_payable": old_pay,
                "new_payable": claim.auto_payable_amount,
            },
        )
    )
    db.commit()
    db.refresh(claim)
    return claim
