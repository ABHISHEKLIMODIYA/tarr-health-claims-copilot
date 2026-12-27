from __future__ import annotations

import logging
import re
import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import (
    AuditLog,
    ChatMessage,
    Claim,
    ClaimLineItem,
    ClaimPage,
    FraudSignal,
    SoapSubmission,
    get_db,
    init_db,
    new_id,
    utcnow,
)
from app.queue_worker import get_job_queue
from app.schemas import (
    ChatRequest,
    ChatResponse,
    EvalClaimFields,
    EvalClaimRequest,
    EvalClaimResult,
    EvalClaimStatusResponse,
    EvalClaimSubmitResponse,
    OfficerDecisionRequest,
    ReAdjudicateRequest,
    SoapPushRequest,
)
from app.services.claim_chat import answer_claim_question
from app.services.clause_reasoner import load_policy_clauses
from app.services.pipeline import re_adjudicate_claim
from app.services.rules_engine import load_policy_rules
from app.services.soap_client import SoapFaultError, get_soap_client

settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    queue = get_job_queue()
    await queue.start()
    logger.info(
        "Starr Health Claims Copilot ready (region=%s, gemini=%s, eval_hook=%s)",
        settings.DATA_RESIDENCY_REGION,
        settings.gemini_enabled,
        settings.EVAL_HOOK_ENABLED,
    )
    try:
        yield
    finally:
        await queue.stop()


app = FastAPI(
    title="Starr Health Claims Copilot",
    version="1.0.0",
    description="AI-assisted health insurance claims ingestion, adjudication, fraud detection & SOAP core workbench.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _serialize_claim_summary(c: Claim) -> Dict[str, Any]:
    return {
        "id": c.id,
        "claim_id": c.claim_id,
        "policy_number": c.policy_number,
        "policy_plan": c.policy_plan,
        "claim_type": c.claim_type,
        "rules_version": c.rules_version,
        "network": c.network,
        "source": c.source,
        "status": c.status,
        "progress": c.progress,
        "current_step": c.current_step,
        "attempts": c.attempts,
        "patient_name": c.patient_name,
        "diagnosis": c.diagnosis,
        "admission_date": c.admission_date,
        "discharge_date": c.discharge_date,
        "total_billed": c.total_billed,
        "auto_decision": c.auto_decision,
        "auto_payable_amount": c.auto_payable_amount,
        "final_decision": c.final_decision,
        "final_payable_amount": c.final_payable_amount,
        "fraud_flags": c.fraud_flags or [],
        "soap_status": c.soap_status,
        "soap_reference_number": c.soap_reference_number,
        "cost_inr": c.cost_inr,
        "total_latency_ms": c.total_latency_ms,
        "language_detected": c.language_detected,
        "created_at": c.created_at.isoformat() if c.created_at else None,
        "completed_at": c.completed_at.isoformat() if c.completed_at else None,
        "reviewed_at": c.reviewed_at.isoformat() if c.reviewed_at else None,
        "reviewed_by": c.reviewed_by,
        "override_reason": c.override_reason,
    }


def _serialize_claim_detail(c: Claim) -> Dict[str, Any]:
    data = _serialize_claim_summary(c)
    data.update(
        {
            "error_message": c.error_message,
            "policy_member_name": c.policy_member_name,
            "policy_age": c.policy_age,
            "policy_gender": c.policy_gender,
            "policy_dob": c.policy_dob,
            "policy_sum_insured": c.policy_sum_insured,
            "policy_first_start_date": c.policy_first_start_date,
            "patient_age": c.patient_age,
            "patient_gender": c.patient_gender,
            "procedure": c.procedure,
            "hospital_name": c.hospital_name,
            "bill_number": c.bill_number,
            "room_type": c.room_type,
            "room_rate_per_day": c.room_rate_per_day,
            "stay_days": c.stay_days,
            "printed_total": c.printed_total,
            "computed_total": c.computed_total,
            "field_sources": c.field_sources or {},
            "auto_reason": c.auto_reason,
            "clause_reasoning": c.clause_reasoning,
            "cited_clauses": c.cited_clauses or [],
            "rule_breakdown": c.rule_breakdown or {},
            "soap_request_id": c.soap_request_id,
            "soap_last_synced_at": c.soap_last_synced_at.isoformat() if c.soap_last_synced_at else None,
            "ocr_provider_used": c.ocr_provider_used,
            "input_tokens": c.input_tokens,
            "output_tokens": c.output_tokens,
            "latency_ms": c.latency_ms or {},
            "pages": [
                {
                    "id": p.id,
                    "filename": p.filename,
                    "page_number": p.page_number,
                    "image_url": f"/api/pages/{p.id}/image",
                    "doc_type": p.doc_type,
                    "classification_confidence": p.classification_confidence,
                    "is_handwritten": p.is_handwritten,
                    "language": p.language,
                    "is_duplicate": p.is_duplicate,
                    "ocr_text": p.ocr_text,
                    "ocr_engine": p.ocr_engine,
                }
                for p in c.pages
            ],
            "line_items": [
                {
                    "id": li.id,
                    "page_id": li.page_id,
                    "line_index": li.line_index,
                    "description": li.description,
                    "category": li.category,
                    "billed_amount": li.billed_amount,
                    "deducted_amount": li.deducted_amount,
                    "payable_amount": li.payable_amount,
                    "deduction_type": li.deduction_type,
                    "reason": li.reason,
                    "clause": li.clause,
                    "bbox": li.bbox,
                }
                for li in sorted(c.line_items, key=lambda x: x.line_index)
            ],
            "fraud_signals": [
                {
                    "id": f.id,
                    "flag_type": f.flag_type,
                    "severity": f.severity,
                    "summary": f.summary,
                    "evidence": f.evidence,
                    "clause": f.clause,
                }
                for f in c.fraud_signals
            ],
            "audit_logs": [
                {
                    "id": a.id,
                    "actor": a.actor,
                    "action": a.action,
                    "details": a.details,
                    "created_at": a.created_at.isoformat() if a.created_at else None,
                }
                for a in sorted(c.audit_logs, key=lambda x: x.created_at, reverse=True)
            ],
            "chat_messages": [
                {
                    "id": m.id,
                    "role": m.role,
                    "content": m.content,
                    "citations": m.citations or [],
                    "created_at": m.created_at.isoformat() if m.created_at else None,
                }
                for m in sorted(c.chat_messages, key=lambda x: x.created_at)
            ],
            "soap_submissions": [
                {
                    "id": s.id,
                    "request_id": s.request_id,
                    "operation": s.operation,
                    "status": s.status,
                    "reference_number": s.reference_number,
                    "error_message": s.error_message,
                    "latency_ms": s.latency_ms,
                    "created_at": s.created_at.isoformat() if s.created_at else None,
                }
                for s in sorted(c.soap_submissions, key=lambda x: x.created_at, reverse=True)
            ],
        }
    )
    return data


def _resolve_claim(db: Session, identifier: str) -> Claim:
    c = db.query(Claim).filter((Claim.id == identifier) | (Claim.claim_id == identifier)).order_by(desc(Claim.created_at)).first()
    if not c:
        raise HTTPException(status_code=404, detail=f"Claim '{identifier}' not found")
    return c


# ==============================================================================
# UI & Health
# ==============================================================================

@app.get("/", response_class=HTMLResponse)
def index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>Starr Health Claims Copilot API</h1><p>UI loading...</p>")
    return FileResponse(str(index_path))


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "starr-health-claims-copilot",
        "region": settings.DATA_RESIDENCY_REGION,
        "gemini_enabled": settings.gemini_enabled,
        "ocr_provider": f"gemini:{settings.GEMINI_MODEL}" if settings.gemini_enabled else "local_rapidocr",
        "eval_hook_enabled": settings.EVAL_HOOK_ENABLED,
        "soap_enabled": settings.SOAP_ENABLED,
        "queue_pending": get_job_queue().pending_count,
    }


# ==============================================================================
# EXACT Automated Evaluation Hook (required by grading harness)
# ==============================================================================

@app.post("/api/eval/claims", response_model=EvalClaimSubmitResponse)
async def eval_submit_claim(payload: EvalClaimRequest, db: Session = Depends(get_db)):
    if not settings.EVAL_HOOK_ENABLED:
        raise HTTPException(status_code=403, detail="Eval hook disabled (set EVAL_HOOK_ENABLED=true)")
    if not payload.claim_id or not payload.claim_id.strip():
        raise HTTPException(status_code=400, detail="claim_id is required")

    claim_pk = new_id("clm_")
    claim = Claim(
        id=claim_pk,
        claim_id=payload.claim_id,
        policy_number=payload.policy_number,
        claim_type=payload.claim_type or "inpatient",
        network=payload.network,
        source="eval",
        status="queued",
        progress=0,
        current_step="queued",
    )
    db.add(claim)
    db.add(
        AuditLog(
            claim_pk=claim_pk,
            actor="eval_harness",
            action="claim_submitted",
            details={
                "claim_id": payload.claim_id,
                "policy_number": payload.policy_number,
                "files_count": len(payload.files),
                "network": payload.network,
            },
        )
    )
    db.commit()

    await get_job_queue().enqueue(claim_pk, file_urls=payload.files)
    return EvalClaimSubmitResponse(status_url=f"/api/eval/claims/{claim_pk}/status")


@app.get("/api/eval/claims/{claim_ref}/status", response_model=EvalClaimStatusResponse)
def eval_claim_status(claim_ref: str, db: Session = Depends(get_db)):
    if not settings.EVAL_HOOK_ENABLED:
        raise HTTPException(status_code=403, detail="Eval hook disabled (set EVAL_HOOK_ENABLED=true)")

    claim = _resolve_claim(db, claim_ref)
    if claim.status == "failed":
        return EvalClaimStatusResponse(status="failed", error=claim.error_message)
    if claim.status != "ready":
        return EvalClaimStatusResponse(status=claim.status)

    result = EvalClaimResult(
        decision=claim.final_decision or claim.auto_decision or "query",
        payable_amount=float(
            claim.final_payable_amount
            if claim.final_payable_amount is not None
            else (claim.auto_payable_amount or 0.0)
        ),
        claim_type="daycare" if (claim.claim_type or "").replace("_", "") == "daycare" else "inpatient",
        fields=EvalClaimFields(
            patient_name=claim.patient_name,
            admission_date=claim.admission_date,
            discharge_date=claim.discharge_date,
            diagnosis=claim.diagnosis,
            total_billed=float(claim.total_billed) if claim.total_billed is not None else None,
        ),
        fraud_flags=list(claim.fraud_flags or []),
    )
    return EvalClaimStatusResponse(status="ready", result=result)


# ==============================================================================
# Workbench Claims API (M2, M5)
# ==============================================================================

@app.get("/api/claims")
def list_claims(
    status: Optional[str] = Query(None),
    decision: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    limit: int = Query(200, ge=1, le=500),
    db: Session = Depends(get_db),
):
    q = db.query(Claim)
    if status:
        q = q.filter(Claim.status == status)
    if decision:
        q = q.filter((Claim.final_decision == decision) | ((Claim.final_decision.is_(None)) & (Claim.auto_decision == decision)))
    rows = q.order_by(desc(Claim.created_at)).limit(limit).all()
    if search:
        s = search.lower()
        rows = [
            c for c in rows
            if s in (c.claim_id or "").lower()
            or s in (c.patient_name or "").lower()
            or s in (c.policy_number or "").lower()
            or s in (c.diagnosis or "").lower()
        ]
    return {"claims": [_serialize_claim_summary(c) for c in rows], "total": len(rows)}


ALLOWED_UPLOAD_EXTS = {".pdf", ".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


@app.post("/api/claims/upload")
async def upload_claim(
    claim_id: str = Form(...),
    policy_number: Optional[str] = Form(None),
    claim_type: str = Form("inpatient"),
    network: str = Form("true"),
    files: List[UploadFile] = File(...),
    db: Session = Depends(get_db),
):
    if not claim_id or not claim_id.strip():
        raise HTTPException(status_code=400, detail="claim_id is required.")
    if not files:
        raise HTTPException(status_code=400, detail="At least one claim file is required.")

    ct_norm = (claim_type or "inpatient").strip().lower().replace("_", "").replace("-", "")
    if ct_norm not in {"inpatient", "daycare"}:
        raise HTTPException(status_code=400, detail="claim_type must be 'inpatient' or 'daycare'.")

    net_str = (network or "true").strip().lower()
    net_val: Optional[bool] = True if net_str == "true" else (False if net_str == "false" else None)

    claim_pk = new_id("clm_")
    uploads_dir = settings.storage_path / claim_pk / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    saved_paths: List[Path] = []
    try:
        for idx, uf in enumerate(files):
            raw_name = Path(uf.filename or f"upload_{idx}.pdf").name
            safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", raw_name)
            ext = Path(safe_name).suffix.lower()
            if ext not in ALLOWED_UPLOAD_EXTS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type '{ext}' for '{raw_name}'. Allowed: PDF, JPG, PNG, WEBP, TIFF.",
                )
            dest = uploads_dir / safe_name
            if dest.exists():
                dest = uploads_dir / f"{idx}_{safe_name}"
            written = 0
            with open(dest, "wb") as out:
                while True:
                    chunk = uf.file.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"File '{raw_name}' exceeds {settings.MAX_UPLOAD_MB} MB limit.",
                        )
                    out.write(chunk)
            if written == 0:
                raise HTTPException(status_code=400, detail=f"File '{raw_name}' is empty (0 bytes).")
            saved_paths.append(dest)
    except HTTPException:
        shutil.rmtree(settings.storage_path / claim_pk, ignore_errors=True)
        raise

    claim = Claim(
        id=claim_pk,
        claim_id=claim_id.strip(),
        policy_number=policy_number.strip() if policy_number else None,
        claim_type=ct_norm,
        network=net_val,
        source="workbench",
        status="queued",
        progress=0,
        current_step="queued",
    )
    db.add(claim)
    db.add(
        AuditLog(
            claim_pk=claim_pk,
            actor="officer:upload",
            action="claim_uploaded",
            details={"claim_id": claim_id, "files": [p.name for p in saved_paths]},
        )
    )
    db.commit()

    await get_job_queue().enqueue(claim_pk, local_files=saved_paths)
    return {"id": claim_pk, "claim_id": claim.claim_id, "status": "queued", "status_url": f"/api/claims/{claim_pk}"}


@app.post("/api/claims/load-sample/{sample_id}")
async def load_sample_claim(sample_id: str, db: Session = Depends(get_db)):
    """Load one of the 60 bundled dataset claims into the async queue for live demo."""
    if not re.fullmatch(r"CLM\d{3,4}", sample_id):
        raise HTTPException(status_code=400, detail="Invalid sample claim ID format.")
    dataset_root = Path("data/dataset/claims").resolve()
    dataset_dir = (dataset_root / sample_id).resolve()
    if dataset_root not in dataset_dir.parents or not dataset_dir.exists() or not dataset_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Sample claim '{sample_id}' not found in dataset")

    files = sorted(p for p in dataset_dir.iterdir() if p.is_file())
    if not files:
        raise HTTPException(status_code=400, detail=f"Sample claim '{sample_id}' has no files")

    claim_pk = new_id("clm_")
    uploads_dir = settings.storage_path / claim_pk / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    copied: List[Path] = []
    for f in files:
        dest = uploads_dir / f.name
        shutil.copy2(f, dest)
        copied.append(dest)

    claim = Claim(
        id=claim_pk,
        claim_id=sample_id,
        claim_type="inpatient",
        network=True,
        source="dataset",
        status="queued",
        progress=0,
        current_step="queued",
    )
    db.add(claim)
    db.add(
        AuditLog(
            claim_pk=claim_pk,
            actor="workbench",
            action="sample_loaded",
            details={"claim_id": sample_id, "files": [f.name for f in copied]},
        )
    )
    db.commit()

    await get_job_queue().enqueue(claim_pk, local_files=copied)
    return {"id": claim_pk, "claim_id": sample_id, "status": "queued"}


@app.get("/api/dataset/samples")
def list_dataset_samples():
    root = Path("data/dataset/claims")
    if not root.exists():
        return {"samples": []}
    samples = sorted(p.name for p in root.iterdir() if p.is_dir())
    return {"samples": samples}


@app.get("/api/claims/{claim_ref}")
def get_claim_detail(claim_ref: str, db: Session = Depends(get_db)):
    claim = _resolve_claim(db, claim_ref)
    return _serialize_claim_detail(claim)


@app.delete("/api/claims/{claim_ref}")
def delete_claim(claim_ref: str, db: Session = Depends(get_db)):
    claim = _resolve_claim(db, claim_ref)
    storage_dir = settings.storage_path / claim.id
    if storage_dir.exists():
        shutil.rmtree(storage_dir, ignore_errors=True)
    db.delete(claim)
    db.commit()
    return {"deleted": True, "claim_id": claim.claim_id}


@app.get("/api/pages/{page_id}/image")
def get_page_image(page_id: str, db: Session = Depends(get_db)):
    page = db.query(ClaimPage).filter(ClaimPage.id == page_id).first()
    if not page or not Path(page.image_path).exists():
        raise HTTPException(status_code=404, detail="Page image not found")
    return FileResponse(page.image_path, media_type="image/png")


# ==============================================================================
# Officer Approve / Override Decision (M5, G2)
# ==============================================================================

@app.post("/api/claims/{claim_ref}/re-adjudicate")
def readjudicate_claim_endpoint(
    claim_ref: str,
    payload: ReAdjudicateRequest,
    db: Session = Depends(get_db),
):
    """M7: Officer sets network/non-network or claim_type and immediately recalculates rules."""
    claim = _resolve_claim(db, claim_ref)
    if claim.status != "ready":
        raise HTTPException(status_code=400, detail="Claim must finish processing before re-adjudicating.")
    updated = re_adjudicate_claim(
        db=db,
        claim=claim,
        network=payload.network,
        claim_type=payload.claim_type,
        actor=payload.officer_name,
        reason=payload.reason,
        settings=settings,
    )
    return {"claim": _serialize_claim_detail(updated)}


@app.post("/api/claims/{claim_ref}/decision")
def submit_officer_decision(
    claim_ref: str,
    payload: OfficerDecisionRequest,
    db: Session = Depends(get_db),
):
    claim = _resolve_claim(db, claim_ref)
    dec = payload.decision.strip().lower()
    if dec not in {"approve", "partial", "reject", "query"}:
        raise HTTPException(status_code=400, detail="decision must be approve|partial|reject|query")

    is_override = (
        dec != (claim.auto_decision or "")
        or abs(float(payload.payable_amount) - float(claim.auto_payable_amount or 0)) > 1.0
    )
    if is_override and not (payload.reason and payload.reason.strip()):
        raise HTTPException(
            status_code=400,
            detail="A reason is mandatory when overriding the automated decision or payable amount.",
        )

    claim.final_decision = dec
    claim.final_payable_amount = round(float(payload.payable_amount), 2)
    claim.reviewed_by = payload.officer_name.strip() or "Claims Officer"
    claim.override_reason = payload.reason.strip() if payload.reason else None
    claim.reviewed_at = utcnow()

    db.add(
        AuditLog(
            claim_pk=claim.id,
            actor=f"officer:{claim.reviewed_by}",
            action="decision_overridden" if is_override else "decision_approved",
            details={
                "auto_decision": claim.auto_decision,
                "auto_payable_amount": claim.auto_payable_amount,
                "final_decision": claim.final_decision,
                "final_payable_amount": claim.final_payable_amount,
                "reason": claim.override_reason,
                "is_override": is_override,
            },
        )
    )
    db.commit()

    soap_result = None
    if payload.push_to_soap:
        soap_result = _push_claim_to_soap(
            db, claim, officer_name=claim.reviewed_by, remarks=claim.override_reason or claim.auto_reason
        )

    db.refresh(claim)
    return {"claim": _serialize_claim_detail(claim), "is_override": is_override, "soap": soap_result}


# ==============================================================================
# Legacy SOAP Core Push & Reconcile (M6)
# ==============================================================================

def _push_claim_to_soap(
    db: Session,
    claim: Claim,
    officer_name: Optional[str] = None,
    remarks: Optional[str] = None,
    explicit_request_id: Optional[str] = None,
) -> Dict[str, Any]:
    if not settings.SOAP_ENABLED:
        return {"status": "disabled", "message": "SOAP integration disabled"}

    decision = claim.final_decision or claim.auto_decision or "query"
    payable = float(
        claim.final_payable_amount
        if claim.final_payable_amount is not None
        else (claim.auto_payable_amount or 0.0)
    )
    # Deterministic idempotency key per (claim_pk, decision, payable) unless explicitly overridden
    req_id = explicit_request_id or claim.soap_request_id or f"req_{claim.id}_{decision}_{int(round(payable))}"
    claim.soap_request_id = req_id

    soap = get_soap_client()
    try:
        res, ms = soap.submit_claim_decision(
            claim_id=claim.claim_id,
            decision=decision,
            payable_amount=payable,
            remarks=remarks or claim.override_reason or claim.auto_reason or "Adjudicated by Starr Copilot",
            request_id=req_id,
        )
        claim.soap_status = "submitted"
        claim.soap_reference_number = res.get("reference_number")
        claim.soap_last_synced_at = utcnow()
        db.add(
            SoapSubmission(
                claim_pk=claim.id,
                request_id=req_id,
                operation="SubmitClaimDecision",
                status="success",
                reference_number=res.get("reference_number"),
                request_payload={
                    "ClaimId": claim.claim_id,
                    "Decision": decision.upper(),
                    "PayableAmount": payable,
                    "RequestId": req_id,
                },
                response_payload=res.get("raw") or {},
                latency_ms=ms,
            )
        )
        db.add(
            AuditLog(
                claim_pk=claim.id,
                actor=f"soap_core:{officer_name or 'system'}",
                action="soap_decision_pushed",
                details={
                    "reference_number": claim.soap_reference_number,
                    "request_id": req_id,
                    "latency_ms": ms,
                },
            )
        )
        db.commit()
        return {"status": "submitted", "reference_number": claim.soap_reference_number, "request_id": req_id, "latency_ms": ms}
    except SoapFaultError as exc:
        claim.soap_status = "failed"
        db.add(
            SoapSubmission(
                claim_pk=claim.id,
                request_id=f"{req_id}_{int(time.time())}",
                operation="SubmitClaimDecision",
                status="failed",
                error_message=str(exc),
                request_payload={"ClaimId": claim.claim_id, "Decision": decision.upper(), "PayableAmount": payable},
            )
        )
        db.commit()
        raise HTTPException(status_code=502, detail=f"SOAP error: {exc}")


@app.post("/api/claims/{claim_ref}/soap/push")
def push_claim_soap(claim_ref: str, payload: SoapPushRequest, db: Session = Depends(get_db)):
    claim = _resolve_claim(db, claim_ref)
    result = _push_claim_to_soap(
        db,
        claim,
        officer_name=payload.officer_name,
        remarks=payload.remarks,
        explicit_request_id=payload.request_id,
    )
    return result


@app.post("/api/claims/{claim_ref}/soap/reconcile")
def reconcile_claim_soap(claim_ref: str, db: Session = Depends(get_db)):
    claim = _resolve_claim(db, claim_ref)
    if not settings.SOAP_ENABLED:
        return {"status": "disabled"}

    soap = get_soap_client()
    try:
        res, ms = soap.get_claim_status(claim.claim_id)
        claim.soap_status = "reconciled"
        if res.get("reference_number"):
            claim.soap_reference_number = res["reference_number"]
        claim.soap_last_synced_at = utcnow()
        db.add(
            SoapSubmission(
                claim_pk=claim.id,
                request_id=new_id("rec_"),
                operation="GetClaimStatus",
                status="success",
                reference_number=res.get("reference_number"),
                request_payload={"ClaimId": claim.claim_id},
                response_payload=res.get("raw") or {},
                latency_ms=ms,
            )
        )
        db.add(
            AuditLog(
                claim_pk=claim.id,
                actor="soap_core",
                action="soap_reconciled",
                details={**res, "latency_ms": ms},
            )
        )
        db.commit()
        return {"status": "reconciled", "core_state": res, "latency_ms": ms}
    except SoapFaultError as exc:
        raise HTTPException(status_code=502, detail=f"SOAP reconcile error: {exc}")


# ==============================================================================
# Bonus: Grounded Single-Claim Officer Chat
# ==============================================================================

@app.post("/api/claims/{claim_ref}/chat", response_model=ChatResponse)
def claim_chat(claim_ref: str, payload: ChatRequest, db: Session = Depends(get_db)):
    claim = _resolve_claim(db, claim_ref)
    q = payload.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    db.add(ChatMessage(claim_pk=claim.id, role="user", content=q))
    db.commit()

    reply = answer_claim_question(db, claim, q, settings=settings)
    db.add(
        ChatMessage(
            claim_pk=claim.id,
            role="assistant",
            content=reply["answer"],
            citations=reply["citations"],
        )
    )
    db.commit()
    return ChatResponse(answer=reply["answer"], citations=reply["citations"])


# ==============================================================================
# Metrics, Turnaround, Policy Config & Audit Log (M5, G1, G2)
# ==============================================================================

@app.get("/api/metrics")
def get_metrics(db: Session = Depends(get_db)):
    claims = db.query(Claim).all()
    ready = [c for c in claims if c.status == "ready"]
    reviewed = [c for c in ready if c.reviewed_at is not None]
    overrides = [
        c for c in reviewed
        if c.final_decision != c.auto_decision
        or abs((c.final_payable_amount or 0) - (c.auto_payable_amount or 0)) > 1.0
    ]

    decision_counts = {"approve": 0, "partial": 0, "reject": 0, "query": 0}
    fraud_counts: Dict[str, int] = {}
    for c in ready:
        d = c.final_decision or c.auto_decision
        if d in decision_counts:
            decision_counts[d] += 1
        for f in c.fraud_flags or []:
            fraud_counts[f] = fraud_counts.get(f, 0) + 1

    avg_latency_s = (
        round(sum(c.total_latency_ms for c in ready) / len(ready) / 1000.0, 2) if ready else 0.0
    )
    avg_cost_inr = (
        round(sum(c.cost_inr for c in ready) / len(ready), 4) if ready else 0.0
    )
    total_billed = sum(c.total_billed or 0 for c in ready)
    total_payable = sum(
        c.final_payable_amount if c.final_payable_amount is not None else (c.auto_payable_amount or 0)
        for c in ready
    )

    step_avgs: Dict[str, float] = {}
    if ready:
        all_keys = {k for c in ready for k in (c.latency_ms or {}).keys()}
        for k in sorted(all_keys):
            vals = [(c.latency_ms or {}).get(k, 0.0) for c in ready if k in (c.latency_ms or {})]
            if vals:
                step_avgs[k] = round(sum(vals) / len(vals), 1)

    return {
        "total_claims": len(claims),
        "ready_claims": len(ready),
        "queued_or_processing": sum(1 for c in claims if c.status in ("queued", "processing")),
        "failed_claims": sum(1 for c in claims if c.status == "failed"),
        "reviewed_claims": len(reviewed),
        "override_count": len(overrides),
        "override_rate_pct": round((len(overrides) / len(reviewed)) * 100, 1) if reviewed else 0.0,
        "decision_counts": decision_counts,
        "fraud_counts": fraud_counts,
        "avg_turnaround_seconds": avg_latency_s,
        "baseline_turnaround_days": 4.0,
        "avg_cost_inr_per_claim": avg_cost_inr,
        "total_billed_inr": round(total_billed, 2),
        "total_payable_inr": round(total_payable, 2),
        "savings_inr": round(total_billed - total_payable, 2),
        "step_latency_avg_ms": step_avgs,
        "ocr_engine": f"gemini:{settings.GEMINI_MODEL}" if settings.gemini_enabled else "local_rapidocr",
    }


@app.get("/api/audit")
def list_audit_logs(limit: int = Query(100, ge=1, le=500), db: Session = Depends(get_db)):
    rows = db.query(AuditLog, Claim.claim_id).join(Claim, AuditLog.claim_pk == Claim.id).order_by(desc(AuditLog.created_at)).limit(limit).all()
    return {
        "logs": [
            {
                "id": a.id,
                "claim_id": cid,
                "actor": a.actor,
                "action": a.action,
                "details": a.details,
                "created_at": a.created_at.isoformat() if a.created_at else None,
            }
            for a, cid in rows
        ]
    }


@app.get("/api/policies")
def get_policies_config():
    return {"rules": load_policy_rules(), "clauses": load_policy_clauses()}
