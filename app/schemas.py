from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# --- Exact Automated Eval Hook Contract ---

class EvalClaimRequest(BaseModel):
    claim_id: str
    policy_number: Optional[str] = None
    files: List[str] = Field(default_factory=list)
    network: bool = True
    claim_type: str = "inpatient"


class EvalClaimSubmitResponse(BaseModel):
    status_url: str


class EvalClaimFields(BaseModel):
    patient_name: Optional[str] = None
    admission_date: Optional[str] = None
    discharge_date: Optional[str] = None
    diagnosis: Optional[str] = None
    total_billed: Optional[float] = None


class EvalClaimResult(BaseModel):
    decision: str
    payable_amount: float
    claim_type: str = "inpatient"  # "inpatient" | "daycare" (M7)
    fields: EvalClaimFields
    fraud_flags: List[str] = Field(default_factory=list)


class EvalClaimStatusResponse(BaseModel):
    status: str  # queued | processing | ready | failed
    result: Optional[EvalClaimResult] = None
    error: Optional[str] = None


# --- Officer Workbench & API Schemas ---

class OfficerDecisionRequest(BaseModel):
    decision: str  # approve | partial | reject | query
    payable_amount: float
    officer_name: str = "Senior Claims Officer"
    reason: Optional[str] = None
    push_to_soap: bool = False


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str
    citations: List[Dict[str, Any]] = Field(default_factory=list)


class SoapPushRequest(BaseModel):
    officer_name: Optional[str] = None
    remarks: Optional[str] = None
    request_id: Optional[str] = None


class ReAdjudicateRequest(BaseModel):
    network: Optional[bool] = None
    claim_type: Optional[str] = None  # "inpatient" | "daycare"
    officer_name: str = "Claims Officer"
    reason: Optional[str] = None
