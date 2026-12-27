from __future__ import annotations

import datetime as dt
import uuid
from pathlib import Path
from typing import Generator

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    create_engine,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

from app.config import get_settings


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def new_id(prefix: str = "") -> str:
    uid = uuid.uuid4().hex[:12]
    return f"{prefix}{uid}" if prefix else uid


class Base(DeclarativeBase):
    pass


class Claim(Base):
    __tablename__ = "claims"

    id = Column(String(64), primary_key=True, index=True)
    claim_id = Column(String(64), index=True, nullable=False)
    policy_number = Column(String(64), index=True, nullable=True)
    claim_type = Column(String(32), default="inpatient", nullable=False)
    rules_version = Column(String(16), default="1.0.0", nullable=False)
    network = Column(Boolean, default=True, nullable=True)  # True=network, False=non-network, None=unknown
    source = Column(String(32), default="workbench", nullable=False)  # workbench | eval | api

    # Processing lifecycle
    status = Column(String(24), default="queued", index=True, nullable=False)
    # queued | processing | ready | failed
    progress = Column(Integer, default=0, nullable=False)
    current_step = Column(String(64), default="queued", nullable=False)
    attempts = Column(Integer, default=0, nullable=False)
    error_message = Column(Text, nullable=True)

    # Core policy snapshot (from SOAP GetPolicy)
    policy_plan = Column(String(128), nullable=True)
    policy_member_name = Column(String(128), nullable=True)
    policy_age = Column(Integer, nullable=True)
    policy_gender = Column(String(16), nullable=True)
    policy_dob = Column(String(32), nullable=True)
    policy_sum_insured = Column(Float, nullable=True)
    policy_first_start_date = Column(String(32), nullable=True)

    # Extracted summary fields
    patient_name = Column(String(128), nullable=True)
    patient_age = Column(Integer, nullable=True)
    patient_gender = Column(String(16), nullable=True)
    admission_date = Column(String(32), nullable=True)
    discharge_date = Column(String(32), nullable=True)
    diagnosis = Column(String(256), nullable=True)
    procedure = Column(String(256), nullable=True)
    hospital_name = Column(String(256), nullable=True)
    bill_number = Column(String(128), index=True, nullable=True)
    room_type = Column(String(64), nullable=True)
    room_rate_per_day = Column(Float, nullable=True)
    stay_days = Column(Integer, nullable=True)
    printed_total = Column(Float, nullable=True)
    computed_total = Column(Float, nullable=True)
    total_billed = Column(Float, nullable=True)
    field_sources = Column(JSON, default=dict)  # field_name -> {page_id, filename, page_number, bbox, snippet, confidence}

    # Adjudication result (automated)
    auto_decision = Column(String(24), nullable=True)  # approve | partial | reject | query
    auto_payable_amount = Column(Float, nullable=True)
    auto_reason = Column(Text, nullable=True)
    clause_reasoning = Column(Text, nullable=True)
    cited_clauses = Column(JSON, default=list)
    rule_breakdown = Column(JSON, default=dict)
    fraud_flags = Column(JSON, default=list)

    # Final decision (officer-approved or overridden)
    final_decision = Column(String(24), nullable=True)
    final_payable_amount = Column(Float, nullable=True)
    reviewed_by = Column(String(128), nullable=True)
    override_reason = Column(Text, nullable=True)
    reviewed_at = Column(DateTime, nullable=True)

    # SOAP Core sync status
    soap_status = Column(String(32), default="pending", nullable=False)  # pending | submitted | failed | reconciled
    soap_reference_number = Column(String(128), nullable=True)
    soap_request_id = Column(String(128), nullable=True)
    soap_last_synced_at = Column(DateTime, nullable=True)

    # Telemetry & Cost (G1)
    ocr_provider_used = Column(String(32), nullable=True)
    input_tokens = Column(Integer, default=0, nullable=False)
    output_tokens = Column(Integer, default=0, nullable=False)
    cost_inr = Column(Float, default=0.0, nullable=False)
    latency_ms = Column(JSON, default=dict)  # step -> ms
    total_latency_ms = Column(Float, default=0.0, nullable=False)
    language_detected = Column(String(32), default="en", nullable=False)

    created_at = Column(DateTime, default=utcnow, nullable=False)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow, nullable=False)
    completed_at = Column(DateTime, nullable=True)

    pages = relationship("ClaimPage", back_populates="claim", cascade="all, delete-orphan")
    line_items = relationship("ClaimLineItem", back_populates="claim", cascade="all, delete-orphan")
    fraud_signals = relationship("FraudSignal", back_populates="claim", cascade="all, delete-orphan")
    audit_logs = relationship("AuditLog", back_populates="claim", cascade="all, delete-orphan")
    chat_messages = relationship("ChatMessage", back_populates="claim", cascade="all, delete-orphan")
    soap_submissions = relationship("SoapSubmission", back_populates="claim", cascade="all, delete-orphan")


class ClaimPage(Base):
    __tablename__ = "claim_pages"

    id = Column(String(64), primary_key=True, default=lambda: new_id("pg_"))
    claim_pk = Column(String(64), ForeignKey("claims.id", ondelete="CASCADE"), index=True, nullable=False)
    filename = Column(String(256), nullable=False)
    page_number = Column(Integer, default=1, nullable=False)
    file_path = Column(String(512), nullable=False)
    image_path = Column(String(512), nullable=False)
    sha256 = Column(String(64), index=True, nullable=True)
    dhash = Column(String(32), index=True, nullable=True)
    is_duplicate = Column(Boolean, default=False, nullable=False)
    duplicate_of_page_id = Column(String(64), nullable=True)

    doc_type = Column(String(32), default="other", nullable=False)  # bill | discharge | prescription | id | lab | other
    classification_confidence = Column(Float, default=0.0, nullable=False)
    is_handwritten = Column(Boolean, default=False, nullable=False)
    language = Column(String(16), default="en", nullable=False)
    ocr_text = Column(Text, default="", nullable=False)
    ocr_blocks = Column(JSON, default=list)  # [{text, conf, bbox: [x1,y1,x2,y2]}]
    extracted_json = Column(JSON, default=dict)
    ocr_engine = Column(String(32), nullable=True)
    created_at = Column(DateTime, default=utcnow, nullable=False)

    claim = relationship("Claim", back_populates="pages")


class ClaimLineItem(Base):
    __tablename__ = "claim_line_items"

    id = Column(String(64), primary_key=True, default=lambda: new_id("li_"))
    claim_pk = Column(String(64), ForeignKey("claims.id", ondelete="CASCADE"), index=True, nullable=False)
    page_id = Column(String(64), nullable=True)
    line_index = Column(Integer, default=0, nullable=False)
    description = Column(String(256), nullable=False)
    category = Column(String(64), default="other", nullable=False)
    billed_amount = Column(Float, default=0.0, nullable=False)
    deducted_amount = Column(Float, default=0.0, nullable=False)
    payable_amount = Column(Float, default=0.0, nullable=False)
    deduction_type = Column(String(64), nullable=True)  # non_payable | room_rent_cap | proportionate | sub_limit | copay | waiting_period | none
    reason = Column(Text, nullable=True)
    clause = Column(String(32), nullable=True)
    bbox = Column(JSON, nullable=True)

    claim = relationship("Claim", back_populates="line_items")


class FraudSignal(Base):
    __tablename__ = "fraud_signals"

    id = Column(String(64), primary_key=True, default=lambda: new_id("fr_"))
    claim_pk = Column(String(64), ForeignKey("claims.id", ondelete="CASCADE"), index=True, nullable=False)
    flag_type = Column(String(64), index=True, nullable=False)
    # duplicate_bill | impossible_dates | total_mismatch | name_age_mismatch
    severity = Column(String(16), default="high", nullable=False)  # high | medium | low
    summary = Column(Text, nullable=False)
    evidence = Column(JSON, default=dict)
    clause = Column(String(32), default="7.4", nullable=False)
    created_at = Column(DateTime, default=utcnow, nullable=False)

    claim = relationship("Claim", back_populates="fraud_signals")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(String(64), primary_key=True, default=lambda: new_id("au_"))
    claim_pk = Column(String(64), ForeignKey("claims.id", ondelete="CASCADE"), index=True, nullable=False)
    actor = Column(String(128), nullable=False)  # system | copilot | officer:<name> | soap_core
    action = Column(String(64), nullable=False)
    details = Column(JSON, default=dict)
    created_at = Column(DateTime, default=utcnow, nullable=False)

    claim = relationship("Claim", back_populates="audit_logs")


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(String(64), primary_key=True, default=lambda: new_id("ch_"))
    claim_pk = Column(String(64), ForeignKey("claims.id", ondelete="CASCADE"), index=True, nullable=False)
    role = Column(String(16), nullable=False)  # user | assistant
    content = Column(Text, nullable=False)
    citations = Column(JSON, default=list)
    created_at = Column(DateTime, default=utcnow, nullable=False)

    claim = relationship("Claim", back_populates="chat_messages")


class SoapSubmission(Base):
    __tablename__ = "soap_submissions"

    id = Column(String(64), primary_key=True, default=lambda: new_id("sp_"))
    claim_pk = Column(String(64), ForeignKey("claims.id", ondelete="CASCADE"), index=True, nullable=False)
    request_id = Column(String(128), unique=True, index=True, nullable=False)
    operation = Column(String(64), nullable=False)  # GetPolicy | SubmitClaimDecision | GetClaimStatus
    status = Column(String(32), nullable=False)     # success | failed | retrying
    reference_number = Column(String(128), nullable=True)
    request_payload = Column(JSON, default=dict)
    response_payload = Column(JSON, default=dict)
    error_message = Column(Text, nullable=True)
    latency_ms = Column(Float, default=0.0, nullable=False)
    created_at = Column(DateTime, default=utcnow, nullable=False)

    claim = relationship("Claim", back_populates="soap_submissions")


class PolicyCache(Base):
    __tablename__ = "policies_cache"

    policy_number = Column(String(64), primary_key=True)
    plan = Column(String(128), nullable=True)
    member_name = Column(String(128), nullable=True)
    age = Column(Integer, nullable=True)
    gender = Column(String(16), nullable=True)
    dob = Column(String(32), nullable=True)
    sum_insured = Column(Float, nullable=True)
    first_policy_start_date = Column(String(32), nullable=True)
    raw_response = Column(JSON, default=dict)
    fetched_at = Column(DateTime, default=utcnow, nullable=False)


settings = get_settings()
db_url = settings.DATABASE_URL
if db_url.startswith("postgres://"):
    db_url = db_url.replace("postgres://", "postgresql+psycopg2://", 1)
connect_args = {}
if db_url.startswith("sqlite"):
    sqlite_path = db_url.replace("sqlite:///", "", 1)
    if sqlite_path and sqlite_path != ":memory:":
        Path(sqlite_path).parent.mkdir(parents=True, exist_ok=True)
    connect_args = {"check_same_thread": False, "timeout": 30}

engine = create_engine(db_url, connect_args=connect_args, pool_pre_ping=True)

if db_url.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_conn, _conn_record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.execute("PRAGMA synchronous=NORMAL;")
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.close()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    # Safe additive migrations for pre-existing databases (zero downtime for queued claims)
    with engine.begin() as conn:
        if db_url.startswith("sqlite"):
            cols = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(claims)").fetchall()}
            if "rules_version" not in cols:
                conn.exec_driver_sql(
                    "ALTER TABLE claims ADD COLUMN rules_version VARCHAR(16) NOT NULL DEFAULT '1.0.0'"
                )
        else:
            conn.exec_driver_sql(
                "ALTER TABLE claims ADD COLUMN IF NOT EXISTS rules_version VARCHAR(16) NOT NULL DEFAULT '1.0.0'"
            )
            conn.exec_driver_sql(
                "ALTER TABLE claims ALTER COLUMN network DROP NOT NULL"
            )


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
