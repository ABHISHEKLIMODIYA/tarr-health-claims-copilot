from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base, Claim, ClaimPage
from app.services.fraud_detector import detect_fraud_signals


def _make_db():
    eng = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=eng)
    return sessionmaker(bind=eng)()


def test_detects_total_mismatch():
    db = _make_db()
    sigs = detect_fraud_signals(
        db=db,
        claim_pk="c1",
        claim_id="CLM008",
        summary_fields={"patient_name": "Arvind Rao", "admission_date": "2026-11-17", "discharge_date": "2026-11-22"},
        doc_observations=[],
        pages_meta=[],
        printed_total=97250.0,
        computed_total=57250.0,
    )
    assert any(s["flag_type"] == "total_mismatch" for s in sigs)


def test_detects_impossible_dates():
    db = _make_db()
    sigs = detect_fraud_signals(
        db=db,
        claim_pk="c2",
        claim_id="CLM016",
        summary_fields={"patient_name": "Anita Bhatt", "admission_date": "2026-10-16", "discharge_date": "2026-10-14"},
        doc_observations=[
            {"doc_type": "bill", "filename": "scan_02.pdf", "admission_date": "2026-10-16", "discharge_date": "2026-10-14"}
        ],
        pages_meta=[],
        printed_total=139250.0,
        computed_total=139250.0,
    )
    assert any(s["flag_type"] == "impossible_dates" for s in sigs)


def test_detects_name_age_mismatch():
    db = _make_db()
    sigs = detect_fraud_signals(
        db=db,
        claim_pk="c3",
        claim_id="CLM099",
        summary_fields={"patient_name": "Rahul Verma", "patient_age": 42},
        doc_observations=[
            {"doc_type": "bill", "filename": "bill.pdf", "patient_name": "Rahul Verma", "patient_age": 42},
            {"doc_type": "id", "filename": "id.jpg", "patient_name": "Suresh Nair", "patient_age": 60},
        ],
        pages_meta=[],
        printed_total=10000.0,
        computed_total=10000.0,
    )
    assert any(s["flag_type"] == "name_age_mismatch" for s in sigs)


def test_detects_cross_claim_duplicate_bill():
    db = _make_db()
    db.add(
        Claim(
            id="prev_pk",
            claim_id="CLM001",
            bill_number="APO/2026/17113",
            patient_name="Geeta Menon",
            admission_date="2026-11-21",
            computed_total=51950.0,
        )
    )
    db.add(
        ClaimPage(
            id="prev_pg",
            claim_pk="prev_pk",
            filename="scan_01.pdf",
            file_path="x",
            image_path="x",
            doc_type="bill",
            dhash="0123456789abcdef",
        )
    )
    db.commit()

    sigs = detect_fraud_signals(
        db=db,
        claim_pk="new_pk",
        claim_id="CLM055",
        summary_fields={"bill_number": "APO/2026/17113", "patient_name": "Geeta Menon", "admission_date": "2026-11-21"},
        doc_observations=[],
        pages_meta=[{"doc_type": "bill", "filename": "dup.pdf", "dhash": "0123456789abcdef"}],
        printed_total=51950.0,
        computed_total=51950.0,
    )
    assert any(s["flag_type"] == "duplicate_bill" for s in sigs)
