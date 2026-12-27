import io
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.services.rules_engine import adjudicate_claim


def test_rules_engine_handles_empty_items_missing_policy_and_bad_dates():
    res = adjudicate_claim(
        line_items=[],
        summary_fields={"admission_date": "2027-99-99", "discharge_date": "not-a-date"},
        policy=None,
        fraud_signals=[],
        network=None,
    )
    assert res["decision"] == "reject"
    assert res["payable_amount"] == 0.0
    assert res["claim_type"] == "inpatient"


def test_rules_engine_general_exclusion_rejects_with_clause_5_2():
    res = adjudicate_claim(
        line_items=[{"description": "Procedure", "billed_amount": 50000}],
        summary_fields={"diagnosis": "Cosmetic treatment rhinoplasty", "admission_date": "2027-02-01"},
        policy={"plan": "Starr Smart Health", "sum_insured": 500000, "first_policy_start_date": "2020-01-01"},
        fraud_signals=[],
        network=True,
    )
    assert res["decision"] == "reject"
    assert res["payable_amount"] == 0.0
    assert "5.2" in res["cited_clauses"]


def test_rules_engine_unknown_network_defaults_to_no_penalty():
    res = adjudicate_claim(
        line_items=[{"description": "Pharmacy", "billed_amount": 20000}],
        summary_fields={"diagnosis": "Typhoid fever", "admission_date": "2027-02-01", "discharge_date": "2027-02-03"},
        policy={"plan": "Starr Family Floater", "sum_insured": 500000, "age": 35, "first_policy_start_date": "2020-01-01"},
        fraud_signals=[],
        network=None,
    )
    assert res["rule_breakdown"]["non_network_copay_rate"] == 0.0
    assert res["payable_amount"] == 20000.0
    assert res["decision"] == "approve"


def test_api_upload_rejects_bad_ext_empty_file_and_bad_claim_type():
    with TestClient(app) as client:
        # Unsupported extension
        r1 = client.post(
            "/api/claims/upload",
            data={"claim_id": "BAD-EXT", "claim_type": "inpatient", "network": "true"},
            files=[("files", ("malware.exe", b"MZ1234", "application/octet-stream"))],
        )
        assert r1.status_code == 400

        # Empty 0-byte PDF
        r2 = client.post(
            "/api/claims/upload",
            data={"claim_id": "BAD-EMPTY", "claim_type": "inpatient", "network": "true"},
            files=[("files", ("empty.pdf", b"", "application/pdf"))],
        )
        assert r2.status_code == 400

        # Invalid claim type
        r3 = client.post(
            "/api/claims/upload",
            data={"claim_id": "BAD-TYPE", "claim_type": "alien_care", "network": "true"},
            files=[("files", ("ok.pdf", b"%PDF-1.4", "application/pdf"))],
        )
        assert r3.status_code == 400


def test_api_sample_path_traversal_blocked():
    with TestClient(app) as client:
        r = client.post("/api/claims/load-sample/..%2F..%2Fetc")
        assert r.status_code in (400, 404)
        r2 = client.post("/api/claims/load-sample/NOTVALID")
        assert r2.status_code == 400


def test_api_404_and_decision_validation_and_empty_chat():
    with TestClient(app) as client:
        assert client.get("/api/claims/DOES-NOT-EXIST").status_code == 404
        assert client.delete("/api/claims/DOES-NOT-EXIST").status_code == 404

        # Create a claim to test validation rules
        sub = client.post(
            "/api/eval/claims",
            json={"claim_id": "CLM-VAL-TEST", "policy_number": "STH2400074", "files": [], "network": True},
        )
        assert sub.status_code == 200
        claim_pk = sub.json()["status_url"].split("/")[-2]

        # Invalid decision
        r_bad = client.post(
            f"/api/claims/{claim_pk}/decision",
            json={"decision": "maybe", "payable_amount": 100, "officer_name": "Tester"},
        )
        assert r_bad.status_code == 400

        # Override without mandatory reason
        r_no_reason = client.post(
            f"/api/claims/{claim_pk}/decision",
            json={"decision": "reject", "payable_amount": 0, "officer_name": "Tester", "reason": ""},
        )
        assert r_no_reason.status_code == 400

        # Empty chat question
        r_empty_chat = client.post(f"/api/claims/{claim_pk}/chat", json={"question": "   "})
        assert r_empty_chat.status_code == 400

        # Clean up test claim
        client.delete(f"/api/claims/{claim_pk}")


def test_eval_hook_disabled_returns_403():
    with TestClient(app) as client:
        with patch("app.main.settings.EVAL_HOOK_ENABLED", False):
            r = client.post(
                "/api/eval/claims",
                json={"claim_id": "DISABLED-1", "files": [], "network": True},
            )
            assert r.status_code == 403
            r2 = client.get("/api/eval/claims/DISABLED-1/status")
            assert r2.status_code == 403


def test_corrupt_file_in_pipeline_raises_clean_error(tmp_path: Path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.database import Base, Claim
    from app.services.pipeline import run_claim_pipeline
    import pytest

    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"THIS IS NOT A VALID PDF AT ALL")

    eng = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=eng)
    db = sessionmaker(bind=eng)()
    db.add(Claim(id="c_bad", claim_id="CLM-BAD", status="queued"))
    db.commit()

    with pytest.raises(ValueError, match="No readable PDF/image pages"):
        run_claim_pipeline(db, "c_bad", local_files=[corrupt])
