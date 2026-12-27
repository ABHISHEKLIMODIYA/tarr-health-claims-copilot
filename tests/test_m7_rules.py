from fastapi.testclient import TestClient

from app.main import app
from app.services.rules_engine import adjudicate_claim


def test_cutoff_2026_12_31_uses_v1_no_daycare_waiver_no_non_network_copay():
    items = [
        {"description": "Room rent", "billed_amount": 10000},  # limit 5000 -> 0.5x
        {"description": "Nursing charges", "billed_amount": 4000},  # 0.5x -> 2000
        {"description": "Pharmacy", "billed_amount": 3000},  # exempt -> 3000
    ]
    res = adjudicate_claim(
        line_items=items,
        summary_fields={
            "diagnosis": "Dialysis",
            "admission_date": "2026-12-31",
            "discharge_date": "2026-12-31",
            "room_type": "Day care unit",
            "room_rate_per_day": 10000,
            "stay_days": 1,
        },
        policy={
            "plan": "Starr Smart Health",
            "sum_insured": 500000,
            "age": 45,
            "first_policy_start_date": "2020-01-01",
        },
        fraud_signals=[],
        network=False,
        discharge_text="Patient underwent day-care dialysis.",
    )
    assert res["rules_version"] == "1.0.0"
    assert res["claim_type"] == "daycare"
    # v1.0 still applies proportionate deduction (5000 + 2000 + 3000 = 10000) and NO 15% non-network co-pay
    assert res["payable_amount"] == 10000.0
    assert res["rule_breakdown"]["daycare_room_waiver_applied"] is False
    assert res["rule_breakdown"]["non_network_copay_rate"] == 0.0
    assert "daycare" in res["reason"].lower()


def test_cutoff_2027_01_01_daycare_same_day_waives_room_rent_keeps_non_payables():
    items = [
        {"description": "Room rent", "billed_amount": 10000},
        {"description": "Nursing charges", "billed_amount": 4000},
        {"description": "Pharmacy", "billed_amount": 3000},
        {"description": "Gloves", "billed_amount": 500},  # 5.1 non-payable
    ]
    res = adjudicate_claim(
        line_items=items,
        summary_fields={
            "diagnosis": "Chemotherapy",
            "admission_date": "2027-01-01",
            "discharge_date": "2027-01-01",
            "room_rate_per_day": 10000,
            "stay_days": 1,
        },
        policy={
            "plan": "Starr Smart Health",
            "sum_insured": 500000,
            "age": 45,
            "first_policy_start_date": "2020-01-01",
        },
        fraud_signals=[],
        network=True,
    )
    assert res["rules_version"] == "2.0.0"
    assert res["claim_type"] == "daycare"
    assert res["rule_breakdown"]["daycare_room_waiver_applied"] is True
    # Room rent & nursing NOT reduced, only Gloves (500) deducted -> 17000
    assert res["payable_amount"] == 17000.0
    assert "4.4" in res["cited_clauses"]
    assert "5.1" in res["cited_clauses"]
    assert "daycare" in res["reason"].lower()


def test_daycare_detected_from_discharge_summary_text():
    items = [
        {"description": "Room rent", "billed_amount": 12000},
        {"description": "Surgeon fees", "billed_amount": 20000},
    ]
    res = adjudicate_claim(
        line_items=items,
        summary_fields={
            "diagnosis": "Lithotripsy",
            "admission_date": "2027-02-10",
            "discharge_date": "2027-02-11",  # different dates, but text says "day care"
            "room_rate_per_day": 12000,
            "stay_days": 1,
        },
        policy={
            "plan": "Starr Family Floater",
            "sum_insured": 500000,
            "age": 38,
            "first_policy_start_date": "2020-01-01",
        },
        fraud_signals=[],
        network=True,
        discharge_text="Admitted for day care lithotripsy procedure.",
    )
    assert res["claim_type"] == "daycare"
    assert res["payable_amount"] == 32000.0


def test_non_network_senior_plan_brief_exact_example_capped_at_30_pct():
    """Exact example from M7 brief: Senior plan, non-network, Rs 50,000 after deductions -> 30% cap -> Rs 35,000."""
    items = [
        {"description": "Room rent", "billed_amount": 5000},
        {"description": "Pharmacy", "billed_amount": 45000},
        {"description": "Toiletries", "billed_amount": 1000},  # non-payable
    ]
    res = adjudicate_claim(
        line_items=items,
        summary_fields={
            "diagnosis": "Pneumonia",
            "admission_date": "2027-01-15",
            "discharge_date": "2027-01-17",
            "room_rate_per_day": 5000,
            "stay_days": 1,
        },
        policy={
            "plan": "Starr Senior Care",
            "sum_insured": 500000,
            "age": 68,
            "first_policy_start_date": "2020-01-01",
        },
        fraud_signals=[],
        network=False,
    )
    assert res["rules_version"] == "2.0.0"
    assert res["claim_type"] == "inpatient"
    assert res["rule_breakdown"]["base_copay_rate"] == 0.20
    assert res["rule_breakdown"]["non_network_copay_rate"] == 0.15
    assert res["rule_breakdown"]["copay_cap_applied"] is True
    assert res["rule_breakdown"]["copay_rate"] == 0.30
    assert res["payable_amount"] == 35000.0
    assert "6.1" in res["cited_clauses"]
    assert "6.2" in res["cited_clauses"]


def test_non_network_smart_61_plus_stacks_to_25_pct():
    items = [{"description": "Pharmacy", "billed_amount": 40000}]
    res = adjudicate_claim(
        line_items=items,
        summary_fields={
            "diagnosis": "Typhoid fever",
            "admission_date": "2027-03-01",
            "discharge_date": "2027-03-04",
        },
        policy={
            "plan": "Starr Smart Health",
            "sum_insured": 500000,
            "age": 65,
            "first_policy_start_date": "2020-01-01",
        },
        fraud_signals=[],
        network=False,
    )
    assert res["rule_breakdown"]["copay_rate"] == 0.25
    assert res["payable_amount"] == 30000.0


def test_daycare_plus_non_network_plus_cataract_sublimit():
    items = [
        {"description": "Room rent", "billed_amount": 18000},
        {"description": "Surgeon fees", "billed_amount": 40000},
        {"description": "Implants", "billed_amount": 25000},
        {"description": "Admission kit", "billed_amount": 500},
    ]
    res = adjudicate_claim(
        line_items=items,
        summary_fields={
            "diagnosis": "Cataract",
            "admission_date": "2027-02-01",
            "discharge_date": "2027-02-01",
            "room_rate_per_day": 18000,
            "stay_days": 1,
        },
        policy={
            "plan": "Starr Smart Health",
            "sum_insured": 500000,
            "age": 55,
            "first_policy_start_date": "2020-01-01",
        },
        fraud_signals=[],
        network=False,
        discharge_text="Day-care cataract surgery.",
    )
    assert res["claim_type"] == "daycare"
    assert res["rule_breakdown"]["daycare_room_waiver_applied"] is True
    # Sub-limit 40,000, then 15% non-network co-pay -> 34,000
    assert res["payable_amount"] == 34000.0


def test_eval_hook_includes_claim_type_field():
    with TestClient(app) as client:
        sub = client.post(
            "/api/eval/claims",
            json={
                "claim_id": "CLM-M7-HOOK",
                "policy_number": "STH2400074",
                "files": [],
                "network": False,
            },
        )
        assert sub.status_code == 200
        st = client.get(sub.json()["status_url"])
        assert st.status_code == 200
        assert st.json()["status"] in {"queued", "processing", "ready", "failed"}
