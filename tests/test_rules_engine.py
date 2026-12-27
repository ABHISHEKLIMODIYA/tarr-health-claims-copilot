from app.services.rules_engine import adjudicate_claim


def test_smart_health_within_limit_minor_non_payables_approves():
    items = [
        {"description": "Room rent", "billed_amount": 30000},
        {"description": "Nursing charges", "billed_amount": 4800},
        {"description": "Doctor visit charges", "billed_amount": 7200},
        {"description": "Pharmacy", "billed_amount": 5300},
        {"description": "Diagnostics", "billed_amount": 2800},
        {"description": "Consumables", "billed_amount": 1200},
        {"description": "Diet charges for attendant", "billed_amount": 400},
        {"description": "Gloves", "billed_amount": 250},
    ]
    res = adjudicate_claim(
        line_items=items,
        summary_fields={
            "diagnosis": "Dengue fever",
            "admission_date": "2026-11-21",
            "discharge_date": "2026-11-27",
            "room_type": "Single room",
            "room_rate_per_day": 5000,
            "stay_days": 6,
        },
        policy={
            "plan": "Starr Smart Health",
            "sum_insured": 500000,
            "age": 52,
            "first_policy_start_date": "2020-01-01",
        },
        fraud_signals=[],
    )
    assert res["decision"] == "approve"
    assert res["payable_amount"] == 51300.0
    assert "5.1" in res["cited_clauses"]


def test_proportionate_deduction_exempts_pharmacy_diagnostics_consumables_implants():
    items = [
        {"description": "Room rent", "billed_amount": 20000},  # 10k/day x 2, limit 5k -> 0.5x
        {"description": "Nursing charges", "billed_amount": 4000},  # 0.5x -> 2000
        {"description": "Doctor visit charges", "billed_amount": 6000},  # 0.5x -> 3000
        {"description": "Surgeon fees", "billed_amount": 10000},  # 0.5x -> 5000
        {"description": "Anaesthetist fees", "billed_amount": 2000},  # 0.5x -> 1000
        {"description": "OT charges", "billed_amount": 4000},  # 0.5x -> 2000
        {"description": "Pharmacy", "billed_amount": 5000},  # exempt -> 5000
        {"description": "Diagnostics", "billed_amount": 3000},  # exempt -> 3000
        {"description": "Consumables", "billed_amount": 1000},  # exempt -> 1000
        {"description": "Implants", "billed_amount": 8000},  # exempt -> 8000
    ]
    res = adjudicate_claim(
        line_items=items,
        summary_fields={
            "diagnosis": "Acute appendicitis",
            "admission_date": "2026-10-01",
            "discharge_date": "2026-10-03",
            "room_type": "Single room",
            "room_rate_per_day": 10000,
            "stay_days": 2,
        },
        policy={
            "plan": "Starr Smart Health",
            "sum_insured": 500000,
            "age": 40,
            "first_policy_start_date": "2020-01-01",
        },
        fraud_signals=[],
    )
    assert res["decision"] == "partial"
    # (10000 + 2000 + 3000 + 5000 + 1000 + 2000) + (5000 + 3000 + 1000 + 8000) = 23000 + 17000 = 40000
    assert res["payable_amount"] == 40000.0
    assert "4.1" in res["cited_clauses"]
    assert "4.2" in res["cited_clauses"]


def test_senior_care_cataract_sublimit_then_copay():
    items = [
        {"description": "Room rent", "billed_amount": 5000},
        {"description": "Surgeon fees", "billed_amount": 45000},
        {"description": "Implants", "billed_amount": 30000},
    ]
    res = adjudicate_claim(
        line_items=items,
        summary_fields={
            "diagnosis": "Cataract",
            "admission_date": "2026-11-15",
            "discharge_date": "2026-11-16",
            "room_type": "Single room",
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
    )
    # Cataract sub-limit 30,000, then 20% co-pay -> 24,000
    assert res["decision"] == "partial"
    assert res["payable_amount"] == 24000.0
    assert "4.3" in res["cited_clauses"]
    assert "6.1" in res["cited_clauses"]


def test_initial_waiting_period_rejects_illness_but_allows_accident():
    items = [{"description": "Room rent", "billed_amount": 10000}]
    illness_res = adjudicate_claim(
        line_items=items,
        summary_fields={"diagnosis": "Dengue fever", "admission_date": "2026-11-10"},
        policy={"plan": "Starr Smart Health", "sum_insured": 500000, "first_policy_start_date": "2026-11-01"},
        fraud_signals=[],
    )
    assert illness_res["decision"] == "reject"
    assert illness_res["payable_amount"] == 0.0
    assert "3.1" in illness_res["cited_clauses"]

    accident_res = adjudicate_claim(
        line_items=items,
        summary_fields={"diagnosis": "Fracture of radius", "admission_date": "2026-11-10"},
        policy={"plan": "Starr Smart Health", "sum_insured": 500000, "first_policy_start_date": "2026-11-01"},
        fraud_signals=[],
    )
    assert accident_res["decision"] == "approve"
    assert accident_res["payable_amount"] == 10000.0


def test_specific_waiting_period_24_months():
    items = [{"description": "Room rent", "billed_amount": 25000}]
    res = adjudicate_claim(
        line_items=items,
        summary_fields={"diagnosis": "Cataract", "admission_date": "2026-11-01"},
        policy={"plan": "Starr Family Floater", "sum_insured": 500000, "first_policy_start_date": "2025-11-01"},
        fraud_signals=[],
    )
    assert res["decision"] == "reject"
    assert res["payable_amount"] == 0.0
    assert "3.2" in res["cited_clauses"]


def test_fraud_signal_routes_to_query():
    items = [{"description": "Room rent", "billed_amount": 20000}]
    res = adjudicate_claim(
        line_items=items,
        summary_fields={"diagnosis": "Dengue fever", "admission_date": "2026-11-01", "room_rate_per_day": 5000},
        policy={"plan": "Starr Smart Health", "sum_insured": 500000, "first_policy_start_date": "2020-01-01"},
        fraud_signals=[{"flag_type": "total_mismatch", "severity": "high", "summary": "Total mismatch"}],
    )
    assert res["decision"] == "query"
    assert "7.4" in res["cited_clauses"]


def test_impossible_dates_skips_waiting_period_rejection_and_queries():
    items = [{"description": "Surgeon fees", "billed_amount": 60000}]
    res = adjudicate_claim(
        line_items=items,
        summary_fields={"diagnosis": "Cataract", "admission_date": "2026-10-16", "discharge_date": "2026-10-14"},
        policy={"plan": "Starr Smart Health", "sum_insured": 500000, "first_policy_start_date": "2026-01-01"},
        fraud_signals=[{"flag_type": "impossible_dates", "severity": "high", "summary": "Discharge before admission"}],
    )
    assert res["decision"] == "query"
    assert res["payable_amount"] == 40000.0
    assert "4.3" in res["cited_clauses"]
    assert "7.4" in res["cited_clauses"]
