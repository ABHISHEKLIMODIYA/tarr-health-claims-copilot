"""Evaluate M7 change-request cases comparing Rules v1.0 (before) vs Rules v2.0 (after).

Usage:
    python -m eval.run_m7_eval
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.rules_engine import adjudicate_claim, load_policy_rules


def main():
    cases = json.loads((ROOT / "eval" / "m7_cases.json").read_text(encoding="utf-8"))
    rules_v2 = load_policy_rules()
    # Build a v1-only snapshot for the "before" comparison
    rules_v1 = json.loads(json.dumps(rules_v2))
    rules_v1["rule_versions"] = {"v1": rules_v2["rule_versions"]["v1"] | {"effective_to": None}}

    v1_exact = 0
    v2_exact = 0
    rows = []
    for c in cases:
        r_before = adjudicate_claim(
            line_items=c["line_items"],
            summary_fields=c["fields"],
            policy=c["policy"],
            fraud_signals=[],
            network=c["network"],
            discharge_text=c["discharge_text"],
            rules=rules_v1,
        )
        r_after = adjudicate_claim(
            line_items=c["line_items"],
            summary_fields=c["fields"],
            policy=c["policy"],
            fraud_signals=[],
            network=c["network"],
            discharge_text=c["discharge_text"],
            rules=rules_v2,
        )
        b_ok = abs(r_before["payable_amount"] - c["expected_payable_v2"]) <= 1.0
        a_ok = (
            abs(r_after["payable_amount"] - c["expected_payable_v2"]) <= 1.0
            and r_after["claim_type"] == c["expected_claim_type"]
            and r_after["decision"] == c["expected_decision"]
        )
        v1_exact += int(b_ok)
        v2_exact += int(a_ok)
        rows.append(
            {
                "case_id": c["case_id"],
                "expected_payable": c["expected_payable_v2"],
                "v1_payable": r_before["payable_amount"],
                "v2_payable": r_after["payable_amount"],
                "v2_claim_type": r_after["claim_type"],
                "v2_decision": r_after["decision"],
                "v2_rules_version": r_after["rules_version"],
                "pass": a_ok,
            }
        )
        print(
            f"[{'PASS' if a_ok else 'FAIL'}] {c['case_id']}: "
            f"before(v1)=INR {r_before['payable_amount']:.0f} -> after(v2)=INR {r_after['payable_amount']:.0f} "
            f"(expected {c['expected_payable_v2']}) | type={r_after['claim_type']} | rv={r_after['rules_version']}"
        )

    out = {
        "total_cases": len(cases),
        "before_v1_exact_matches": v1_exact,
        "after_v2_exact_matches": v2_exact,
        "before_v1_accuracy_pct": round(v1_exact / len(cases) * 100, 1),
        "after_v2_accuracy_pct": round(v2_exact / len(cases) * 100, 1),
        "cases": rows,
    }
    out_path = ROOT / "eval" / "results" / "m7_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== M7 SUMMARY ===")
    print(json.dumps({k: v for k, v in out.items() if k != "cases"}, indent=2))


if __name__ == "__main__":
    main()
