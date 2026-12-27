"""G1: Reproducible evaluation harness for Starr Health Claims Copilot.

Runs the 20-claim gold set through the full pipeline (OCR -> SOAP GetPolicy ->
Fraud Detection -> Deterministic Rules Engine -> Clause Reasoning) and reports:
  - Field-level F1 / exact match (patient_name, admission_date, discharge_date, diagnosis, total_billed)
  - Decision accuracy (approve / partial / reject / query)
  - Payable amount MAE, MAPE, and within-₹100 / exact match rate
  - Fraud flag detection summary
  - Average INR cost per claim & step-by-step latency breakdown

Usage:
    python -m eval.run_eval
    python -m eval.run_eval --limit 20 --soap
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.database import Base, Claim, SessionLocal, engine, new_id
from app.services.pipeline import run_claim_pipeline


def _norm_str(s: Any) -> str:
    if s is None:
        return ""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _field_match(field: str, pred: Any, gold: Any) -> bool:
    if field == "total_billed":
        if pred is None or gold is None:
            return False
        return abs(float(pred) - float(gold)) <= 1.0
    if field == "diagnosis":
        np, ng = _norm_str(pred), _norm_str(gold)
        return bool(np and ng and (np == ng or ng in np or np in ng))
    return _norm_str(pred) == _norm_str(gold)


def run_evaluation(gold_path: Path, claims_root: Path, use_soap: bool, limit: int, output_path: Path) -> Dict[str, Any]:
    settings = get_settings()
    if not use_soap:
        settings = settings.model_copy(update={"SOAP_ENABLED": False})

    # Fresh in-memory evaluation tables via temp SQLite
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    eval_db_path = output_path.parent / "eval_temp.db"
    eval_db_path.parent.mkdir(parents=True, exist_ok=True)
    if eval_db_path.exists():
        eval_db_path.unlink()
    eval_engine = create_engine(f"sqlite:///{eval_db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=eval_engine)
    EvalSession = sessionmaker(bind=eval_engine)

    gold_rows = json.loads(gold_path.read_text(encoding="utf-8"))
    if limit > 0:
        gold_rows = gold_rows[:limit]

    fields = ["patient_name", "admission_date", "discharge_date", "diagnosis", "total_billed"]
    field_tp = {f: 0 for f in fields}
    field_fp = {f: 0 for f in fields}
    field_fn = {f: 0 for f in fields}

    decision_correct = 0
    payable_exact = 0
    payable_within_100 = 0
    payable_errors: List[float] = []
    payable_pct_errors: List[float] = []
    costs_inr: List[float] = []
    step_latencies: Dict[str, List[float]] = {}
    per_claim: List[Dict[str, Any]] = []

    t_all = time.perf_counter()
    db = EvalSession()
    try:
        for row in gold_rows:
            cid = row["claim_id"]
            cdir = claims_root / cid
            files = sorted(p for p in cdir.iterdir() if p.is_file())
            pk = new_id("eval_")
            db.add(Claim(id=pk, claim_id=cid, source="eval_script", status="queued"))
            db.commit()

            claim = run_claim_pipeline(db, pk, local_files=files, settings=settings)

            pred_fields = {
                "patient_name": claim.patient_name,
                "admission_date": claim.admission_date,
                "discharge_date": claim.discharge_date,
                "diagnosis": claim.diagnosis,
                "total_billed": claim.total_billed,
            }
            f_ok = {}
            for f in fields:
                matched = _field_match(f, pred_fields[f], row.get(f))
                f_ok[f] = matched
                if matched:
                    field_tp[f] += 1
                else:
                    if pred_fields[f] is not None:
                        field_fp[f] += 1
                    if row.get(f) is not None:
                        field_fn[f] += 1

            dec_ok = (claim.auto_decision == row["decision"])
            if dec_ok:
                decision_correct += 1

            gold_pay = float(row["payable_amount"])
            pred_pay = float(claim.auto_payable_amount or 0.0)
            abs_err = abs(pred_pay - gold_pay)
            payable_errors.append(abs_err)
            if gold_pay > 0:
                payable_pct_errors.append(abs_err / gold_pay * 100.0)
            if abs_err <= 5.0:
                payable_exact += 1
            if abs_err <= 100.0:
                payable_within_100 += 1

            costs_inr.append(float(claim.cost_inr or 0.0))
            for sk, sv in (claim.latency_ms or {}).items():
                step_latencies.setdefault(sk, []).append(float(sv))

            per_claim.append(
                {
                    "claim_id": cid,
                    "plan": claim.policy_plan,
                    "gold_decision": row["decision"],
                    "pred_decision": claim.auto_decision,
                    "decision_ok": dec_ok,
                    "gold_payable": gold_pay,
                    "pred_payable": pred_pay,
                    "payable_error": round(pred_pay - gold_pay, 2),
                    "fraud_flags": claim.fraud_flags,
                    "fields_ok": f_ok,
                    "pred_fields": pred_fields,
                    "total_latency_ms": claim.total_latency_ms,
                    "cost_inr": claim.cost_inr,
                }
            )
            status_mark = "PASS" if (dec_ok and abs_err <= 5.0) else "DIFF"
            print(
                f"[{status_mark}] {cid}: dec={claim.auto_decision}/{row['decision']} "
                f"pay={pred_pay:.0f}/{gold_pay:.0f} (err={pred_pay-gold_pay:+.0f}) "
                f"flags={claim.fraud_flags} time={claim.total_latency_ms:.0f}ms"
            )
    finally:
        db.close()

    n = len(gold_rows)
    field_f1 = {}
    for f in fields:
        tp, fp, fn = field_tp[f], field_fp[f], field_fn[f]
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        field_f1[f] = round(f1, 4)

    macro_f1 = round(sum(field_f1.values()) / len(field_f1), 4) if field_f1 else 0.0
    report = {
        "evaluated_claims": n,
        "ocr_engine": f"gemini:{settings.GEMINI_MODEL}" if settings.gemini_enabled else "local_rapidocr",
        "soap_enabled": use_soap,
        "decision_accuracy": round(decision_correct / n, 4) if n else 0.0,
        "payable_exact_within_5_inr_pct": round(payable_exact / n * 100, 1) if n else 0.0,
        "payable_within_100_inr_pct": round(payable_within_100 / n * 100, 1) if n else 0.0,
        "payable_mae_inr": round(sum(payable_errors) / n, 2) if n else 0.0,
        "payable_mape_pct": round(sum(payable_pct_errors) / len(payable_pct_errors), 2) if payable_pct_errors else 0.0,
        "field_f1": field_f1,
        "macro_field_f1": macro_f1,
        "avg_cost_inr_per_claim": round(sum(costs_inr) / n, 4) if n else 0.0,
        "step_latency_avg_ms": {k: round(sum(v) / len(v), 1) for k, v in sorted(step_latencies.items())},
        "total_eval_seconds": round(time.perf_counter() - t_all, 2),
        "per_claim": per_claim,
    }

    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps({k: v for k, v in report.items() if k != "per_claim"}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", default="data/dataset/gold_set_20.json")
    parser.add_argument("--claims", default="data/dataset/claims")
    parser.add_argument("--soap", action="store_true", help="Fetch real policies from SOAP sandbox")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--out", default="eval/results/latest_eval.json")
    args = parser.parse_args()
    run_evaluation(Path(args.gold), Path(args.claims), args.soap, args.limit, Path(args.out))


if __name__ == "__main__":
    main()
