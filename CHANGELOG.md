# Changelog

All notable changes to Starr Health Claims Copilot are documented here.

## [2.0.0] - 2026-12-26 (M7 Change Request — FY2027 Policy Year)
### Why
Starr Health approved two policy-year changes effective **1 Jan 2027** (claims admitted before `2027-01-01` keep v1.0 rules unchanged).

### Added
- **Date-versioned rules engine** (`config/policy_rules.yaml` → `rule_versions.v1` / `rule_versions.v2`, `resolve_rule_version()` in `app/services/rules_engine.py`): automatically selects **v1.0** for `admission_date <= 2026-12-31` and **v2.0** for `admission_date >= 2027-01-01`.
- **New claim type `daycare`** (`classify_claim_type()` in `app/services/rules_engine.py`, Clause `4.4`):
  - Detected deterministically when discharge summary/clinical docs mention `"day care"` / `"day-care"`, OR `admission_date == discharge_date`, OR explicitly submitted as `daycare`.
  - Under v2.0, waives room-rent capping (Clause `4.1`) and proportionate deduction (Clause `4.2`), while keeping non-payables (`5.1`), waiting periods (`3.1`/`3.2`), cataract sub-limits (`4.3`), and co-pay (`6.1`/`6.2`).
  - Surfaced in the Officer Workbench header/queue, decision reason string, audit logs, and test hook result (`"claim_type": "inpatient" | "daycare"`).
- **Non-network hospital 15% co-pay rule** (Clause `6.2`):
  - Applies under v2.0 whenever `network == false`, stacked on top of base/age co-pay (Smart 10% at 61+, Senior 20%, Family 0%), **capped at 30% combined co-pay** after all other deductions and sub-limits.
  - Added officer `Re-Adjudicate` endpoint (`POST /api/claims/{id}/re-adjudicate`) and Workbench network toggle (supports `Network`, `Non-Network`, and `Unknown` on upload) without re-running OCR.
- **Additive schema migration** in `init_db()` adding `claims.rules_version` (`DEFAULT '1.0.0'`) so existing databases and in-flight queued claims migrate with zero downtime.
- **Upgraded Officer Workbench UI**: payout waterfall bar, Rules v2.0 / Day-Care / Non-Network badges, document zoom controls, live Policy Rules viewer tab, markdown-formatted clause reasoning & claim chat, and SLA acceleration banner.
- **Tests & Evals**: 7 new M7 unit tests (`tests/test_m7_rules.py`) including the `2026-12-31` vs `2027-01-01` cut-off, plus 7 reproducible M7 eval scenarios (`eval/m7_cases.json`, `eval/run_m7_eval.py`) raising M7 accuracy from **14.3% (1/7)** → **100.0% (7/7)**.

### Changed
- Eval hook (`GET /api/eval/claims/{id}/status`) now includes `"claim_type": "inpatient" | "daycare"` inside `result`; all other fields remain unchanged.

---

## [1.0.0] - 2026-12-26
### Added
- **M1**: Discovery, architecture, India data residency approach, risk register, and 5-officer pilot rollout plan (`docs/M1_discovery_architecture_rollout.md`).
- **M2**: Async ingestion pipeline with PDF rendering (PyMuPDF), OpenCV deskewing, 256-bit perceptual dHash dedup, page classification, and dual-engine OCR (Gemini Vision primary + local RapidOCR/ONNX fallback with bounding boxes).
- **M3**: Config-driven deterministic adjudication engine (`config/policy_rules.yaml`) covering waiting periods (3.1, 3.2), room rent limits (4.1), proportionate deduction (4.2), cataract sub-limits (4.3), non-payables (5.1), exclusions (5.2), and co-pay (6.1) with exact policy clause citations (`config/policy_clauses.json`).
- **M4**: Fraud & quality detector covering `duplicate_bill`, `impossible_dates`, `total_mismatch`, and `name_age_mismatch` across documents, across claims, and against core SOAP policy records.
- **M5**: Officer Workbench SPA with live queue, source-page document viewer with bounding-box field highlighting, approve/override workflow with mandatory override reason, and SLA turnaround metrics.
- **M6**: Thread-safe legacy SOAP 1.1 adapter with proactive session refresh (270s / 22 calls), reactive re-login on `SESSION_EXPIRED`, exponential backoff retries on `SYSTEM_BUSY`, XXE-safe XML parsing (`defusedxml`), idempotent `RequestId` submission, and status reconciliation.
- **G1**: Reproducible evaluation harness (`eval/run_eval.py`) reporting field-level F1, payable error, decision accuracy, INR cost/claim, and per-step latency.
- **G2**: Immutable audit trail logging every ingestion, automated adjudication, human approval/override, and SOAP sync.
- **Bonus**: Handwritten Hindi extraction support via Gemini Vision, grounded single-claim officer chat, and Docker Compose on-prem deployment (`Dockerfile`, `docker-compose.yml`).
