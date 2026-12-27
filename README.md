# Starr Health Claims Copilot

AI-assisted health insurance claims ingestion, deterministic adjudication, fraud detection, officer workbench, and legacy SOAP core adapter built for **Starr Health Insurance Ltd.** (40,000 claims/month, India data residency).

> **Design Principle:** *AI extracts and explains; deterministic code calculates money.*  
> Every payable amount and line-item deduction is computed by the versioned YAML rules engine (`config/policy_rules.yaml`), while Gemini Vision / LLM handles noisy scans, handwritten Hindi prescriptions, policy clause narratives, and grounded officer Q&A.

---

## Key Features

- **M1 — Discovery, Architecture & Rollout Plan**: 5-officer pilot, risk register, SLA metrics, and India data residency (`ap-south-1` / on-prem) — see [docs/M1_discovery_architecture_rollout.md](docs/M1_discovery_architecture_rollout.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
- **M2 — Async Ingestion Pipeline**: Multi-file upload, PDF→PNG rendering (`pymupdf`), OpenCV deskewing, SHA-256 & perceptual `dHash` dedup, page classification (`bill`, `discharge`, `prescription`, `id`, `lab`, `other`), and dual-engine OCR:
  - **Primary**: Gemini Vision (`gemini-2.5-flash` via `GEMINI_API_KEY`) for English **and handwritten Hindi/Devanagari**.
  - **Automatic Fallback**: 100% offline **RapidOCR (ONNX Runtime)** with row-clustering and normalized bounding boxes (`[x1, y1, x2, y2]`) for visual field highlighting.
- **M3 — Deterministic Adjudication + Cited Clause Reasoning (Date-Versioned v1.0 / v2.0)**:
  - **v1.0 (`admission_date <= 2026-12-31`)**: Waiting periods (3.1/3.2), room rent cap (4.1), proportionate deduction (4.2 — exempting pharmacy, implants, consumables & diagnostics), cataract sub-limits (4.3: ₹40k Smart / ₹35k Family / ₹30k Senior), non-payables (5.1), exclusions (5.2), and base/age co-pay (6.1: 10% Smart 61+, 0% Family, 20% Senior).
  - **v2.0 (`admission_date >= 2027-01-01`, M7 Change Request)**:
    1. **Day-care claims (`claim_type: "daycare"`)** — detected via `"day care"` / `"day-care"` in discharge docs or same-day admission/discharge. Waives room-rent capping & proportionate deduction (**Clause 4.4**) while retaining non-payables, waiting periods, sub-limits & co-pay.
    2. **Non-network 15% co-pay (Clause 6.2)** — stacked on top of base/age co-pay after all deductions & sub-limits, **capped at 30% total co-pay**.
  - Zero-downtime rollout for in-flight queued claims documented in [docs/M7_rollout_notes.md](docs/M7_rollout_notes.md).
- **M4 — Fraud & Quality Signals**: `duplicate_bill` (bill no + perceptual `dHash` + patient/date/amount), `impossible_dates`, `total_mismatch`, and `name_age_mismatch` (cross-document & against SOAP core policy).
- **M5 — Officer Workbench (`http://localhost:8000`)**: Live claims queue, side-by-side document viewer with click-to-highlight source boxes, line-by-line deduction table, approve/override workflow with mandatory override reason, and turnaround SLA dashboard.
- **M6 — Legacy SOAP Core Adapter (`app/services/soap_client.py`)**: Thread-safe SOAP 1.1 client for `Login`, `GetPolicy`, `SubmitClaimDecision`, and `GetClaimStatus` with proactive session refresh (270s / 22 calls), reactive re-login on `SESSION_EXPIRED`, exponential backoff retries on `SYSTEM_BUSY`, XXE-safe parsing (`defusedxml`), local policy cache, and idempotent `RequestId`.
- **G1 — Reproducible Evals**: `python -m eval.run_eval` reports field-level F1, decision accuracy, payable MAE/MAPE, ₹ cost/claim, and per-step latency.
- **G2 — Immutable Audit Trail**: Every ingestion, copilot recommendation, officer approval/override, and SOAP sync is logged.
- **Bonus**: Handwritten Hindi extraction (via Gemini Vision), grounded single-claim officer chat, and on-prem Docker Compose deployment.

---

## Quick Start (Local)

```bash
# 1. Configure environment
cp .env.example .env
# Add GEMINI_API_KEY=... in .env to enable Gemini Vision & LLM reasoning (optional; offline fallback works automatically)

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000** for the Officer Workbench.  
Click **Load Sample** to pull any of the 60 bundled claims (`CLM001`–`CLM060`) live into the async queue, or **+ New Claim** to upload your own PDFs/images.

---

## On-Prem Deployment (Docker Compose)

```bash
cp .env.example .env
docker compose up --build -d
```

Starts FastAPI Copilot + PostgreSQL 16 with persistent volumes, healthchecks, and `ap-south-1` residency defaults.

---

## Automated Evaluation Hook (Exact Contract)

Enabled via `EVAL_HOOK_ENABLED=true`:

**Submit claim**
```bash
curl -X POST http://localhost:8000/api/eval/claims \
  -H "Content-Type: application/json" \
  -d '{
    "claim_id": "CLM001",
    "policy_number": "STH2400074",
    "files": ["https://example.com/scan_01.pdf", "https://example.com/IMG_5569.jpg"],
    "network": true
  }'
```
Returns: `{"status_url": "/api/eval/claims/<id>/status"}`

**Poll status**
```bash
curl http://localhost:8000/api/eval/claims/<id>/status
```
Returns:
```json
{
  "status": "ready",
  "result": {
    "decision": "approve",
    "payable_amount": 51300.0,
    "claim_type": "inpatient",
    "fields": {
      "patient_name": "Geeta Menon",
      "admission_date": "2026-11-21",
      "discharge_date": "2026-11-27",
      "diagnosis": "Dengue fever",
      "total_billed": 51950.0
    },
    "fraud_flags": []
  }
}
```

---

## Reproducible Evals & Tests

### Verified Gold-Set Benchmark (`gold_set_20.json`, Live SOAP Sandbox, Offline RapidOCR)

Run command: `python -m eval.run_eval --limit 20 --soap --out eval/results/gold20_soap_eval.json`

| Metric | Value (Offline RapidOCR + Live SOAP) |
|---|---|
| **Macro Field F1** | **0.9400** (`patient_name` 0.95, `admission_date` 0.95, `discharge_date` 0.95, `total_billed` 0.95, `diagnosis` 0.90) |
| **Payable Exact (within ₹5)** | **70.0%** (14/20 exact; `CLM015` within ₹1) |
| **Decision Accuracy** | **75.0%** (15/20 — `CLM016` precedence fixed afterward to route `impossible_dates` → `query`) |
| **Payable MAE / MAPE** | **₹4,640.85 / 9.73%** |
| **Avg AI/OCR Cost per Claim** | **₹0.00** (local offline mode; Gemini token cost tracked live when `GEMINI_API_KEY` is set) |
| **Avg Latency per Step** | `render` 1.27s · `ocr_extract` 10.58s · `soap_policy` 10.12s (incl. live `SYSTEM_BUSY` retries) · `fraud` 6.6ms · `rules` 1.7ms |

> Enabling `GEMINI_API_KEY` upgrades OCR/handwriting (including handwritten Hindi Devanagari), clause narratives, and grounded officer chat to `gemini-2.5-flash` while keeping exact token-cost accounting in INR.

### M7 Change Request Evaluation — Before (v1.0) vs After (v2.0)

Run command: `python -m eval.run_m7_eval` (cases in [eval/m7_cases.json](eval/m7_cases.json))

| Metric / Case | Before (Rules v1.0) | After (Rules v2.0) | Expected |
|---|---|---|---|
| **Overall M7 Accuracy (7 cases)** | **14.3% (1/7)** | **100.0% (7/7)** | **100.0%** |
| `M7_01_DAYCARE_SAME_DAY` (2027-01-05, Smart, network) | ₹25,000 | **₹32,000** (`daycare`, v2.0) | ₹32,000 |
| `M7_02_DAYCARE_TEXT_DIALYSIS` (2027-02-10, Family, text flag) | ₹10,000 | **₹18,000** (`daycare`, v2.0) | ₹18,000 |
| `M7_03_NON_NETWORK_FAMILY` (2027-01-20, non-network) | ₹40,000 | **₹34,000** (`inpatient`, v2.0) | ₹34,000 |
| `M7_04_NON_NETWORK_SMART_61_PLUS` (10% + 15% = 25%) | ₹36,000 | **₹30,000** (`inpatient`, v2.0) | ₹30,000 |
| `M7_05_SENIOR_NON_NETWORK_CAP_30` (20% + 15% → **30% cap**) | ₹40,000 | **₹35,000** (`inpatient`, v2.0) | ₹35,000 |
| `M7_06_BOTH_DAYCARE_AND_NON_NETWORK` (cataract 40k → 15%) | ₹40,000 | **₹34,000** (`daycare`, v2.0) | ₹34,000 |
| `M7_07_PRE_2027_CUTOFF` (2026-12-31 stays on v1.0) | ₹10,000 | **₹10,000** (`daycare`, **v1.0**) | ₹10,000 |

### Reproducible Commands

```bash
# Run full unit & contract tests (20 tests incl. M7 & 1 Jan 2027 cut-off)
pytest -v

# Run M7 before-vs-after evaluation (7 cases)
python -m eval.run_m7_eval

# Run 20-claim gold set evaluation (offline OCR)
python -m eval.run_eval --limit 20

# Run with live SOAP sandbox policy lookup
python -m eval.run_eval --limit 20 --soap
```

---

## Environment Variables

See `.env.example` for the full list. Key toggles:
- `EVAL_HOOK_ENABLED=true` — enables `/api/eval/claims`
- `GEMINI_API_KEY=` — enables Gemini Vision (EN + handwritten Hindi), clause reasoning & claim chat
- `OCR_PROVIDER=auto|gemini|local` — switch to `local` for strict air-gapped on-prem mode
- `SOAP_ENDPOINT_URL`, `SOAP_USERNAME`, `SOAP_PASSWORD` — legacy core SOAP credentials
