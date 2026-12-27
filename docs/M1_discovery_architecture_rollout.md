# M1 — Discovery, Architecture & Rollout Plan
**Client:** Starr Health Insurance Ltd. (40,000 claims/month, 10–40 pages/claim)  
**Target SLA:** Reduce turnaround from **4 days** to **< 12 hours** (copilot pre-adjudication in **< 15 seconds/claim**).  
**Engagement Scope:** 5-day Forward-Deployed Engineering (FDE) deployment into Starr Health's India environment with legacy SOAP core integration and mid-week scope change readiness.

---

## 1. Discovery Summary & Baseline Diagnosis

| Dimension | Current State | Target State (with Copilot) |
|---|---|---|
| Monthly volume | 40,000 claims (~1,333/day, ~180/hour peak) | 40,000+ claims/month with horizontal async workers |
| Pages per claim | 10–40 mixed PDFs/photos (handwritten Rx, bills, lab, ID) | Auto-classified & OCR'd in parallel (< 15s/claim) |
| Turnaround (TAT) | **4 days** (regulator pressure to compress) | **< 12 hours** overall; straight-through prep in seconds |
| Rule application | Manual Excel/lookup of room rent, co-pay, sub-limits, non-payables | Deterministic YAML rules engine + exact clause citations |
| Fraud detection | Post-facto sampling | Real-time pre-payment flags (duplicate, tampered total, dates, identity) |
| Core integration | Legacy SOAP/XML (2–6s latency, 5-min / 25-call session expiry) | Resilient adapter with proactive session refresh, retries & idempotency |
| Auditability | Scattered remarks | Immutable append-only audit log of every automated & human action |

### Key Bottlenecks Identified
1. **Unstructured multi-source packets**: Claim folders contain unlabelled scans (`scan_01.pdf`, `IMG_4265.jpg`), skewed phone photos, and handwritten prescriptions (including Hindi/Devanagari).
2. **Arithmetic & proportionate deduction errors**: Clause 4.2 proportionate deduction applies **only** to room rent, nursing, doctor visit, surgeon, anaesthetist & OT charges — *exempting* pharmacy, implants, consumables & diagnostics. Manual miscalculation causes both leakage and IRDAI grievance escalations.
3. **Legacy core fragility**: Direct synchronous SOAP calls from UI threads stall officers for 2–6s per operation and fail on `SESSION_EXPIRED` or `SYSTEM_BUSY`.

---

## 2. Target Architecture

```text
Multi-file Upload / Eval Hook / Email Intake
                 │
                 ▼
   Async Job Queue (retries, backoff, progress)
                 │
    ┌────────────┴────────────┐
    ▼                         ▼
PyMuPDF + OpenCV          SOAP Core Adapter (M6)
(render, deskew, dHash)   (session pool, GetPolicy, cache)
    │                         │
    ▼                         │
Gemini Vision (primary)       │
+ Local RapidOCR/ONNX (India) │
    │                         │
    ▼                         │
Page Classifier + Structured  │
Extractor w/ Bounding Boxes   │
    └────────────┬────────────┘
                 ▼
     Fraud & Quality Detector (M4)
     (duplicate_bill, impossible_dates,
      total_mismatch, name_age_mismatch)
                 │
                 ▼
   Deterministic Rules Engine (M3)
   (config/policy_rules.yaml — M7-ready)
                 │
                 ▼
   Clause Reasoner w/ Citations (M3)
   (Gemini grounded strictly on rule output)
                 │
                 ▼
   Officer Workbench (M5) + Grounded Claim Chat
   (source-page highlighting, mandatory override reason)
                 │
                 ▼
   SOAP Push (Idempotent RequestId) + Reconcile
                 │
                 ▼
   Immutable Audit Log (G2) + Telemetry/Evals (G1)
```

**Design principle:** *LLM extracts and explains; deterministic code calculates money.* The LLM is never allowed to compute payable amounts or silently alter totals, dates, or policy rules.

---

## 3. Data Residency & Regulatory Compliance (India / IRDAI / DPDP Act 2023)

1. **Compute & Storage strictly in India**: Deploy containers, PostgreSQL database, and encrypted object storage inside AWS **`ap-south-1` (Mumbai)** / GCP **`asia-south1` (Mumbai)** or Starr Health's **on-prem data center** via the bundled `docker-compose.yml`.
2. **OCR & LLM Data Sovereignty**:
   - **Air-gapped / Strict Mode**: Set `OCR_PROVIDER=local` to run 100% offline using local RapidOCR (ONNX Runtime) + deterministic clause grounding — **zero bytes leave the VPC**.
   - **Managed Cloud AI Mode**: Set `GEMINI_INDIA_VERTEX_ENDPOINT` pointing to Vertex AI **`asia-south1` (Mumbai)** with enterprise zero-data-retention (ZDR) agreement and customer-managed encryption keys (CMEK).
3. **DPDP Act 2023 & IRDAI Cybersecurity**:
   - TLS 1.3 in transit; AES-256 at rest; XXE-safe XML parsing (`defusedxml`).
   - Role-based access (Officer, Supervisor, Auditor) with mandatory override reasons and immutable timestamps.
   - Zero PII logged in application stdout or external telemetry.

---

## 4. Pilot Rollout Plan (5 Officers, 4 Weeks)

| Phase | Duration | Scope | Exit Criteria |
|---|---|---|---|
| **Phase 0: Shadow Mode** | Days 1–5 | Copilot runs silently alongside 500 historical/live claims. No core writes. | Payable MAE < ₹500, Decision accuracy > 90%, Fraud recall > 95%. |
| **Phase 1: Pilot (5 Officers)** | Weeks 2–3 | 5 trained claims officers (2 Smart, 2 Family, 1 Senior Care specialist) adjudicate **all** assigned claims via Workbench. Auto-push **off** for `query`/`reject`. | Officer TAT drops > 50%; override rate < 15%; zero unlogged overrides; zero duplicate SOAP submissions. |
| **Phase 2: Controlled Production** | Week 4 | Scale to 25 officers + enable automated `GetClaimStatus` nightly reconciliation & M7 policy updates via YAML config. | SLA < 12h met on 95% of clean claims; IRDAI audit pack validated. |
| **Phase 3: Full Rollout** | Weeks 5–8 | All claims teams (~40k claims/mo), horizontal worker scaling (8–16 replicas behind Redis/SQS + RDS Postgres Multi-AZ Mumbai). | 40,000 claims/mo sustained at < 2s p95 queue pickup & < ₹1.50/claim AI cost. |

---

## 5. Success Metrics (KPIs)

- **Turnaround Time (TAT)**: End-to-end median TAT from upload to officer decision reduced from **4 days → < 12 hours** (copilot processing **< 15s**).
- **Financial Accuracy**: Payable amount **within ₹100** on ≥ 90% of gold/audit claims; **0%** unauthorized rule drift.
- **Extraction Quality**: Macro field-level **F1 ≥ 0.92** (`patient_name`, `admission_date`, `discharge_date`, `diagnosis`, `total_billed`).
- **Fraud Precision / Recall**: Catch **100%** of planted `total_mismatch`, `impossible_dates`, `duplicate_bill`, `name_age_mismatch` cases with **< 5%** false-positive rate.
- **Unit Economics**: Average AI/OCR cost **< ₹2.00 / claim** (₹0.00 in local offline mode).
- **Officer Adoption**: Override rate stabilizes **< 15%**; every override includes a documented reason.

---

## 6. Risk Register & Mitigations

| Risk | Severity | Mitigation |
|---|---|---|
| Legacy SOAP outage / `SYSTEM_BUSY` / session drops | High | Proactive session refresh (270s / 22 calls), exponential backoff retry, local `policies_cache`, deterministic `RequestId` idempotency. |
| Mid-week policy change request (M7) | High | Declarative YAML rules (`config/policy_rules.yaml`) + versioned `policy_clauses.json` + automated regression evals (`python -m eval.run_eval`). |
| Handwritten / Hindi / degraded phone photos | Medium | Dual-engine OCR: Gemini Vision primary (multilingual + handwriting) + OpenCV deskewing & RapidOCR offline fallback. |
| LLM hallucinating payable amounts | Critical | Architectural hard separation: LLM never computes money; deterministic Python engine produces every line item & final payable amount. |
| Duplicate bill submitted slightly re-scanned | Medium | 3-layer detection: normalized `bill_no` + perceptual `dHash` (Hamming ≤ 5) + `(patient, admission_date, amount)` signature. |
| PII leakage outside India | Critical | On-prem Docker Compose option, `OCR_PROVIDER=local` air-gap switch, Vertex AI `asia-south1` endpoint support. |
