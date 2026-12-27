# System Architecture

```mermaid
flowchart LR
    A[Upload / Eval Hook / Dataset] --> B[FastAPI Gateway]
    B --> C[(SQLite / PostgreSQL)]
    B --> D[Async Job Queue<br/>Retries + Progress]
    D --> E[Document Processor<br/>PyMuPDF + OpenCV + dHash]
    E --> F{OCR Provider}
    F -->|GEMINI_API_KEY set| G[Gemini 2.5 Flash Vision<br/>EN + Handwritten Hindi]
    F -->|Offline / Fallback| H[RapidOCR ONNX<br/>Row-Clustered + BBoxes]
    G --> I[Merged Claim Fields<br/>+ Source Provenance]
    H --> I
    D --> J[SOAP Core Adapter<br/>Session Refresh + Retry + Idempotency]
    J --> K[Legacy Starr SOAP Service]
    I --> L[Fraud & Quality Detector<br/>duplicate / dates / total / identity]
    J --> L
    L --> M[Deterministic Rules Engine<br/>config/policy_rules.yaml]
    M --> N[Clause Reasoner<br/>Exact Policy Citations]
    N --> C
    C --> O[Officer Workbench<br/>Source Highlights + Override + Chat]
    O --> J
    O --> P[Immutable Audit Trail + Evals]
```

## Module Responsibilities

| Module | File | Requirement |
|---|---|---|
| Config & Residency | `app/config.py` | India region, env flags, Gemini/local toggle |
| Database Schema | `app/database.py` | Claims, pages, line items, fraud signals, audit logs, chat, SOAP submissions, policy cache |
| SOAP Legacy Adapter | `app/services/soap_client.py` | M6: Login, GetPolicy, SubmitClaimDecision, GetClaimStatus, session TTL, retries, RequestId |
| Page Processor | `app/services/document_processor.py` | M2: PDF→PNG, deskew, SHA-256 & perceptual dHash, page classifier |
| OCR & Extraction | `app/services/ocr_extractor.py` | M2 + Bonus Hindi: Gemini Vision primary + RapidOCR row-clustered fallback w/ bounding boxes |
| Fraud Detector | `app/services/fraud_detector.py` | M4: `duplicate_bill`, `impossible_dates`, `total_mismatch`, `name_age_mismatch` |
| Rules Engine | `app/services/rules_engine.py` | M3 + M7-ready: YAML-driven deterministic adjudication |
| Clause Reasoner | `app/services/clause_reasoner.py` | M3: Cited policy reasoning (Gemini + deterministic fallback) |
| Claim Chat | `app/services/claim_chat.py` | Bonus: Grounded single-claim officer Q&A |
| Async Worker Pool | `app/queue_worker.py` | M2: Concurrent asyncio queue, exponential backoff, progress tracking |
| Officer Workbench | `app/static/index.html` | M5: Queue, doc viewer + bbox highlights, line breakdown, override, SOAP push, chat, SLA metrics, audit |
| Eval Harness | `eval/run_eval.py` | G1: Field F1, payable MAE/MAPE, decision accuracy, ₹ cost/claim, step latencies |
