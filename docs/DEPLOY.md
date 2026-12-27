# Deployment Guide — Starr Health Claims Copilot

## Pre-Deployment Checklist
- [x] `Dockerfile` binds dynamically to `${PORT:-8000}` and includes `/health` check
- [x] `render.yaml` Blueprint (Web + PostgreSQL) ready
- [x] `railway.json` & `Procfile` ready
- [x] `docker-compose.yml` (FastAPI + PostgreSQL 16) validated with `docker compose config --quiet`
- [x] `.gitignore` excludes `.env`, `data/*.db`, `data/starr_claims_v1.zip`, `data/dataset/`, and `eval/results/`
- [x] `EVAL_HOOK_ENABLED=true` exposes `POST /api/eval/claims` & `GET /api/eval/claims/{id}/status`
- [x] **Never commit `GEMINI_API_KEY`** — set it as a secret environment variable in your host dashboard

---

## Option 1: Push to a Public GitHub Repository (Required by Brief)

```bash
git status            # Confirm .env and data/ are NOT listed
git branch -M main
git remote add origin https://github.com/<your-username>/starr-health-claims-copilot.git
git push -u origin main
```

---

## Option 2: One-Click Cloud Deploy (Render / Railway)

### Render (uses `render.yaml`)
1. Go to **Render → New → Blueprint** and connect your GitHub repo.
2. When prompted, set `GEMINI_API_KEY` (secret). All other env vars (`EVAL_HOOK_ENABLED=true`, `SOAP_*`, `DATABASE_URL`) are pre-wired in `render.yaml`.
3. Render builds `Dockerfile`, runs Postgres, and exposes `https://<your-service>.onrender.com`.
4. Verify:
   ```bash
   curl https://<your-service>.onrender.com/health
   ```

### Railway (uses `railway.json`)
1. Create a new project from your GitHub repo + add a **PostgreSQL** plugin.
2. Set env vars:
   ```env
   EVAL_HOOK_ENABLED=true
   OCR_PROVIDER=auto
   USE_LOCAL_OCR_FALLBACK=true
   GEMINI_MODEL=gemini-2.5-flash
   GEMINI_API_KEY=<your_key>
   SOAP_ENABLED=true
   SOAP_ENDPOINT_URL=https://d1zpa9eaxy19y4.cloudfront.net/core
   SOAP_USERNAME=sandbox
   SOAP_PASSWORD=starr-sandbox
   ```
   (`DATABASE_URL` is auto-injected by Railway Postgres; `app/database.py` normalizes `postgres://` automatically.)

---

## Option 3: On-Prem / India VPC (Docker Compose — AWS `ap-south-1` Mumbai)

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY (or set OCR_PROVIDER=local for strict air-gapped mode)
docker compose up --build -d
docker compose ps
curl http://localhost:8000/health
```

For production IRDAI / DPDP Act 2023 data residency:
- Host EC2/EKS/ECS in **`ap-south-1` (Mumbai)** with encrypted EBS/RDS Postgres.
- Either run `OCR_PROVIDER=local` (100% air-gapped RapidOCR/ONNX) or route Gemini calls through Vertex AI **`asia-south1` (Mumbai)** with zero-data-retention terms.

---

## Post-Deploy Verification (Eval Hook)

```bash
# 1. Health check
curl https://<your-url>/health

# 2. Submit test claim
curl -X POST https://<your-url>/api/eval/claims \
  -H "Content-Type: application/json" \
  -d '{"claim_id":"SMOKE-01","policy_number":"STH2400074","files":["<pdf_url>"],"network":true}'

# 3. Poll returned status_url -> {"status": "ready", "result": {"decision": ..., "payable_amount": ..., "claim_type": ..., "fields": ..., "fraud_flags": ...}}
```
