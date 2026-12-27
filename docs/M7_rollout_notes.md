# M7 Rollout Notes — Zero-Downtime Upgrade for In-Flight Claims

How Rules **v2.0** (day-care waiver + non-network 15% co-pay, effective `2027-01-01`) was rolled out without breaking claims already queued, processing, or awaiting officer sign-off:

1. **Date-versioned rules instead of destructive replacement**:  
   `config/policy_rules.yaml` retains both `rule_versions.v1` (`effective_to: 2026-12-31`) and `rule_versions.v2` (`effective_from: 2027-01-01`). Every queued 2026 claim automatically executes under **v1.0.0** even after deploying v2.0.0 code — zero retroactive drift!
2. **Additive, backward-compatible DB migration**:  
   `init_db()` adds `claims.rules_version VARCHAR(16) NOT NULL DEFAULT '1.0.0'` automatically if missing. No column was renamed or dropped, so existing records, audit trails, and officer overrides remain intact.
3. **Immutable audit stamping**:  
   Every automated adjudication and manual re-adjudication logs `rules_version`, `claim_type`, and `network` in `audit_logs` and `claims.rule_breakdown`, so auditors can always reproduce exactly which rule version produced a rupee figure.
4. **Safe handling of unknown `network` status**:  
   `claims.network` is nullable (`true` / `false` / `null`). Claims already queued without a network flag default safely to no penalty until an officer confirms network status in the Workbench and clicks **Re-Adjudicate Rules** (`POST /api/claims/{id}/re-adjudicate`), which recalculates deterministically in milliseconds *without* re-running OCR.
5. **Backward-compatible Eval Hook**:  
   The only addition to `GET /api/eval/claims/{id}/status` is `"claim_type": "inpatient" | "daycare"` inside `result`; all existing keys and types stay identical.
6. **Verification Gate**:  
   - Zero regression on existing 20-claim gold set (all pre-2027 dates stay on v1.0).
   - `20/20` unit & contract tests pass (`tests/test_m7_rules.py` specifically guards `2026-12-31` vs `2027-01-01`).
   - `7/7` (`100%`) on new M7 evaluation cases (`eval/run_m7_eval.py`).
