from fastapi.testclient import TestClient

from app.main import app


def test_eval_hook_contract_and_health():
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["eval_hook_enabled"] is True

        # Exact POST /api/eval/claims contract returns {"status_url": ...}
        sub = client.post(
            "/api/eval/claims",
            json={
                "claim_id": "CLM-TEST-CONTRACT",
                "policy_number": "STH2400074",
                "files": [],
                "network": True,
            },
        )
        assert sub.status_code == 200
        body = sub.json()
        assert "status_url" in body
        assert body["status_url"].startswith("/api/eval/claims/")

        st = client.get(body["status_url"])
        assert st.status_code == 200
        assert st.json()["status"] in {"queued", "processing", "ready", "failed"}
