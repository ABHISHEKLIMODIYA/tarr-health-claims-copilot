from unittest.mock import MagicMock

import httpx

from app.config import Settings
from app.services.soap_client import StarrSoapClient


def _xml_login(token: str) -> str:
    return f"""<?xml version="1.0" encoding="utf-8"?>
    <soapenv:Envelope xmlns:soapenv="http://schemas.xmlsoap.org/soap/envelope/">
      <soapenv:Body>
        <LoginResponse xmlns="http://starrhealth.example/core/v1">
          <SessionToken>{token}</SessionToken>
        </LoginResponse>
      </soapenv:Body>
    </soapenv:Envelope>"""


def _xml_fault(code: str, msg: str) -> str:
    return f"""<?xml version="1.0" encoding="utf-8"?>
    <soapenv:Envelope xmlns:soapenv="http://schemas.xmlsoap.org/soap/envelope/">
      <soapenv:Body>
        <soapenv:Fault>
          <faultcode>{code}</faultcode>
          <faultstring>{msg}</faultstring>
        </soapenv:Fault>
      </soapenv:Body>
    </soapenv:Envelope>"""


def _xml_submit(ref: str, status: str) -> str:
    return f"""<?xml version="1.0" encoding="utf-8"?>
    <soapenv:Envelope xmlns:soapenv="http://schemas.xmlsoap.org/soap/envelope/">
      <soapenv:Body>
        <SubmitClaimDecisionResponse xmlns="http://starrhealth.example/core/v1">
          <ReferenceNumber>{ref}</ReferenceNumber>
          <Status>{status}</Status>
        </SubmitClaimDecisionResponse>
      </soapenv:Body>
    </soapenv:Envelope>"""


def test_session_expired_triggers_relogin_and_system_busy_retries():
    settings = Settings(SOAP_MAX_RETRIES=3, SOAP_SESSION_MAX_CALLS=25)
    client = StarrSoapClient(settings=settings)
    responses = [
        httpx.Response(200, text=_xml_login("tok-1")),
        httpx.Response(500, text=_xml_fault("SESSION_EXPIRED", "SESSION_EXPIRED: token expired")),
        httpx.Response(200, text=_xml_login("tok-2")),
        httpx.Response(503, text=_xml_fault("SYSTEM_BUSY", "SYSTEM_BUSY: try again")),
        httpx.Response(200, text=_xml_submit("REF-999", "RECORDED")),
    ]
    mock_post = MagicMock(side_effect=responses)
    client._client.post = mock_post  # type: ignore[method-assign]

    res, _ms = client.submit_claim_decision("CLM001", "APPROVE", 51300, "ok", "req-abc")
    assert res["reference_number"] == "REF-999"
    assert res["status"] == "RECORDED"
    assert mock_post.call_count == 5
    # Verify idempotency RequestId was sent on SubmitClaimDecision envelope
    sent_body = mock_post.call_args.kwargs["content"].decode("utf-8")
    assert "<v1:RequestId>req-abc</v1:RequestId>" in sent_body
