from __future__ import annotations

import logging
import random
import threading
import time
from typing import Any, Dict, Optional
from xml.sax.saxutils import escape as xml_escape

import httpx
from defusedxml import ElementTree as DET

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class SoapFaultError(Exception):
    def __init__(self, code: str, message: str, raw_xml: str = ""):
        self.code = code
        self.message = message
        self.raw_xml = raw_xml
        super().__init__(f"SOAP Fault [{code}]: {message}")


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    if ":" in tag:
        return tag.split(":", 1)[1]
    return tag


def _xml_to_dict(elem) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for child in elem:
        key = _local_name(child.tag)
        if len(child) > 0:
            out[key] = _xml_to_dict(child)
        else:
            out[key] = (child.text or "").strip()
    return out


class StarrSoapClient:
    """Thread-safe SOAP 1.1 client for Starr Health Core legacy service.

    Handles:
    - Proactive session refresh (before 5 min / 25 call limit)
    - Reactive re-login on SESSION_EXPIRED fault
    - Retries with exponential backoff + jitter on SYSTEM_BUSY / network faults
    - Idempotent SubmitClaimDecision via RequestId
    - XXE-safe XML parsing using defusedxml
    """

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._lock = threading.Lock()
        self._session_token: Optional[str] = None
        self._session_started_at: float = 0.0
        self._session_calls: int = 0
        self._client = httpx.Client(timeout=self.settings.SOAP_TIMEOUT_SECONDS)

    def close(self) -> None:
        self._client.close()

    def _build_envelope(self, operation: str, params: Dict[str, Any]) -> str:
        ns = self.settings.SOAP_NAMESPACE
        inner = []
        for k, v in params.items():
            if v is None:
                continue
            inner.append(f"<v1:{k}>{xml_escape(str(v))}</v1:{k}>")
        body_inner = "".join(inner)
        return (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<soapenv:Envelope xmlns:soapenv="http://schemas.xmlsoap.org/soap/envelope/" '
            f'xmlns:v1="{ns}">'
            "<soapenv:Header/>"
            f"<soapenv:Body><v1:{operation}>{body_inner}</v1:{operation}></soapenv:Body>"
            "</soapenv:Envelope>"
        )

    def _parse_response(self, xml_text: str) -> Dict[str, Any]:
        root = DET.fromstring(xml_text)
        body = None
        for child in root:
            if _local_name(child.tag).lower() == "body":
                body = child
                break
        if body is None or len(body) == 0:
            return {}

        payload_elem = body[0]
        if _local_name(payload_elem.tag).lower() == "fault":
            fault_dict = _xml_to_dict(payload_elem)
            code = str(fault_dict.get("faultcode") or fault_dict.get("Code") or "SOAP_FAULT")
            msg = str(fault_dict.get("faultstring") or fault_dict.get("Reason") or xml_text[:300])
            # Normalize fault codes embedded in faultstring too (handles spaces & friendly messages)
            combined = f"{code} {msg}".upper()
            if "SESSION_EXPIRED" in combined or "SESSION EXPIRED" in combined or "INVALID SESSION" in combined:
                code = "SESSION_EXPIRED"
            elif "SYSTEM_BUSY" in combined or "SYSTEM BUSY" in combined or "BUSY" in combined or "RETRY LATER" in combined:
                code = "SYSTEM_BUSY"
            elif "POLICY_NOT_FOUND" in combined or "POLICY NOT FOUND" in combined:
                code = "POLICY_NOT_FOUND"
            elif "INVALID_REQUEST" in combined or "INVALID REQUEST" in combined:
                code = "INVALID_REQUEST"
            raise SoapFaultError(code=code, message=msg, raw_xml=xml_text)

        return _xml_to_dict(payload_elem)

    def _raw_post(self, operation: str, params: Dict[str, Any]) -> tuple[Dict[str, Any], float]:
        envelope = self._build_envelope(operation, params)
        headers = {
            "Content-Type": "text/xml; charset=utf-8",
            "SOAPAction": f'"{self.settings.SOAP_NAMESPACE}/{operation}"',
        }
        t0 = time.perf_counter()
        resp = self._client.post(
            self.settings.SOAP_ENDPOINT_URL,
            content=envelope.encode("utf-8"),
            headers=headers,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        if resp.status_code >= 500:
            # Server may still return a valid SOAP Fault XML
            if "<" in resp.text and "Fault" in resp.text:
                self._parse_response(resp.text)
            raise SoapFaultError("SYSTEM_BUSY", f"HTTP {resp.status_code}: {resp.text[:200]}")
        if resp.status_code >= 400:
            if "<" in resp.text and "Fault" in resp.text:
                self._parse_response(resp.text)
            raise SoapFaultError("INVALID_REQUEST", f"HTTP {resp.status_code}: {resp.text[:200]}")
        parsed = self._parse_response(resp.text)
        return parsed, latency_ms

    def _session_needs_refresh(self) -> bool:
        if not self._session_token:
            return True
        age = time.monotonic() - self._session_started_at
        if age >= self.settings.SOAP_SESSION_MAX_AGE_SECONDS:
            return True
        if self._session_calls >= self.settings.SOAP_SESSION_MAX_CALLS:
            return True
        return False

    def login(self, force: bool = False) -> str:
        with self._lock:
            if not force and not self._session_needs_refresh():
                return self._session_token  # type: ignore[return-value]

            last_err: Optional[Exception] = None
            for attempt in range(1, self.settings.SOAP_MAX_RETRIES + 1):
                try:
                    data, latency_ms = self._raw_post(
                        "Login",
                        {
                            "Username": self.settings.SOAP_USERNAME,
                            "Password": self.settings.SOAP_PASSWORD,
                        },
                    )
                    token = data.get("SessionToken") or data.get("sessionToken")
                    if not token:
                        raise SoapFaultError("INVALID_RESPONSE", f"No SessionToken in {data}")
                    self._session_token = str(token)
                    self._session_started_at = time.monotonic()
                    self._session_calls = 0
                    logger.info("SOAP Login succeeded in %.1f ms", latency_ms)
                    return self._session_token
                except SoapFaultError as exc:
                    last_err = exc
                    if exc.code == "SYSTEM_BUSY" and attempt < self.settings.SOAP_MAX_RETRIES:
                        sleep_s = (0.8 * (2 ** (attempt - 1))) + random.uniform(0.05, 0.35)
                        logger.warning("SOAP Login SYSTEM_BUSY (attempt %d), retrying in %.2fs", attempt, sleep_s)
                        time.sleep(sleep_s)
                        continue
                    raise
                except (httpx.RequestError, httpx.TimeoutException) as exc:
                    last_err = exc
                    if attempt < self.settings.SOAP_MAX_RETRIES:
                        sleep_s = (0.8 * (2 ** (attempt - 1))) + random.uniform(0.05, 0.35)
                        logger.warning("SOAP Login network error (attempt %d): %s", attempt, exc)
                        time.sleep(sleep_s)
                        continue
                    raise
            raise SoapFaultError("SYSTEM_BUSY", f"Login exhausted retries: {last_err}")

    def _call_with_session(self, operation: str, params: Dict[str, Any]) -> tuple[Dict[str, Any], float]:
        total_ms = 0.0
        relogged = False
        for attempt in range(1, self.settings.SOAP_MAX_RETRIES + 1):
            token = self.login(force=False)
            payload = {"SessionToken": token, **params}
            try:
                with self._lock:
                    self._session_calls += 1
                data, ms = self._raw_post(operation, payload)
                total_ms += ms
                return data, round(total_ms, 1)
            except SoapFaultError as exc:
                if exc.code == "SESSION_EXPIRED" and not relogged:
                    logger.info("SOAP session expired on %s; re-logging in", operation)
                    relogged = True
                    self.login(force=True)
                    continue
                if exc.code == "SYSTEM_BUSY" and attempt < self.settings.SOAP_MAX_RETRIES:
                    sleep_s = (0.8 * (2 ** (attempt - 1))) + random.uniform(0.05, 0.4)
                    logger.warning("SOAP %s SYSTEM_BUSY (attempt %d), retry in %.2fs", operation, attempt, sleep_s)
                    time.sleep(sleep_s)
                    continue
                raise
            except (httpx.RequestError, httpx.TimeoutException) as exc:
                if attempt < self.settings.SOAP_MAX_RETRIES:
                    sleep_s = (0.8 * (2 ** (attempt - 1))) + random.uniform(0.05, 0.4)
                    logger.warning("SOAP %s network error (attempt %d): %s", operation, attempt, exc)
                    time.sleep(sleep_s)
                    continue
                raise SoapFaultError("NETWORK_ERROR", str(exc)) from exc
        raise SoapFaultError("SYSTEM_BUSY", f"{operation} exhausted retries")

    def get_policy(self, policy_number: str) -> tuple[Dict[str, Any], float]:
        data, ms = self._call_with_session("GetPolicy", {"PolicyNumber": policy_number})
        policy = data.get("Policy", data)
        if not isinstance(policy, dict):
            policy = data
        normalized = {
            "policy_number": policy.get("PolicyNumber") or policy_number,
            "plan": policy.get("Plan"),
            "member_name": policy.get("MemberName"),
            "age": _safe_int(policy.get("Age")),
            "gender": policy.get("Gender"),
            "dob": policy.get("DateOfBirth"),
            "sum_insured": _safe_float(policy.get("SumInsured")),
            "first_policy_start_date": policy.get("FirstPolicyStartDate"),
            "raw": policy,
        }
        return normalized, ms

    def submit_claim_decision(
        self,
        claim_id: str,
        decision: str,
        payable_amount: float,
        remarks: str,
        request_id: str,
    ) -> tuple[Dict[str, Any], float]:
        normalized_decision = decision.strip().upper()
        if normalized_decision not in {"APPROVE", "PARTIAL", "REJECT", "QUERY"}:
            raise ValueError(f"Unsupported SOAP decision: {decision}")

        data, ms = self._call_with_session(
            "SubmitClaimDecision",
            {
                "ClaimId": claim_id,
                "Decision": normalized_decision,
                "PayableAmount": round(float(payable_amount), 2),
                "Remarks": (remarks or "Adjudicated by Starr Claims Copilot")[:500],
                "RequestId": request_id,
            },
        )
        return {
            "reference_number": data.get("ReferenceNumber"),
            "status": data.get("Status") or "SUBMITTED",
            "raw": data,
        }, ms

    def get_claim_status(self, claim_id: str) -> tuple[Dict[str, Any], float]:
        data, ms = self._call_with_session("GetClaimStatus", {"ClaimId": claim_id})
        return {
            "status": data.get("Status"),
            "reference_number": data.get("ReferenceNumber"),
            "payable_amount": _safe_float(data.get("PayableAmount")),
            "raw": data,
        }, ms


def _safe_int(val: Any) -> Optional[int]:
    try:
        return int(float(str(val).strip())) if val not in (None, "") else None
    except ValueError:
        return None


def _safe_float(val: Any) -> Optional[float]:
    try:
        return float(str(val).replace(",", "").strip()) if val not in (None, "") else None
    except ValueError:
        return None


_singleton_client: Optional[StarrSoapClient] = None
_singleton_lock = threading.Lock()


def get_soap_client() -> StarrSoapClient:
    global _singleton_client
    with _singleton_lock:
        if _singleton_client is None:
            _singleton_client = StarrSoapClient()
        return _singleton_client
