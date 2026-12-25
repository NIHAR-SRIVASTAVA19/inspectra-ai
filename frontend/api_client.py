"""Thin HTTP client for the backend API. The UI never touches the database or files directly."""
import os
from typing import Any

import httpx

BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000/api/v1")
TIMEOUT = 180.0  # chat and report generation call LLMs on a free tier

_client: httpx.Client | None = None


class ApiError(Exception):
    """A readable error from the API (status code + message)."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def use_client(client: httpx.Client) -> None:
    """Tests inject a client that talks to the app in-process."""
    global _client
    _client = client


def _http() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(base_url=BASE_URL, timeout=TIMEOUT)
    return _client


def _detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:300] or f"HTTP {response.status_code}"
    detail = body.get("detail", body) if isinstance(body, dict) else body
    if isinstance(detail, dict):
        issues = detail.get("issues") or []
        extra = "; ".join(i.get("message", "") for i in issues if i.get("severity") == "error")
        return f"{detail.get('message', 'Request failed')}" + (f": {extra}" if extra else "")
    if isinstance(detail, list):  # FastAPI validation errors
        return "; ".join(f"{'.'.join(map(str, e.get('loc', [])[1:]))}: {e.get('msg')}"
                         for e in detail)
    return str(detail)


def request(method: str, path: str, **kwargs: Any) -> Any:
    try:
        response = _http().request(method, path, **kwargs)
    except httpx.HTTPError as exc:
        raise ApiError(0, f"Can't reach the API ({type(exc).__name__}). Is it running?") from exc
    if response.status_code >= 400:
        raise ApiError(response.status_code, _detail(response))
    return response.json() if response.content else None


def get_bytes(path: str) -> bytes:
    try:
        response = _http().get(path)
    except httpx.HTTPError as exc:
        raise ApiError(0, f"Can't reach the API ({type(exc).__name__}).") from exc
    if response.status_code >= 400:
        raise ApiError(response.status_code, _detail(response))
    return response.content


# --- assets / inspections -------------------------------------------------------------
def list_assets(q: str | None = None) -> list[dict[str, Any]]:
    return request("GET", "/assets", params={"q": q} if q else None)


def create_asset(data: dict[str, Any]) -> dict[str, Any]:
    return request("POST", "/assets", json=data)


def get_asset(asset_id: str) -> dict[str, Any]:
    return request("GET", f"/assets/{asset_id}")


def list_inspections(asset_id: str | None = None, status: str | None = None
                     ) -> list[dict[str, Any]]:
    params = {k: v for k, v in {"asset_id": asset_id, "status": status}.items() if v}
    return request("GET", "/inspections", params=params)


def create_inspection(data: dict[str, Any]) -> dict[str, Any]:
    return request("POST", "/inspections", json=data)


def get_inspection(inspection_id: str) -> dict[str, Any]:
    return request("GET", f"/inspections/{inspection_id}")


def set_inspection_status(inspection_id: str, status: str) -> dict[str, Any]:
    return request("PATCH", f"/inspections/{inspection_id}", json={"status": status})


# --- evidence / telemetry -------------------------------------------------------------
def list_evidence(inspection_id: str) -> list[dict[str, Any]]:
    return request("GET", f"/inspections/{inspection_id}/evidence")


def upload_evidence(inspection_id: str, name: str, data: bytes, mime: str,
                    document_role: str | None) -> dict[str, Any]:
    return request("POST", f"/inspections/{inspection_id}/evidence",
                   files={"file": (name, data, mime)},
                   data={"document_role": document_role} if document_role else None)


def process_evidence(evidence_id: str, retry: bool = False) -> dict[str, Any]:
    return request("POST", f"/evidence/{evidence_id}/{'retry' if retry else 'process'}")


def get_telemetry(inspection_id: str, limit: int = 5000) -> dict[str, Any]:
    return request("GET", f"/inspections/{inspection_id}/telemetry", params={"limit": limit})


# --- chat -----------------------------------------------------------------------------
def chat(inspection_id: str, text: str, conversation_id: str | None) -> dict[str, Any]:
    return request("POST", f"/inspections/{inspection_id}/chat",
                   json={"text": text, "conversation_id": conversation_id})


def start_conversation(inspection_id: str) -> dict[str, Any]:
    return request("POST", f"/inspections/{inspection_id}/conversations")


def list_conversations(inspection_id: str) -> list[dict[str, Any]]:
    return request("GET", f"/inspections/{inspection_id}/conversations")


def frame_image(frame_id: str) -> bytes:
    return get_bytes(f"/frames/{frame_id}/image")


# --- findings / reports / metrics -----------------------------------------------------
def list_findings(inspection_id: str) -> list[dict[str, Any]]:
    return request("GET", f"/inspections/{inspection_id}/findings")


def create_finding(inspection_id: str, data: dict[str, Any]) -> dict[str, Any]:
    return request("POST", f"/inspections/{inspection_id}/findings", json=data)


def suggest_findings(inspection_id: str) -> list[dict[str, Any]]:
    return request("POST", f"/inspections/{inspection_id}/findings/suggestions")


def review_finding(finding_id: str, data: dict[str, Any]) -> dict[str, Any]:
    return request("PATCH", f"/findings/{finding_id}", json=data)


def list_reports(inspection_id: str) -> list[dict[str, Any]]:
    return request("GET", f"/inspections/{inspection_id}/reports")


def get_report(report_id: str) -> dict[str, Any]:
    return request("GET", f"/reports/{report_id}")


def generate_report(inspection_id: str) -> dict[str, Any]:
    return request("POST", f"/inspections/{inspection_id}/reports/generate")


def approve_report(report_id: str) -> dict[str, Any]:
    return request("POST", f"/reports/{report_id}/approve")


def download_report(report_id: str) -> bytes:
    return get_bytes(f"/reports/{report_id}/download")


def evaluation() -> dict[str, Any]:
    return request("GET", "/metrics/evaluation")


def metrics(inspection_id: str | None = None) -> dict[str, Any]:
    return request("GET", "/metrics/summary",
                   params={"inspection_id": inspection_id} if inspection_id else None)
