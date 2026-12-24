"""Health endpoint: the API is up, and whether its database and intent model are usable."""
import logging

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db.session import get_session
from app.services import providers

log = logging.getLogger(__name__)
router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: str  # "ok" | "degraded"
    checks: dict[str, bool]


def _database(db: Session) -> bool:
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:
        log.warning("health: database unavailable: %s", type(exc).__name__)
        return False
    return True


def _intent_model() -> bool:
    try:
        providers.get_intent_classifier()
    except Exception as exc:
        log.warning("health: intent model unavailable: %s", type(exc).__name__)
        return False
    return True


@router.get("/health", response_model=HealthResponse)
def health(response: Response, db: Session = Depends(get_session)) -> HealthResponse:
    checks = {"api": True, "database": _database(db), "intent_model": _intent_model()}
    if not all(checks.values()):
        response.status_code = 503  # so container health checks see the failure
    return HealthResponse(status="ok" if all(checks.values()) else "degraded", checks=checks)
