"""FastAPI entrypoint."""
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import OperationalError

from app.api import (
    assets,
    chat,
    evidence,
    findings,
    frames,
    inspections,
    metrics,
    reports,
    telemetry,
    voice,
)
from app.api.health import router as health_router
from app.config import Settings
from app.db.session import get_session_factory
from app.ingestion import pipeline
from app.ingestion.registry import register_all

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    try:
        pipeline.recover_interrupted(get_session_factory())
    except Exception as exc:  # the API still starts; /health reports the database
        log.warning("could not check for interrupted files: %s", type(exc).__name__)
    yield
    await voice.close_all()  # hang up any live voice calls on shutdown


app = FastAPI(title="Inspectra AI", version="0.1.0", lifespan=lifespan)
# Settings() directly, not get_settings(): importing the app must not fill that cache.
_origins = [o.strip() for o in Settings().cors_origins.split(",")]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["*"],
                   allow_headers=["*"])
app.include_router(health_router)


@app.exception_handler(OperationalError)
async def database_unavailable(_: Request, exc: OperationalError) -> JSONResponse:
    log.error("database unavailable: %s", type(exc.orig).__name__)
    return JSONResponse({"detail": "The database is unavailable. Please try again shortly."}, 503)


v1 = APIRouter(prefix="/api/v1")
v1.include_router(health_router)
v1.include_router(assets.router)
v1.include_router(inspections.router)
v1.include_router(evidence.router)
v1.include_router(telemetry.router)
v1.include_router(chat.router)
v1.include_router(findings.router)
v1.include_router(reports.router)
v1.include_router(metrics.router)
v1.include_router(frames.router)
v1.include_router(voice.router)
app.include_router(v1)

register_all()
