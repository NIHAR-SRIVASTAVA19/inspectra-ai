"""FastAPI entrypoint."""
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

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
from app.ingestion.registry import register_all


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    yield
    await voice.close_all()  # hang up any live voice calls on shutdown


app = FastAPI(title="Inspectra AI", version="0.1.0", lifespan=lifespan)
# Settings() directly, not get_settings(): importing the app must not fill that cache.
_origins = [o.strip() for o in Settings().cors_origins.split(",")]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["*"],
                   allow_headers=["*"])
app.include_router(health_router)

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
