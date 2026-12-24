"""Integration fixtures: real PostgreSQL (docker compose `db`), schema built via Alembic."""
import os
import shutil
import tempfile
from collections.abc import Iterator

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.api.evidence import get_file_store
from app.config import get_settings
from app.db.session import get_session, get_session_factory
from app.main import app
from app.observability.tracing import Tracer
from app.retrieval.chroma_store import VectorStore
from app.services import retry
from app.services.embedding_service import FakeEmbeddingService
from app.services.llm_service import FakeLLM
from app.services.stt_service import FakeSpeechToText
from app.services.vlm_service import FakeVision
from app.storage.file_store import FileStore
from ml import train_intent
from ml.artifact import ModelMismatchError
from ml.inference import IntentClassifier

TEST_DB_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://inspectra:inspectra@localhost:5433/inspectra_test"
)
ADMIN_URL = TEST_DB_URL.rsplit("/", 1)[0] + "/postgres"


@pytest.fixture(scope="session")
def engine():  # type: ignore[no-untyped-def]
    admin = create_engine(ADMIN_URL, isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.execute(text("DROP DATABASE IF EXISTS inspectra_test WITH (FORCE)"))
        c.execute(text("CREATE DATABASE inspectra_test"))
    os.environ["DATABASE_URL"] = TEST_DB_URL
    get_settings.cache_clear()  # a test that ran earlier may have cached the .env database
    cfg = Config("alembic.ini")
    command.upgrade(cfg, "head")
    eng = create_engine(TEST_DB_URL)
    yield eng
    eng.dispose()


@pytest.fixture(scope="session", autouse=True)
def _intent_model_artifact() -> None:
    """The model file is not committed; train it once so a fresh clone can run the tests."""
    try:
        IntentClassifier.load()
    except (OSError, ModelMismatchError):
        train_intent.main()


@pytest.fixture(autouse=True)
def _fresh_circuit_breakers() -> Iterator[None]:
    """Breakers are process-wide; a test that trips one must not affect the next."""
    retry._BREAKERS.clear()
    yield
    retry._BREAKERS.clear()


@pytest.fixture()
def client(engine, monkeypatch) -> Iterator[TestClient]:  # type: ignore[no-untyped-def]
    # short root: avoids the Windows 260-char path limit with nested UUID folders
    storage_root = tempfile.mkdtemp(prefix="insp_")
    factory = sessionmaker(bind=engine, expire_on_commit=False)

    def override() -> Iterator[object]:
        with factory() as s:
            yield s

    app.dependency_overrides[get_session] = override
    app.dependency_overrides[get_session_factory] = lambda: factory
    app.dependency_overrides[get_file_store] = lambda: FileStore(storage_root)
    monkeypatch.setattr("app.services.evidence.get_store", lambda: FileStore(storage_root))
    vectors = VectorStore.persistent(os.path.join(storage_root, "chroma"))
    monkeypatch.setattr("app.services.providers.get_embedding_service",
                        lambda: FakeEmbeddingService())
    monkeypatch.setattr("app.services.providers.get_vector_store", lambda: vectors)
    monkeypatch.setattr("app.services.providers.get_stt_service", lambda: FakeSpeechToText())
    # never send traces from tests, even when .env holds Langfuse keys (tracing tests opt in)
    monkeypatch.setattr("app.services.providers.get_tracer", lambda: Tracer())
    monkeypatch.setattr("app.services.providers.get_vlm_service", lambda: FakeVision())
    # default LLM has no scripted replies -> behaves like an outage unless a test sets one
    monkeypatch.setattr("app.services.providers.get_llm_service", lambda: FakeLLM())
    # the fake embedder's scores are not comparable to Gemini's, so no relevance cut-off here
    monkeypatch.setattr("app.services.workflow_deps.get_settings",
                        lambda: get_settings().model_copy(update={"retrieval_min_score": 0.0}))
    with engine.begin() as c:
        c.execute(text(
            "TRUNCATE report_evidence, reports, finding_evidence, findings, "
            "workflow_executions, message_evidence, messages, conversations, "
            "video_frames, transcript_chunks, document_chunks, "
            "telemetry_analysis_results, telemetry_readings, evidence_files, "
            "inspections, assets CASCADE"))
    yield TestClient(app)
    app.dependency_overrides.clear()
    shutil.rmtree(storage_root, ignore_errors=True)
