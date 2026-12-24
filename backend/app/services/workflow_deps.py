"""Builds the workflow's dependencies from the configured providers (one place, reused by the
chat API, the voice session and report generation)."""
from sqlalchemy.orm import Session

from app.config import get_settings
from app.observability.traced_llm import TracedLLM
from app.observability.traced_models import TracedEmbeddings, TracedVision
from app.services import evidence as evidence_service
from app.services import providers
from app.workflow.deps import WorkflowDeps


def build_deps(db: Session) -> WorkflowDeps:
    return WorkflowDeps(
        db=db, classifier=providers.get_intent_classifier(),
        embedder=TracedEmbeddings(providers.get_embedding_service()),
        vectors=providers.get_vector_store(),
        vlm=TracedVision(providers.get_vlm_service()), llm=TracedLLM(providers.get_llm_service()),
        store=evidence_service.get_store(),
        min_score=get_settings().retrieval_min_score, tracer=providers.get_tracer())
