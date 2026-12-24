from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.observability.tracing import Tracer
from app.retrieval.chroma_store import VectorStore
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.vlm_service import VisionService
from app.storage.file_store import FileStore
from ml.inference import IntentClassifier


@dataclass
class WorkflowDeps:
    """Everything the nodes need, passed explicitly so tests can swap any part."""

    db: Session
    classifier: IntentClassifier
    embedder: EmbeddingService
    vectors: VectorStore
    vlm: VisionService
    llm: LLMService
    store: FileStore
    min_score: float  # retrieval relevance cut-off (set from the real eval, see config)
    k: int = 4
    tracer: Tracer = field(default_factory=Tracer)  # no-op unless Langfuse is configured
