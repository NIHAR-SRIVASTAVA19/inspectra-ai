"""Process-wide singletons for external/heavy components. Tests monkeypatch these."""
import threading
from functools import lru_cache

from app.config import get_settings
from app.ingestion.ocr import OcrEngine, RapidOcrEngine
from app.observability.tracing import Tracer, build_tracer
from app.retrieval.chroma_store import VectorStore
from app.services.embedding_service import EmbeddingService, build_embedding_service
from app.services.llm_service import GeminiLLM, LLMService
from app.services.ser_service import EmotionRecognizer, Wav2Vec2Emotion
from app.services.stt_service import FakeSpeechToText, GroqSpeechToText, SpeechToText
from app.services.tts_service import FakeTts, PiperTts, TextToSpeech
from app.services.vlm_service import FakeVision, GeminiVision, VisionService
from ml.inference import IntentClassifier, get_classifier


@lru_cache
def get_embedding_service() -> EmbeddingService:
    return build_embedding_service(get_settings())


_vector_lock = threading.Lock()
_vector_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    """One shared store. Created under a lock: files are processed in parallel background tasks,
    and two threads opening a fresh Chroma folder at once fail with 'Could not connect to
    tenant' (lru_cache does not stop two first calls from running together)."""
    global _vector_store  # noqa: PLW0603
    if _vector_store is None:
        with _vector_lock:
            if _vector_store is None:
                _vector_store = VectorStore.persistent(get_settings().chroma_path)
    return _vector_store


@lru_cache
def get_stt_service() -> SpeechToText:
    s = get_settings()
    if s.stt_provider == "fake":
        return FakeSpeechToText()
    return GroqSpeechToText(s.groq_api_key, s.groq_stt_model)


@lru_cache
def get_vlm_service() -> VisionService:
    s = get_settings()
    if s.vlm_provider == "fake":
        return FakeVision()
    return GeminiVision(s.gemini_api_key, s.gemini_llm_model, max_rpm=s.vlm_max_rpm)


@lru_cache
def get_llm_service() -> LLMService:
    s = get_settings()
    return GeminiLLM(s.gemini_api_key, s.gemini_llm_model, max_rpm=s.llm_max_rpm)


def get_intent_classifier() -> IntentClassifier:
    return get_classifier()


@lru_cache
def get_emotion_service() -> EmotionRecognizer | None:
    s = get_settings()
    if not s.ser_enabled:
        return None
    return Wav2Vec2Emotion(s.ser_model_path, s.ser_min_confidence)


@lru_cache
def get_tts_service() -> TextToSpeech:
    s = get_settings()
    return FakeTts() if s.tts_provider == "fake" else PiperTts(s.piper_model_path)


@lru_cache
def get_tracer() -> Tracer:
    s = get_settings()
    return build_tracer(s.langfuse_host, s.langfuse_public_key, s.langfuse_secret_key,
                        [s.inspector_name])


@lru_cache
def get_ocr_engine() -> OcrEngine:
    return RapidOcrEngine()
