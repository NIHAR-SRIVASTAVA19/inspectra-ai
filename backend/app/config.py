"""Application settings, loaded from environment / .env."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://inspectra:inspectra@localhost:5433/inspectra"
    storage_root: str = "./storage"
    chroma_path: str = "./chroma"
    gemini_api_key: str = ""
    gemini_llm_model: str = "gemini-3.5-flash-lite"
    gemini_embed_model: str = "gemini-embedding-2"
    groq_api_key: str = ""
    langfuse_host: str = ""
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    inspector_name: str = "Demo Inspector"
    max_upload_mb: int = 500
    stt_provider: str = "groq"  # "groq" | "fake"
    vlm_provider: str = "gemini"  # "gemini" | "fake"
    # --- voice ---
    ser_enabled: bool = True
    ser_model_path: str = "models/ser"
    ser_min_confidence: float = 0.5  # below this the emotion is shown as "uncertain", no hint
    tts_provider: str = "piper"  # "piper" | "fake"
    piper_model_path: str = "models/piper/en_US-lessac-medium.onnx"
    voice_silence_ms: int = 800  # silence that ends a spoken turn
    voice_min_speech_ms: int = 300  # less speech than this = empty audio
    voice_max_turn_s: float = 30.0
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"
    # A loose floor that only drops clearly irrelevant chunks. Measured on real Gemini
    # embeddings, answerable and unanswerable questions overlap (unanswerable top-1 up to
    # 0.73, answerable down to 0.75), so similarity alone cannot refuse: the LLM's
    # insufficient_evidence answer and the citation checks are the real refusal mechanism.
    retrieval_min_score: float = 0.68
    llm_max_rpm: int = 12
    vlm_max_rpm: int = 12  # free tier allows 15 requests/min; stay under it
    groq_stt_model: str = "whisper-large-v3-turbo"
    frame_interval_s: float = 2.0
    max_frames_per_video: int = 60
    # --- PDF reading ---
    pdf_ocr_enabled: bool = True  # scanned pages are read by local OCR
    pdf_describe_figures: bool = True  # charts/images are described by the vision model
    pdf_max_pages: int = 200
    pdf_max_ocr_pages: int = 40
    pdf_max_figures: int = 20
    embedding_provider: str = "gemini"  # "gemini" | "fake" (fake: tests / offline dev only)


@lru_cache
def get_settings() -> Settings:
    return Settings()
