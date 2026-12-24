"""Registers all evidence processors with the pipeline."""
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import EvidenceFile
from app.ingestion import pipeline
from app.ingestion.document import ExtractionLimits
from app.services import documents as documents_service
from app.services import evidence as evidence_service
from app.services import providers
from app.services import telemetry as telemetry_service
from app.services import video as video_service


def _csv(db: Session, evidence: EvidenceFile) -> None:
    telemetry_service.process_csv(db, evidence, evidence_service.get_store())


def _document(db: Session, evidence: EvidenceFile) -> list[str]:
    s = get_settings()
    return documents_service.process_document(
        db, evidence, evidence_service.get_store(), providers.get_embedding_service(),
        providers.get_vector_store(),
        ocr=providers.get_ocr_engine() if s.pdf_ocr_enabled else None,
        describer=providers.get_vlm_service() if s.pdf_describe_figures else None,
        limits=ExtractionLimits(max_pages=s.pdf_max_pages, max_ocr_pages=s.pdf_max_ocr_pages,
                                max_figures=s.pdf_max_figures))


def _video(db: Session, evidence: EvidenceFile) -> None:
    video_service.process_video(
        db, evidence, evidence_service.get_store(), providers.get_stt_service(),
        providers.get_vlm_service(), providers.get_embedding_service(),
        providers.get_vector_store())


def register_all() -> None:
    pipeline.register("video", _video)
    pipeline.register("document", _document)
    pipeline.register("csv", _csv)
