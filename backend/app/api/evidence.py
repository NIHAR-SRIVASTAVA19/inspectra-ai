from uuid import UUID

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Response,
    UploadFile,
)
from sqlalchemy.orm import Session, sessionmaker

from app.db.session import get_session, get_session_factory
from app.ingestion import pipeline
from app.repositories import evidence as repo
from app.repositories import inspections as inspection_repo
from app.schemas.evidence import DocumentRole, EvidenceOut
from app.services import evidence as service
from app.storage.file_store import FileStore, FileTooLargeError

router = APIRouter(tags=["evidence"])


def get_file_store() -> FileStore:
    return service.get_store()


@router.post("/inspections/{inspection_id}/evidence", response_model=EvidenceOut,
             status_code=201)
def upload_evidence(
    inspection_id: UUID,
    response: Response,
    file: UploadFile = File(...),
    document_role: DocumentRole | None = Form(None),
    db: Session = Depends(get_session),
    store: FileStore = Depends(get_file_store),
) -> EvidenceOut:
    """Upload only stores the file; call POST /evidence/{id}/process to ingest it.

    PDFs need `document_role` (manual | historical_report). Re-uploading identical content
    returns the existing record with 200.
    """
    inspection = inspection_repo.get(db, inspection_id)
    if inspection is None:
        raise HTTPException(404, "Inspection not found")
    try:
        evidence, created = service.upload_evidence(
            db, inspection, file.filename or "upload", file.content_type, file.file, store,
            document_role,
        )
    except service.UnsupportedFileTypeError as exc:
        raise HTTPException(415, str(exc)) from exc
    except (service.InvalidDocumentRoleError, service.EmptyFileError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except service.InspectionNotActiveError as exc:
        raise HTTPException(409, str(exc)) from exc
    except FileTooLargeError as exc:
        raise HTTPException(413, str(exc)) from exc
    if not created:
        response.status_code = 200
    return EvidenceOut.model_validate(evidence)


@router.get("/inspections/{inspection_id}/evidence", response_model=list[EvidenceOut])
def list_evidence(inspection_id: UUID, db: Session = Depends(get_session)) -> list[EvidenceOut]:
    if inspection_repo.get(db, inspection_id) is None:
        raise HTTPException(404, "Inspection not found")
    return [EvidenceOut.model_validate(e) for e in repo.list_for_inspection(db, inspection_id)]


def _start(
    evidence_id: UUID,
    background: BackgroundTasks,
    db: Session,
    factory: sessionmaker[Session],
    *,
    retry: bool,
) -> EvidenceOut:
    evidence = repo.get(db, evidence_id)
    if evidence is None:
        raise HTTPException(404, "Evidence not found")
    try:
        pipeline.mark_processing(db, evidence, retry=retry)
    except pipeline.ProcessingStateError as exc:
        raise HTTPException(409, str(exc)) from exc
    background.add_task(pipeline.run, factory, evidence.id)
    return EvidenceOut.model_validate(evidence)


@router.post("/evidence/{evidence_id}/process", response_model=EvidenceOut, status_code=202)
def process_evidence(
    evidence_id: UUID,
    background: BackgroundTasks,
    db: Session = Depends(get_session),
    factory: sessionmaker[Session] = Depends(get_session_factory),
) -> EvidenceOut:
    return _start(evidence_id, background, db, factory, retry=False)


@router.post("/evidence/{evidence_id}/retry", response_model=EvidenceOut, status_code=202)
def retry_evidence(
    evidence_id: UUID,
    background: BackgroundTasks,
    db: Session = Depends(get_session),
    factory: sessionmaker[Session] = Depends(get_session_factory),
) -> EvidenceOut:
    return _start(evidence_id, background, db, factory, retry=True)
