from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.db.models import Report
from app.db.session import get_session
from app.repositories import inspections as inspection_repo
from app.repositories import reports as repo
from app.schemas.report import ReportOut, ReportSummaryOut
from app.services import evidence as evidence_service
from app.services import reports as service
from app.services.report_validator import ReportValidationError
from app.services.workflow_deps import build_deps

router = APIRouter(tags=["reports"])


def _get(db: Session, report_id: UUID) -> Report:
    report = repo.get(db, report_id)
    if report is None:
        raise HTTPException(404, "Report not found")
    return report


@router.post("/inspections/{inspection_id}/reports/generate", response_model=ReportOut,
             status_code=201)
def generate(inspection_id: UUID, db: Session = Depends(get_session)) -> Report:
    inspection = inspection_repo.get(db, inspection_id)
    if inspection is None:
        raise HTTPException(404, "Inspection not found")
    deps = build_deps(db)
    try:
        report = service.generate_report(db, inspection, deps.llm, deps.embedder, deps.vectors,
                                         deps.store)
    except service.ReportNotAllowedError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ReportValidationError as exc:
        db.rollback()
        raise HTTPException(422, {"message": "Report failed validation; nothing was saved",
                                  "issues": [i.model_dump() for i in exc.issues]}) from exc
    db.commit()
    return report


@router.get("/inspections/{inspection_id}/reports", response_model=list[ReportSummaryOut])
def list_reports(inspection_id: UUID, db: Session = Depends(get_session)) -> list[Report]:
    if inspection_repo.get(db, inspection_id) is None:
        raise HTTPException(404, "Inspection not found")
    return repo.list_for_inspection(db, inspection_id)


@router.get("/reports/{report_id}", response_model=ReportOut)
def get_report(report_id: UUID, db: Session = Depends(get_session)) -> Report:
    return _get(db, report_id)


def _advance(db: Session, report_id: UUID, step: str) -> Report:
    report = _get(db, report_id)
    try:
        (service.submit_for_review if step == "submit" else service.approve)(db, report)
    except service.ReportNotAllowedError as exc:
        raise HTTPException(409, str(exc)) from exc
    db.commit()
    return report


@router.post("/reports/{report_id}/submit", response_model=ReportOut)
def submit(report_id: UUID, db: Session = Depends(get_session)) -> Report:
    return _advance(db, report_id, "submit")


@router.post("/reports/{report_id}/approve", response_model=ReportOut)
def approve(report_id: UUID, db: Session = Depends(get_session)) -> Report:
    return _advance(db, report_id, "approve")


@router.get("/reports/{report_id}/download")
def download(report_id: UUID, db: Session = Depends(get_session)) -> FileResponse:
    report = _get(db, report_id)
    path: Path | None = (evidence_service.get_store().absolute(report.pdf_path)
                         if report.pdf_path else None)
    if path is None or not path.exists():
        raise HTTPException(404, "Report file is missing")
    return FileResponse(path, media_type="application/pdf",
                        filename=f"inspection_report_v{report.version}.pdf")
