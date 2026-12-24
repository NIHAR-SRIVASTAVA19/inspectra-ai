from uuid import UUID

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.session import get_session
from app.services.metrics import MetricsSummary, evaluation_summary, summarize

router = APIRouter(prefix="/metrics", tags=["metrics"])


@router.get("/summary", response_model=MetricsSummary)
def metrics_summary(
    inspection_id: UUID | None = None, db: Session = Depends(get_session)
) -> MetricsSummary:
    """System metrics from stored workflow executions (all inspections, or one)."""
    return summarize(db, inspection_id)


@router.get("/evaluation")
def metrics_evaluation() -> dict[str, object]:
    """Offline model evaluation: intent P/R/F1, retrieval recall@k, visual grounding."""
    return evaluation_summary()
