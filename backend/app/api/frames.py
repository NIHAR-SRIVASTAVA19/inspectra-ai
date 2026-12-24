from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.db.session import get_session
from app.repositories import video as video_repo
from app.services import evidence as evidence_service

router = APIRouter(prefix="/frames", tags=["frames"])


@router.get("/{frame_id}/image")
def frame_image(frame_id: UUID, db: Session = Depends(get_session)) -> FileResponse:
    """The extracted JPEG of a video frame (for thumbnails next to visual answers)."""
    frame = video_repo.get_frame(db, frame_id)
    if frame is None:
        raise HTTPException(404, "Frame not found")
    path = evidence_service.get_store().absolute(frame.storage_path)
    if not path.exists():
        raise HTTPException(404, "Frame file is missing")
    return FileResponse(path, media_type="image/jpeg")
