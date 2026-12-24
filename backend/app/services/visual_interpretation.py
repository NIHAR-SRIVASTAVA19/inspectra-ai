"""Visual INTERPRETATION: send the actual frame image to the VLM with the question.

Fallback (FR-7): if the VLM is unavailable the frame is still returned, marked
'not_interpreted', so the user can look at it but nothing is claimed about it."""
import logging
from collections.abc import Callable
from uuid import UUID

from app.schemas.visual import FrameCandidate, FrameInterpretation
from app.services.vlm_service import VisionError, VisionService

log = logging.getLogger(__name__)
DEFAULT_MAX_FRAMES = 3

ImageLoader = Callable[[UUID], bytes]


def interpret_frames(
    candidates: list[FrameCandidate],
    question: str,
    vlm: VisionService,
    load_image: ImageLoader,
    max_frames: int = DEFAULT_MAX_FRAMES,
) -> list[FrameInterpretation]:
    results: list[FrameInterpretation] = []
    for c in sorted(candidates, key=lambda x: x.score, reverse=True)[:max_frames]:
        base = {"frame_id": c.frame_id, "video_id": c.video_id,
                "timestamp_seconds": c.timestamp_seconds, "question": question}
        try:
            answer = vlm.interpret(load_image(c.frame_id), question)
            results.append(FrameInterpretation(
                **base, status="interpreted", description=answer.description,
                shows_what_was_asked=answer.shows_what_was_asked))
        except (VisionError, OSError) as exc:
            log.warning("frame %s not interpreted: %s", c.frame_id, exc)
            results.append(FrameInterpretation(**base, status="not_interpreted",
                                               error=str(exc)[:200]))
    return results
