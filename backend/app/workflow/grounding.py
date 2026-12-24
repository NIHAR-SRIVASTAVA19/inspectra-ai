"""Visual GROUNDING: link a generated claim to the specific frame + timestamp that shows it.

Rule (assignment FR-5): a visual claim is grounded ONLY if
  1. it cites a frame,
  2. that exact frame was interpreted by the VLM in this turn (looking at the image), and
  3. the interpretation says the image shows what was asked.
Captions and transcripts are deliberately not inputs of this function: they can help find a
frame but can never ground a claim. Pure logic, no I/O.

Known limit: this checks provenance (frame interpreted + positive), not that every word of the
claim is entailed by the interpretation. The report keeps these claims labelled as LLM
interpretation, so they are not presented as verified fact.
"""
from uuid import UUID

from app.schemas.visual import (
    FrameInterpretation,
    GroundedClaim,
    GroundingResult,
    VisualClaim,
)

NO_FRAME_MESSAGE = "No retrieved frame shows this, so it cannot be confirmed from the video."


def _ungrounded(claim: VisualClaim, reason: str) -> GroundedClaim:
    return GroundedClaim(text=claim.text, status="ungrounded", reason=reason)


def ground_claims(
    claims: list[VisualClaim], interpretations: list[FrameInterpretation]
) -> GroundingResult:
    by_frame: dict[UUID, FrameInterpretation] = {i.frame_id: i for i in interpretations}
    out: list[GroundedClaim] = []
    for claim in claims:
        if not claim.frame_ids:
            out.append(_ungrounded(claim, "claim cites no frame"))
            continue
        reasons: list[str] = []
        grounded: FrameInterpretation | None = None
        for fid in claim.frame_ids:
            interp = by_frame.get(fid)
            if interp is None:
                reasons.append("cited frame was not retrieved and interpreted in this turn")
            elif interp.status != "interpreted":
                reasons.append("frame was retrieved but could not be interpreted")
            elif not interp.shows_what_was_asked:
                reasons.append("interpreted frame does not show this")
            else:
                grounded = interp
                break
        if grounded is None:
            out.append(_ungrounded(claim, "; ".join(dict.fromkeys(reasons))))
        else:
            out.append(GroundedClaim(
                text=claim.text, status="grounded", frame_id=grounded.frame_id,
                video_id=grounded.video_id, timestamp_seconds=grounded.timestamp_seconds))
    any_grounded = any(c.status == "grounded" for c in out)
    message = None if any_grounded or not out else NO_FRAME_MESSAGE
    return GroundingResult(claims=out, any_grounded=any_grounded, message=message)


def format_frame_reference(claim: GroundedClaim) -> str:
    """Human-readable citation for a grounded claim."""
    if claim.status != "grounded" or claim.timestamp_seconds is None:
        return ""
    return f"video {claim.video_id} @ {claim.timestamp_seconds:.1f}s (frame {claim.frame_id})"
