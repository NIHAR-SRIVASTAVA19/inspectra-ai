"""Pure business rules for inspection status. No DB access, so it is easy to unit test."""
from app.schemas.inspection import InspectionStatus

ALLOWED_TRANSITIONS: dict[InspectionStatus, set[InspectionStatus]] = {
    "draft": {"in_progress"},
    "in_progress": {"findings_review"},
    "findings_review": {"completed"},
    "completed": set(),
}


class InvalidTransitionError(ValueError):
    pass


def check_transition(current: InspectionStatus, new: InspectionStatus) -> None:
    if new == current:
        return
    if new not in ALLOWED_TRANSITIONS[current]:
        raise InvalidTransitionError(f"Cannot change inspection status from {current} to {new}")
