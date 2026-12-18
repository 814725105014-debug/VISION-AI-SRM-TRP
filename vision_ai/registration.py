"""One place that decides whether a passage may be registered automatically.

A passage is only auto-registered when **all** of these hold:

1. it is a real passage (the direction judge saw a crossing; handled before this module);
2. the vehicle is **moving** (a parked or stationary track is never registered — `motion.py`);
3. the voted plate **matches an Indian format** (`plates.is_valid_indian`);
4. the vote **confidence** and weakest character are above the accept thresholds;
5. enough **agreeing reads** of the plain crop support it (`recognition.decide`).

Anything else is stored for the review queue (`pending`) or, when even the readings are too weak
to be worth a person's time, marked `rejected`. Nothing uncertain is ever auto-registered.

Duplicates are the other half of "one vehicle, one passage": the per-track `finalized` flag makes
sure a track is registered once, and `dedup.merge_duplicate` merges a second event for the same
plate inside the cooldown window — including when a track broke in two and produced a new track ID
(the new ID is re-linked to the first passage by plate and proximity, its event is suppressed and
the merge is logged).
"""

from __future__ import annotations

from dataclasses import dataclass

from vision_ai.config import RecognitionSettings
from vision_ai.motion import MotionInfo
from vision_ai.recognition import decide
from vision_ai.voting import VoteResult

# A motion verdict is only trusted once the track has been seen this many times; on a two-frame
# track the centroid has barely had a chance to move, and a vehicle that is genuinely crossing
# must not be pushed into review for that.
MIN_MOTION_FRAMES = 3


@dataclass
class RegistrationOutcome:
    """The status of one passage plus every reason it is not `accepted`."""

    status: str  # accepted | pending | rejected
    reasons: list[str]
    movement: MotionInfo | None = None

    @property
    def reason(self) -> str:
        return "; ".join(self.reasons)

    @property
    def movement_confirmed(self) -> bool:
        return self.movement is not None and self.movement.moving


def decide_registration(
    v: VoteResult,
    cfg: RecognitionSettings,
    *,
    motion: MotionInfo | None = None,
    require_movement: bool = True,
) -> RegistrationOutcome:
    """Apply the automatic-registration rules to one vote and one motion record."""
    base = decide(v, cfg)
    # `decide` returns ["all recognition thresholds met"] when it accepts; those are not problems.
    problems = [] if base.status == "accepted" else list(base.reasons)
    if (
        require_movement
        and motion is not None
        and motion.frames >= MIN_MOTION_FRAMES
        and not motion.moving
    ):
        problems.append(
            "the vehicle was not seen moving "
            f"(travel {motion.travel:.2f}, changed pixels {motion.diff_share:.2f})"
        )
    status = "pending" if base.status == "accepted" and problems else base.status
    reasons = problems or list(base.reasons)
    return RegistrationOutcome(status, reasons, motion)


def log_line(camera_id: str, outcome: RegistrationOutcome, plate: str) -> str:
    """One log line per suppressed/duplicated/uncertain passage (kept short for the gate log)."""
    if outcome.status == "accepted":
        return f"{camera_id} registered {plate or '<no plate>'} ({outcome.reason})"
    return f"{camera_id} {outcome.status} {plate or '<no plate>'}: {outcome.reason}"
