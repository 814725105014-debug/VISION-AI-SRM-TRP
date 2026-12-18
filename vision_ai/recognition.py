"""Turn a track's plate vote into one of three outcomes. Nothing uncertain is ever auto-accepted.

- accepted : every threshold met (format, confidence, weakest character, agreement, reads).
- rejected : readings exist but are too weak to be worth a reviewer's time. They are still stored,
             with the reason, so a reviewer can look at them via the status filter.
- pending  : everything in between, and passages where no plate could be read at all (the
             vehicle still passed, so a person should look at the photo).
"""

from __future__ import annotations

from dataclasses import dataclass

from vision_ai.config import RecognitionSettings
from vision_ai.voting import VoteResult

# Frames of reconstructed views that must agree before their number is trusted on its own
# (measured; see the comment in decide()).
RECONSTRUCTED_FRAMES = 3


@dataclass
class Decision:
    status: str  # accepted | pending | rejected
    reasons: list[str]

    @property
    def reason(self) -> str:
        return "; ".join(self.reasons)


def decide(v: VoteResult, cfg: RecognitionSettings) -> Decision:
    if v.total == 0 or not v.plate:
        return Decision("pending", ["no plate could be read"])
    if v.confidence < cfg.reject_conf and v.support < cfg.min_reads:
        return Decision(
            "rejected",
            [f"OCR confidence {v.confidence:.2f} below reject level {cfg.reject_conf:.2f}"],
        )
    problems = []
    if cfg.require_valid_format and not v.valid:
        problems.append("does not match an Indian registration format")
    if v.confidence < cfg.accept_conf:
        problems.append(f"confidence {v.confidence:.2f} < {cfg.accept_conf:.2f}")
    if v.min_char_conf < cfg.min_char_conf:
        problems.append(f"weakest character {v.min_char_conf:.2f} < {cfg.min_char_conf:.2f}")
    if v.agreement < cfg.min_agreement:
        problems.append(f"readings disagree (agreement {v.agreement:.2f})")
    if v.support < cfg.min_reads:
        problems.append(f"only {v.support} matching reading(s), need {cfg.min_reads}")
    if v.frames < cfg.min_reads:
        # Two views of the *same* frame (plain and enhanced, or plain and deblurred) are one look
        # at the vehicle. Counting them as two agreeing readings was the way a single blurred
        # frame produced a confident, wrong number on its own.
        problems.append(f"seen in only {v.frames} frame(s), need {cfg.min_reads}")
    if v.ambiguous:
        problems.append(
            f"readings disagree on a character (weakest position {v.min_share:.2f} of its vote)"
        )
    if cfg.require_clear_view and not v.support_plain and v.rescue_frames < RECONSTRUCTED_FRAMES:
        # Every reading of this number came from a reconstructed view (enlarged, deblurred,
        # thresholded or stacked): a best guess at pixels the camera never recorded. Three frames
        # of reconstructions that agree are accepted - an enhancement would have to invent the
        # same wrong number three times, a fraction of a second apart. One or two are not: on
        # rendered blurred plates, two agreeing frames accepted 26 wrong numbers per 240 crops
        # against 24 for the camera's own readings, three frames 24 while keeping every extra
        # right one (docs/reports/VISION_AI_v0.13_Update.md).
        problems.append(
            f"only {v.rescue_frames} frame(s) of a reconstructed view agree, "
            f"need {RECONSTRUCTED_FRAMES}"
        )
    if problems:
        return Decision("pending", problems)
    return Decision("accepted", ["all recognition thresholds met"])
