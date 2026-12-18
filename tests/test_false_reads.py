"""What stops a wrong number from being recorded as a vehicle's plate.

Three rules, each of which a blurred or fast passage broke before v0.13.1:

- the same frame read twice (plain and enhanced, or plain and deblurred) is one look at the
  vehicle, not two agreeing readings;
- a character position that the readings split between two characters is not a number to trust,
  however confident each reading was on its own;
- readings that differ only by look-alike characters (B/8, O/0, S/5, I/1) are one plate, so they
  reinforce each other instead of creating two vehicle groups.

The measured effect (tools/validation/motion_eval.py, 288 simulated passages): the numbers the
gate would auto-accept fall from 91 right/32 wrong to 72 right/10 wrong, i.e. precision 0.74 ->
0.88, with the rest going to the review queue instead of into the log.
"""

from __future__ import annotations

from vision_ai.config import Settings
from vision_ai.detectors import PlateRead
from vision_ai.plates import confusable_key
from vision_ai.recognition import decide
from vision_ai.voting import vote


def _read(text: str, *, ts: float, conf: float = 0.9, rescue: bool = False) -> PlateRead:
    return PlateRead(
        raw=text,
        normalized=text,
        corrected=text,
        char_confs=[conf] * len(text),
        confidence=conf,
        min_char_conf=conf,
        det_conf=0.9,
        sharpness=400.0,
        mode="deblur5" if rescue else "single",
        valid=True,
        ts=ts,
        extras={"rescue": "deblur5"} if rescue else {},
    )


def test_look_alike_readings_are_one_plate():
    assert confusable_key("TN45AB1234") == confusable_key("TN45A81234")
    assert confusable_key("KL01O0001") == confusable_key("KL0100001")
    assert confusable_key("TN45AB1234") != confusable_key("TN45AB1235")


def test_two_views_of_one_frame_are_not_two_readings():
    """Plain and enhanced reads of the same frame used to count as two agreeing readings."""
    same_frame = [_read("TN45AB1234", ts=5.0), _read("TN45AB1234", ts=5.0)]
    v = vote(same_frame)
    assert v.support == 2 and v.frames == 1
    d = decide(v, Settings().recognition)
    assert d.status == "pending" and "seen in only 1 frame" in d.reason


def test_two_frames_of_one_number_are_accepted():
    v = vote([_read("TN45AB1234", ts=5.0), _read("TN45AB1234", ts=5.4)])
    assert v.frames == 2
    assert decide(v, Settings().recognition).status == "accepted"


def test_readings_that_split_one_character_go_to_review():
    """One frame says B, one says 4: no majority, so nobody's guess is written down as a plate."""
    v = vote([_read("TN45AB1234", ts=5.0), _read("TN45A41234", ts=5.4)])
    assert v.ambiguous and v.min_share < 0.6
    d = decide(v, Settings().recognition)
    assert d.status == "pending" and "disagree on a character" in d.reason


def test_look_alike_readings_support_each_other():
    """B read as 8 is not a disagreement: the two readings are one plate, and it is accepted."""
    v = vote([_read("TN45AB1234", ts=5.0), _read("TN45A81234", ts=5.4)])
    assert v.support == 2 and not v.ambiguous
    assert v.plate == "TN45AB1234"  # the per-position vote keeps the characters most read
    assert decide(v, Settings().recognition).status == "accepted"


def test_a_third_frame_settles_the_character():
    v = vote(
        [_read("TN45AB1234", ts=5.0), _read("TN45A41234", ts=5.4), _read("TN45AB1234", ts=5.8)]
    )
    assert not v.ambiguous and v.plate == "TN45AB1234"
    assert decide(v, Settings().recognition).status == "accepted"
