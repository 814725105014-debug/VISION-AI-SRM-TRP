"""Plate text helpers: normalisation, Indian-format correction and validation."""

from __future__ import annotations

import re

# Valid Indian registration state / UT codes (RTO prefixes).
INDIAN_STATE_CODES = frozenset(
    [
        "AN",
        "AP",
        "AR",
        "AS",
        "BR",
        "CG",
        "CH",
        "DD",
        "DL",
        "DN",
        "GA",
        "GJ",
        "HP",
        "HR",
        "JH",
        "JK",
        "KA",
        "KL",
        "LA",
        "LD",
        "MH",
        "ML",
        "MN",
        "MP",
        "MZ",
        "NL",
        "OD",
        "OR",
        "PB",
        "PY",
        "RJ",
        "SK",
        "TN",
        "TR",
        "TS",
        "UK",
        "UP",
        "WB",
    ]
)

_STANDARD = re.compile(r"^([A-Z]{2})(\d{1,2})([A-Z]{1,3})(\d{4})$")
_BH_SERIES = re.compile(r"^(\d{2})BH(\d{4})([A-Z]{1,2})$")
# Series letters never use I or O (they would be mistaken for 1 and 0), on state and BH plates.
SERIES_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"

# Characters the OCR commonly confuses, used only to repair a known position type.
_TO_DIGIT = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "B": "8",
    "G": "6",
}
# 0 and 1 become O and I only in a state code (OD, OR): series letters never use them, so there
# a 0 stays a 0 and the reading stays invalid for a person to check.
_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"}


def normalize(text: str) -> str:
    """Upper-case and strip everything except letters and digits."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


# The characters a plate reader mixes up. Used only to compare two readings, never to build the
# number shown: "TN45AB1234" and "TN45A81234" are one plate, "DL1C1234" and "0L1C1234" too.
_CONFUSABLE = str.maketrans(
    {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6"}
)


def confusable_key(text: str) -> str:
    """The reading with every look-alike character folded, so two reads of one plate compare
    equal. Never shown to a person: use it to match readings, dedup events and vote."""
    return normalize(text).translate(_CONFUSABLE)


def _repair(text: str, kinds: str) -> str:
    out = []
    for ch, kind in zip(text, kinds, strict=True):
        if kind == "D" and not ch.isdigit():
            out.append(_TO_DIGIT.get(ch, ch))
        elif kind == "L" and not ch.isalpha():
            out.append(_TO_LETTER.get(ch, ch))
        else:
            out.append(ch)
    return "".join(out)


# Position maps for the common Indian layouts, keyed by total length.
# L = letter, D = digit.  Example: TN45AB1234 -> LLDDLLDDDD
_LAYOUTS = {
    8: ("LLDLDDDD",),  # DL1C1234
    9: ("LLDDLDDDD", "LLDLLDDDD", "DDLLDDDDL"),  # TN45A1234, DL1CA1234, 22BH1234A
    10: ("LLDDLLDDDD", "LLDLLLDDDD", "DDLLDDDDLL"),  # TN45AB1234, DL1CAB1234, 22BH1234AA
    11: ("LLDDLLLDDDD",),  # MH12ABC1234
}


def correct_indian(text: str) -> str:
    """Repair look-alike characters when the text fits an Indian plate layout.

    Only fixes characters that sit in a position of the wrong kind; never changes the
    length. Returns the normalised text unchanged if no layout fits.
    """
    text = normalize(text)
    if is_valid_indian(text):
        return text
    for layout in _LAYOUTS.get(len(text), ()):
        candidate = _repair(text, layout)
        if is_valid_indian(candidate):
            return candidate
    return text


def is_valid_indian(text: str) -> bool:
    """True if the text looks like a real Indian registration: known state code, and no I or O
    among the series letters."""
    text = normalize(text)
    match = _BH_SERIES.match(text)
    if match:
        return _series_ok(match.group(3))
    match = _STANDARD.match(text)
    return bool(match and match.group(1) in INDIAN_STATE_CODES and _series_ok(match.group(3)))


def _series_ok(series: str) -> bool:
    return all(ch in SERIES_LETTERS for ch in series)


# The shortest real registration is 8 characters (DL1C1234); the longest standard one is 11
# (MH12ABC1234). A window outside this range cannot be a registration.
MIN_PLATE_LEN = 8
MAX_PLATE_LEN = 11


def find_indian(text: str) -> tuple[str, int, int] | None:
    """The best Indian registration inside a noisy OCR string: (plate, start, end) or None.

    The reader sometimes returns extra characters - the border of the plate frame, a dealer's
    sticker above the plate, or a watermark burned into the picture ("IND TN45AB1234 2024"). Such
    a reading used to be stored whole, so the vehicle looked unreadable even though the number was
    there. Windows are tried longest first (a longer registration is the better answer), and
    look-alike characters are repaired inside each window (wrong position type only).
    """
    text = normalize(text)
    for length in range(min(MAX_PLATE_LEN, len(text)), MIN_PLATE_LEN - 1, -1):
        for start in range(len(text) - length + 1):
            window = text[start : start + length]
            if is_valid_indian(window):
                return window, start, start + length
            repaired = correct_indian(window)
            if is_valid_indian(repaired):
                return repaired, start, start + length
    return None


def extract_indian(text: str) -> str:
    """The registration found inside `text`, or "" when there is none.

    Deliberately returns nothing rather than a guess: the caller keeps showing the rough reading
    to a reviewer, and only a real registration is allowed to become an accepted plate.
    """
    found = find_indian(text)
    return "" if found is None else found[0]


def format_plate(text: str) -> str:
    """Human-friendly spacing, e.g. TN45AB1234 -> TN 45 AB 1234. Unknown layouts pass through."""
    text = normalize(text)
    match = _STANDARD.match(text)
    if match:
        return " ".join(match.groups())
    match = _BH_SERIES.match(text)
    if match:
        return f"{match.group(1)} BH {match.group(2)} {match.group(3)}"
    return text


def mean_confidence(confidence: float | list[float] | None) -> float:
    """OCR confidence may be one number or one per character; return a single 0-1 value."""
    if confidence is None:
        return 0.0
    if isinstance(confidence, (int, float)):
        return float(confidence)
    values = list(confidence)
    return float(sum(values) / len(values)) if values else 0.0
