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
        "TG",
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
# An RTO is numbered 01-99; a plate with 00 does not exist.
MIN_RTO, MAX_RTO = 1, 99
# The Bharat series started in 2021: a two-digit year below 20 is not a BH plate.
MIN_BH_YEAR = 20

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


def changed_positions(before: str, after: str) -> list[int]:
    """Positions at which two equal-length readings differ."""
    return [i for i, (a, b) in enumerate(zip(before, after, strict=False)) if a != b]


def repair_count(before: str, after: str) -> int:
    """How many characters a repair changed (0 when the text is left alone)."""
    return len(changed_positions(normalize(before), normalize(after)))


def repair_options(text: str) -> list[str]:
    """Every distinct valid Indian plate a layout-driven repair of `text` can produce.

    More than one means the reading itself is ambiguous (e.g. ``TN45ABI234`` can become
    ``TN45AB1234`` or ``TN4SAB1234``): whichever one is chosen, a person should check it.
    """
    text = normalize(text)
    if is_valid_indian(text):
        return [text]
    found: list[str] = []
    for layout in _LAYOUTS.get(len(text), ()):
        candidate = _repair(text, layout)
        if is_valid_indian(candidate) and candidate not in found:
            found.append(candidate)
    return found


def correct_indian(text: str) -> str:
    """Repair look-alike characters when the text fits an Indian plate layout.

    Only fixes characters that sit in a position of the wrong kind; never changes the
    length. When more than one layout gives a valid plate, the repair that changes the fewest
    characters wins and the layout order above breaks a tie (the common two-digit RTO layouts
    first). ``repair_options`` exposes the alternatives for the review decision.

    Returns the normalised text unchanged if no layout fits.
    """
    text = normalize(text)
    if is_valid_indian(text):
        return text
    best: str | None = None
    best_changes = len(text) + 1
    for candidate in repair_options(text):
        changes = repair_count(text, candidate)
        if changes < best_changes:
            best, best_changes = candidate, changes
    return text if best is None else best


def is_valid_indian(text: str) -> bool:
    """True if the text looks like a real Indian registration: known state code, a real RTO
    number, and no I or O among the series letters."""
    text = normalize(text)
    match = _BH_SERIES.match(text)
    if match:
        return int(match.group(1)) >= MIN_BH_YEAR and _series_ok(match.group(3))
    match = _STANDARD.match(text)
    if not match:
        return False
    rto = int(match.group(2))
    return (
        match.group(1) in INDIAN_STATE_CODES
        and MIN_RTO <= rto <= MAX_RTO
        and _series_ok(match.group(3))
    )


def invalid_reason(  # noqa: PLR0911  # pylint: disable=too-many-return-statements
    text: str,
) -> str:
    """One short sentence on why `text` is not an Indian plate ("" when it is valid)."""
    text = normalize(text)
    if is_valid_indian(text):
        return ""
    if not text:
        return "no letters or digits"
    match = _BH_SERIES.match(text)
    if match:
        if int(match.group(1)) < MIN_BH_YEAR:
            return f"BH year {match.group(1)} is before 2021"
        return "I or O in the series letters"
    match = _STANDARD.match(text)
    if not match:
        return "not a state code, RTO number, series and number"
    state, rto = match.group(1), match.group(2)
    if state not in INDIAN_STATE_CODES:
        return f"unknown state code {state}"
    if not MIN_RTO <= int(rto) <= MAX_RTO:
        return f"RTO number {rto} does not exist"
    return "I or O in the series letters"


def _series_ok(series: str) -> bool:
    return all(ch in SERIES_LETTERS for ch in series)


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
