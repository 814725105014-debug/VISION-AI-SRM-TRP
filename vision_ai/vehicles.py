"""Registered vehicles: the campus list of known plates, and matching events against it.

A plate matches only on exact (normalised) text. An event's trusted plate gives an "exact" match;
a plate that was read but not trusted (``plate_candidate``) gives only a "possible" match, which
the dashboard shows as "check the plate" and never as a confirmed registration.
"""

from __future__ import annotations

import csv
import io
from typing import Protocol

from vision_ai.db import VEHICLE_CATEGORIES
from vision_ai.plates import normalize

MIN_PLATE, MAX_PLATE = 4, 12
MAX_OWNER, MAX_NOTE = 80, 200
MAX_CSV_BYTES = 2 * 1024 * 1024
MAX_CSV_ROWS = 20_000

CATEGORY_LABELS = {
    "staff": "Staff",
    "student": "Student",
    "college_bus": "College bus",
    "visitor": "Visitor",
    "service": "Service / delivery",
    "blocked": "Blocked",
}
_ALIASES = {
    "faculty": "staff",
    "teacher": "staff",
    "employee": "staff",
    "bus": "college_bus",
    "collegebus": "college_bus",
    "guest": "visitor",
    "delivery": "service",
    "vendor": "service",
    "block": "blocked",
    "banned": "blocked",
    "blacklist": "blocked",
    "blacklisted": "blocked",
}


class _Lookup(Protocol):
    def lookup_vehicles(self, plates: list[str]) -> dict[str, dict]: ...


def clean_plate(text: str) -> str | None:
    """Normalised plate, or None when it cannot be a plate (too short or too long)."""
    plate = normalize(text or "")
    return plate if MIN_PLATE <= len(plate) <= MAX_PLATE else None


def parse_category(text: str) -> str | None:
    key = "".join(ch for ch in (text or "").lower() if ch.isalnum())
    for cat in VEHICLE_CATEGORIES:
        if key == cat.replace("_", ""):
            return cat
    return _ALIASES.get(key)


def clean_text(text: str, limit: int) -> str:
    """One line of plain text: control characters removed, trimmed to the limit."""
    return " ".join("".join(ch if ch.isprintable() else " " for ch in text or "").split())[:limit]


def parse_csv(text: str) -> tuple[list[dict], list[dict]]:
    """Rows from a CSV with a header row: plate, owner (or name), category, note.

    Returns (vehicles, problems); a problem is {"line": n, "reason": "..."}. A plate listed twice
    keeps its last row.
    """
    reader = csv.reader(io.StringIO(text.lstrip("﻿")))
    header = next(reader, None)
    if not header:
        return [], [{"line": 1, "reason": "The file is empty."}]
    cols = {clean_text(h, 40).lower(): i for i, h in enumerate(header)}
    if "name" in cols and "owner" not in cols:
        cols["owner"] = cols["name"]
    if "plate" not in cols or "category" not in cols:
        return [], [{"line": 1, "reason": "The first row needs the columns plate and category."}]

    def cell(row: list[str], key: str) -> str:
        i = cols.get(key)
        return row[i] if i is not None and i < len(row) else ""

    found: dict[str, dict] = {}
    problems: list[dict] = []
    for line, row in enumerate(reader, start=2):
        if not any(c.strip() for c in row):
            continue
        if line > MAX_CSV_ROWS + 1:
            problems.append({"line": line, "reason": f"Only {MAX_CSV_ROWS} rows are read."})
            break
        plate = clean_plate(cell(row, "plate"))
        category = parse_category(cell(row, "category"))
        if plate is None:
            problems.append({"line": line, "reason": f"Not a plate: {cell(row, 'plate')!r}"})
        elif category is None:
            problems.append(
                {"line": line, "reason": f"Unknown category: {cell(row, 'category')!r}"}
            )
        else:
            found[plate] = {
                "plate": plate,
                "owner": clean_text(cell(row, "owner"), MAX_OWNER),
                "category": category,
                "note": clean_text(cell(row, "note"), MAX_NOTE),
            }
    return list(found.values()), problems


def to_csv_rows(vehicles: list[dict]) -> list[list[str]]:
    return [["plate", "owner", "category", "note"]] + [
        [v["plate"], v["owner"], v["category"], v["note"]] for v in vehicles
    ]


def with_vehicles(db: _Lookup, events: list[dict]) -> list[dict]:
    """Add ``vehicle`` to each event: the registered vehicle it matches, or None."""
    plates = []
    for e in events:
        plates += [normalize(e.get("plate") or ""), normalize(e.get("plate_candidate") or "")]
    known = db.lookup_vehicles(plates)
    for e in events:
        trusted = normalize(e.get("plate") or "")
        candidate = normalize(e.get("plate_candidate") or "")
        if trusted and trusted in known:
            match, v = "exact", known[trusted]
        elif not trusted and candidate in known:
            match, v = "possible", known[candidate]
        else:
            e["vehicle"] = None
            continue
        e["vehicle"] = {
            "plate": v["plate"],
            "owner": v["owner"],
            "category": v["category"],
            "note": v["note"],
            "match": match,
        }
    return events
