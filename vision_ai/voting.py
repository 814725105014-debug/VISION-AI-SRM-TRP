"""Track-level plate voting with fuzzy matching.

Every OCR reading of one vehicle is a vote. Readings that differ by at most `max_edit` characters
are treated as the same plate (OCR noise), so `TN45AB1234` and `TN45A81234` support each other
instead of producing two vehicles. Within the winning group, each character position is decided by
a confidence-weighted vote.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from vision_ai.detectors import PlateRead
from vision_ai.plates import confusable_key, correct_indian, is_valid_indian


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def similar(a: str, b: str, max_edit: int = 1) -> bool:
    return (
        bool(a) and bool(b) and abs(len(a) - len(b)) <= max_edit and levenshtein(a, b) <= max_edit
    )


def same_plate(a: str, b: str, max_edit: int = 1) -> bool:
    """Two readings of one plate: close, and not told apart by a look-alike character.

    `TN45AB1234` and `TN45A81234` are one plate; so are `TN45AB1234` and `TN45AB123A`. Two
    different numbers stay different even when the reader swaps B/8 or O/0 all over them.
    """
    return similar(confusable_key(a), confusable_key(b), max_edit)


# No Indian registration is shorter than this; shorter readings are partial (cut-off) reads.
MIN_FULL_READ_LEN = 6
# A character position needs this share of its vote to be trusted. Below it the readings disagree
# about one character (say 4 or A) and no majority exists, so the number is for a reviewer, never
# auto-accepted.
POSITION_MAJORITY = 0.60


def read_weight(r: PlateRead) -> float:
    """How much one reading counts: OCR confidence, its weakest character, detector confidence and
    sharpness all matter. A blurry, low-confidence read counts for little but is not thrown away."""
    sharp = min(1.0, 0.4 + r.sharpness / 250.0) if r.sharpness > 0 else 0.7
    det = 0.5 + 0.5 * r.det_conf if r.det_conf > 0 else 0.75
    return max(1e-3, r.confidence * (0.5 + 0.5 * r.min_char_conf) * det * sharp)


@dataclass
class VoteResult:
    plate: str = ""  # consensus text ("" if no readings)
    confidence: float = 0.0  # weighted mean OCR confidence of the winning group
    min_char_conf: float = 0.0  # weakest character of the consensus
    char_confs: list[float] = field(default_factory=list)
    support: int = 0  # readings in the winning group
    total: int = 0  # all readings
    agreement: float = 0.0  # winning group's share of the total weight
    valid: bool = False
    best: PlateRead | None = None  # highest-weight reading in the winning group
    candidates: list[dict] = field(default_factory=list)  # top groups, for review
    support_plain: int = 0  # readings in the winning group from the crop as the camera saw it
    rescue_frames: int = 0  # distinct frames that only a reconstructed view (rescue) read
    frames: int = 0  # distinct frames that support the winning number (not readings)
    min_share: float = 1.0  # weakest character position's share of its own vote
    ambiguous: bool = False  # a position is split between characters: not a number to trust


def vote(reads: list[PlateRead], max_edit: int = 1, indian_repair: bool = True) -> VoteResult:
    reads = [r for r in reads if r.corrected]
    full = [r for r in reads if len(r.corrected) >= MIN_FULL_READ_LEN]
    if full:  # partial reads (e.g. only the top row of a two-row plate) never outvote full ones
        reads = full
    if not reads:
        return VoteResult()
    ordered = sorted(reads, key=read_weight, reverse=True)
    groups: list[list[PlateRead]] = []
    for r in ordered:
        for g in groups:
            if same_plate(r.corrected, g[0].corrected, max_edit):
                g.append(r)
                break
        else:
            groups.append([r])
    total_w = sum(read_weight(r) for r in reads)
    scored = sorted(groups, key=lambda g: sum(read_weight(r) for r in g), reverse=True)
    win = scored[0]
    win_w = sum(read_weight(r) for r in win)

    # Per-position vote among the most common length in the group.
    lengths: dict[int, float] = defaultdict(float)
    for r in win:
        lengths[len(r.corrected)] += read_weight(r)
    length = max(lengths, key=lengths.__getitem__)
    same_len = [r for r in win if len(r.corrected) == length]
    chars, confs, shares = [], [], []
    for pos in range(length):
        tally: dict[str, float] = defaultdict(float)  # folded character -> vote weight
        seen: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        conf_sum: dict[str, float] = defaultdict(float)
        count: dict[str, int] = defaultdict(int)
        for r in same_len:
            ch = r.corrected[pos]
            c = r.char_confs[pos] if pos < len(r.char_confs) else r.confidence
            key = confusable_key(ch)
            weight = read_weight(r) * max(c, 1e-3)
            tally[key] += weight
            seen[key][ch] += weight
            conf_sum[key] += c
            count[key] += 1
        top = max(tally, key=tally.__getitem__)
        # B and 8 are one guess at this position, not a disagreement: show whichever character
        # the readings actually used more often (the plate layout repairs it if it must be a
        # digit). Two *unrelated* characters (4 and B) stay a split, and the number is for review.
        ch = max(seen[top], key=seen[top].__getitem__) if seen[top] else top
        chars.append(ch)
        # Confidence of a position = mean confidence of the winning character, scaled by how much
        # of the vote it got (a 50/50 split is not a confident character).
        share = tally[top] / sum(tally.values())
        shares.append(share)
        confs.append(round(conf_sum[top] / count[top] * share, 4))
    plate = "".join(chars)
    if indian_repair:
        plate = correct_indian(plate)
    valid = is_valid_indian(plate)
    if not valid:
        # Prefer an actually observed reading that is valid over a synthesised invalid one.
        valid_reads = [r for r in win if r.valid]
        if valid_reads:
            best_valid = max(valid_reads, key=read_weight)
            plate, valid = best_valid.corrected, True
            confs = list(best_valid.char_confs)
    best = max(win, key=read_weight)
    candidates = [
        {
            "plate": g[0].corrected,
            "reads": len(g),
            "weight": round(sum(read_weight(r) for r in g) / total_w, 3),
            "raw": sorted({r.raw for r in g})[:5],
        }
        for g in scored[:5]
    ]
    return VoteResult(
        plate=plate,
        confidence=sum(r.confidence * read_weight(r) for r in win) / win_w,
        min_char_conf=min(confs) if confs else 0.0,
        char_confs=confs,
        support=len(win),
        total=len(reads),
        agreement=win_w / total_w,
        valid=valid,
        best=best,
        candidates=candidates,
        support_plain=sum(1 for r in win if not r.rescue),
        rescue_frames=len({r.ts for r in win if r.rescue and r.ts}),
        # Distinct frames, not readings: the same frame read twice (plain and enhanced) is one
        # look at the vehicle, and must not count as two readings that agree.
        frames=len({r.ts for r in win if r.ts}) or len(win),
        min_share=round(min(shares), 4) if shares else 1.0,
        ambiguous=bool(shares) and min(shares) < POSITION_MAJORITY,
    )
