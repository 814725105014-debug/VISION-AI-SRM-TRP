# VISION AI 0.13.1 — no duplicate vehicles, no invented plates

Supersedes [v0.13](VISION_AI_v0.13_Update.md). 0.13 made fast plates *readable*; this release stops
the two things that came with it: **one vehicle logged twice** and **a confident wrong number**.

Nothing about the models changed. All four fixes are decision rules.

## What you were seeing, and why

| What you saw | What the program was doing |
|---|---|
| the same vehicle in the log two or three times | A fast vehicle's track breaks (occlusion, a missed frame, a detector gap). Duplicate detection only compared **plate numbers**, and an event with no number was never compared at all — so the second piece of the same passage became a second vehicle, usually with an empty plate or a different number. |
| the same vehicle twice with two similar numbers | `TN45AB1234` and `TN45A81234` (B read as 8) were two different strings, so two events, one of them wrong. |
| a wrong number written down as certain | `min_reads` counted **readings**, not frames. Plain + enhanced views of the *same frame* counted as "2 agreeing readings", so a single blurred frame could accept itself. |
| "rough data" | No test of *which character* the readings disagreed about: 2 reads of B and 1 of 4 accepted B without asking whether anything agreed. |

## The four fixes

1. **Distinct frames, not readings** (`voting.frames`, `recognition.decide`): the number must be
   read in `min_reads` *different frames*. Two views of one frame are one look at the vehicle.
2. **Per-character majority** (`voting.POSITION_MAJORITY = 0.60`): if any character position is
   split between two unrelated characters, the plate is **pending** — it goes to Review with the
   candidates shown, never into the log.
3. **Look-alike folding** (`plates.confusable_key`, `voting.same_plate`): O/0/Q/D, I/1/L, Z/2, S/5,
   B/8, G/6 count as one character when *comparing* readings — so B/8 reinforce each other instead
   of creating two vehicles, and the displayed number still uses what was actually read most.
4. **Broken tracks are one passage** (`dedup.py`, `events.merge_gap_s = 3 s`): on the same camera,
   same direction, two pieces whose track times touch within the gap are merged — **even when one
   of them has no plate** (that is the usual duplicate). Numbers that differ only by look-alikes
   are one vehicle. Cross-camera merging stays strict: two confident different numbers are two
   vehicles.

## Measured (`tools/validation/motion_eval.py 24`, bundled `cct-xs-in`, CPU)

Reads are unchanged — these rules decide what is *recorded*, not what the model can read:

| | exact | wrong | unreadable | ms/read |
|---|---|---|---|---|
| plain (pre-0.13) | 320 | 138 | 22 | 3.5 |
| 0.13 | 355 | 125 | 0 | 7.5 |
| **0.13.1** | **355** | **125** | **0** | **7.5** |

What the gate would auto-accept over 288 simulated 3-frame passages:

| rule set | accepted right | accepted wrong | precision |
|---|---|---|---|
| one frame, no rescue (pre-0.13) | 75 | 23 | 0.77 |
| three frames, 0.13 rules | 91 | 32 | 0.74 |
| **0.13.1 rules** | **72** | **10** | **0.88** |

**Wrong numbers written down: 32 → 10 (down 69 %).** 19 correct ones that 0.13 wrote down
automatically now go to Review instead — that is the trade: anything the readings argue about is
a person's decision, not the program's. Raw numbers: `docs/reports/motion_eval_v0.13.1.json`.

Duplicates cannot be measured on synthetic crops (they need a video with track breaks), so they are
covered by unit tests instead: `tests/test_live_dedup.py` (broken track, two blank pieces, look-alike
numbers, `merge_gap_s = 0`) and `tests/test_false_reads.py` (one frame twice, split character,
look-alike support, third frame settling it).

## Tried and rejected

The reference project [`robust-lpr-restoration`](https://github.com/Girish-Krishnan/robust-lpr-restoration)
restores plates with **Richardson-Lucy deconvolution** (grid search over smear length and angle)
instead of the Wiener filter. Implemented as extra rescue views, it made our readings slightly
**worse** (353 exact, 127 wrong, 9.8 ms/read against 355 / 125 / 7.5) because it rings on the wrong
kernel length and then competes with a correct plain reading. Not shipped. Its other two ideas are
already in 0.13 (restore-then-verify, and CLAHE/unsharp preprocessing); its third,
fine-tuning the OCR model on synthetic blur (`motion_blur_gen`), needs a GPU and labelled frames —
that is the only route to a real accuracy gain left, and it is a separate job.

## Settings that control it (Settings → Recognition / Events)

| Setting | Default | Stricter (fewer wrong, more review) |
|---|---|---|
| `min_reads` (now: distinct frames) | 2 | 3 |
| `accept_conf` | 0.80 | 0.85 |
| `min_char_conf` | 0.50 | 0.60 |
| `min_agreement` | 0.70 | 0.80 |
| `require_clear_view` (no accept from reconstructed views alone under 3 frames) | on | on |
| `require_valid_format` (Indian registration only) | on | on |
| `merge_gap_s` (broken-track merge) | 3 s | 5 s |
| `dedup_window_s` | 30 s | 60 s |

`merge_gap_s = 0` restores 0.13's "only matching numbers are merged" behaviour.

## Checks

- ruff, `ruff format`, mypy (3.10 and 3.11 targets), pylint, yamllint: pass.
- pytest: 311 passed, 1 skipped (the 6 `test/test_alpr.py` failures are upstream tests that
  download models; they pass in CI, which has internet).
- New: `tests/test_false_reads.py` (6 tests), 4 duplicate tests in `tests/test_live_dedup.py`.
