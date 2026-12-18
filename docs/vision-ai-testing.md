# VISION AI testing and evaluation

## Automated tests

```powershell
pip install -e ".[onnx,dashboard]" pytest httpx
python -m pytest
```

or `make test` with uv. `pytest` runs both `tests/` (VISION AI) and `test/` (upstream fast_alpr). The real-model
tests run automatically when `models/` is installed and are skipped otherwise.

| Area | Type | What is checked | File |
|---|---|---|---|
| Pipeline | Integration with scripted fake models | One IN event per vehicle with evidence; OUT; one flickering character does not split a vehicle; no crossing → no event; turning back → UNKNOWN; jitter on the line; two vehicles at once; unreadable plate → pending; low confidence → pending with empty trusted plate; very low → rejected; non-Indian format → pending; fixed IN/OUT lanes; one-frame flicker is noise; occlusion merges into one event; OCR stops once settled; plate-only tracks | `tests/test_pipeline.py`, scenes in `tests/conftest.py` |
| Units | Unit | Tracker, voting, recognition decision, direction judge, camera address policy and redaction, `{env:}` placeholders, settings validation, missing/tampered models, CER, event evaluation, single-instance lock | `tests/test_units.py` |
| Database | Unit | Fresh migration (WAL, integrity), prototype upgrade, failed migration rolls back, settings/camera persistence, filters, CSV of 2,500 rows, analytics and on-campus estimate, evidence path safety, retention, verified export | `tests/test_db.py` |
| HTTP API and CLI | Integration | Everything needs login; sign-in, sign-out, throttling; CSRF header; roles; review keeps raw OCR and writes history; CSV beyond 1,000 rows and formula-injection safety; evidence route; delete is admin-only and audited; camera policy and no credentials in any response; camera test against a fake phone camera; live camera status and snapshot; settings validation; last admin protected; analytics; CLI refuses LAN without `--allow-lan`, without an admin, and on public IPs; CLI users and cameras | `tests/test_api.py` |
| Camera input | Integration | Address shortcuts, a fake Android IP Webcam MJPEG server, dead camera, looping file, password redaction | `tests/test_source.py` |
| Plate rules, prototype modules | Unit | Indian formats, look-alike repair, prototype locker and store (kept for the upgrade path) | `tests/test_plates.py`, `tests/test_locker.py`, `tests/test_store.py` |
| Fast vehicles | Unit | Motion deblur, enlargement and frame stacking; a plate found inside a noisy reading; a rescue view never overrules a good plain reading; a reconstructed view needs three agreeing frames to be accepted; fast-track frame keeping and the stacked last look | `tests/test_rescue.py` |
| Real models | End-to-end (needs `models/`) | Pinned hashes; the sample plate reads `5AU5341` with one confidence per character; a synthetic clip of the sample car crossing a line gives exactly one IN event, kept *pending* because it is not an Indian plate | `tests/test_real_models.py` |
| fast_alpr | Unit | Upstream library | `test/` |

`tests/test_engine_and_api.py` (prototype engine and API) was removed: it tested the frame-by-frame engine and
the unauthenticated API that Phase 1 replaced. Its camera, plate-rule and storage cases live on in the files
above; the engine and API cases were rewritten in `test_pipeline.py` and `test_api.py`.

Lint and types: `make check_format lint` (ruff, yamllint, pylint, mypy).

## Not automated (do by hand before relying on the system)

- A real Android phone over the gate Wi-Fi and a real CCTV RTSP stream, including unplugging them.
- Day, night, rain, glare; two-wheelers with two-row plates; vehicles that stop at the barrier or reverse.
- The dashboard in the browsers the guards will use.
- A full day of running (memory, disk use, retention).

## Measuring accuracy on gate footage

No accuracy figure is claimed until it is measured on real gate data.

### Event level (recommended)

1. Record 30–60 minutes of gate video (several lighting conditions) into `data/videos/`.
2. Write the ground truth while watching it: `truth.csv` with `ts,plate,direction`, where `ts` is seconds from
   the start of the video and `plate` may be empty if unreadable even for a person.
3. Replay it into a separate data folder and score it:

```powershell
python -m vision_ai replay data\videos\gate.mp4 --mode line --line 0.05,0.6,0.95,0.6 --in-side left --data-dir data\eval
python -m vision_ai evaluate events --truth truth.csv --db data\eval\vision_ai.db --report data\eval\report.json
```

The report gives: matched passages, missed-vehicle rate, duplicate-event rate, false-event rate, exact plate
accuracy, character error rate, wrong-plate rate, direction accuracy, the wrong rate among *trusted* results,
the status of matched events, and the individual plate errors. Re-run after changing settings (*Settings* or `--settings-from data\vision_ai.db`).

### Plate level

For a folder of plate or vehicle photos with `labels.csv` (`filename,plate[,x1,y1,x2,y2]`):

```powershell
python -m vision_ai evaluate plates --labels labels.csv --images photos\
```

gives plate detection precision and recall, exact OCR accuracy, character error rate and mean latency.

### Fast vehicles and motion blur

A plate that is small and smeared sideways (a vehicle crossing quickly) is the hardest case for the
reader. `tools/validation/motion_eval.py` measures it on rendered plates, without needing footage:

```powershell
python tools\validation\motion_eval.py 24
```

It reads plates at 160/120/90/70 px with 0-9 px of motion blur, with the rescue views off and on,
and prints what the gate would accept (numbers in
[the 0.13 report](reports/VISION_AI_v0.13_Update.md)). On a real recording, the counters to watch in
*Settings → System health* are `ocr_reads`, `ocr_skipped_small`, `stack_reads`, `fast_tracks` and the
size of the review queue.

### Speed

`python -m vision_ai benchmark clip.mp4` reports per-stage p50/p95 on this PC
(see [setup](vision-ai-setup.md#7-speed-on-your-pc)); live values are on *Settings → System health*.
