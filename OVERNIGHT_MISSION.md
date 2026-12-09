# OVERNIGHT MISSION — improve KiCad SimSuite (2026-12-09)

Andre gave a vague goal before bed (~02:55 EST): **improve KiCad SimSuite, get
electromagnetic simulation working, keep improving and testing, and wake up to
validation photos of what works.** You are the overnight worker. Work continues
in ~20-minute cron cycles until the morning report (~07:00 Toronto).

## Ground rules (NEVER violate)

1. **Never `git push`.** Never create releases, tags, or PRs. The repo is PUBLIC
   — pushing = publishing, and publishing requires Andre's explicit approval.
2. **Never merge to `main`.** All work stays on branch `overnight/2026-12-09`.
3. **Never weaken, skip, or delete existing tests** to make things pass. Adding
   new tests is always fine and encouraged.
4. Never touch credentials, `~/.ssh`, other repos, the Obsidian vault, or the
   second-brain. This repo only.
5. Long-running builds go to a **background terminal** with the log path recorded
   in STATE.json — never block a cycle on them.
6. If a step fails twice, **log the blocker in STATE.json and move to the next
   task**. Never idle, never spin.
7. System packages: **no sudo** (password required). If something needs a system
   package, record the exact `sudo dnf install ...` command in STATE.json for
   Andre and work around it.

## Key facts

- Repo: `/home/andre/dev/source/KiCad_SimSuite`, branch `overnight/2026-12-09`
  (verify with `git branch --show-current`; if uncommitted changes exist at
  cycle start, checkpoint-commit them first: `wip checkpoint cycle N`).
- Tests: `.venv/bin/pytest tests -q -p no:cacheprovider --benchmark-disable -m "not slow"`
  (baseline: **86 passed** in ~3s). Python 3.12 venv.
- Render validation figures: `.venv/bin/python scripts/render_validation_images.py overnight-reports/figs`
- openEMS build (task T1): background process started ~03:00 EST,
  log: `/home/andre/.hermes/cache/scratch/simsuite-overnight/openems-build.log`,
  prefix: `~/.local/openems` (auto-detected by `simsuite/app/config.py`).
  Known risks: `fparser-devel` NOT installed and no sudo; VTK 9.5 vs openEMS
  0.0.36 compatibility; GCC 15 strictness. If the build died and the log is
  incomplete (gateway restart), relaunch:
  `bash scripts/build_openems.sh /home/andre/.local/openems >> <log> 2>&1` in background.
- FDTD API: `simsuite/si/openems_bridge.py` — `OpenEMSProject`: `set_stackup`,
  `add_microstrip_trace`, `add_ground_plane`, `add_port`, `generate_script`,
  `run(python_bin, sim_path)`. Fields: `simsuite/em/` (HDF5/VTK readers +
  `plot_field_slice`). Analytical B-field: `simsuite/app/field_calculator.py`
  (`compute_b_field_from_current` — Biot-Savart, works WITHOUT openEMS).
- Skills with deep project knowledge: `em-simulation-pipeline`, `kicad-development`.
- Photos dir: `overnight-reports/figs/` (commit them; attach the best ones).

## Task queue (work highest-priority non-done task; one focused increment per cycle, ~12 min)

| ID | Task | Acceptance |
|----|------|------------|
| T0 | Setup + baseline | DONE by Hermes at setup (branch, checkpoint, 86/86, figures, build launched) |
| T1 | openEMS+CSXCAD build | `python3 -c "from openEMS import openEMS; from CSXCAD import ContinuousStructure"` works with configured env, or documented blocker + exact sudo command |
| T2 | Finish bootstrapper WIP | deps.py/openems_setup.py/worker_dialog.py/plugin.py/si_panel.py reviewed & coherent; write the missing `tests/test_deps.py`; `test_bootstrapper.py` passes; full suite green |
| T3 | FDTD smoke run (needs T1) | Real openEMS sim via bridge (microstrip + ports) produces S-param/field results; render ≥1 EM field figure |
| T4 | Analytical EM figures | Biot-Savart coreless-current-sensor figures: B magnitude, flux, skin depth, Hall voltage. **Do this even if T1/T3 are blocked — guaranteed EM photos** |
| T5 | Validation refresh | Fresh figures from render_validation_images.py + verify_solver.py + validate_simulations.py numeric summary |
| T6 | Improvement sweep | Small safe improvements, each behind tests. Candidate: dead-code broken stub `build_conductance_matrix_multi()` in `simsuite/pi/native/fast_solver.cpp` (skill says remove or implement — prefer removal or explicit dead-code marking) |
| T7 | Morning report | At first cycle ≥ 07:00 Toronto: summary + git log of the night + best photos (≤6 MEDIA lines) → then self-delete this cron job |

## Cycle protocol

1. `cd /home/andre/dev/source/KiCad_SimSuite`; verify branch; checkpoint uncommitted changes if any.
2. Read `overnight-reports/STATE.json` (tasks, cycle_log, blockers, build status).
3. Check openEMS build (tail log; if done → verify import via `simsuite.app.config`
   `ensure_openems()`; if failed → one diagnosis+fix attempt, else mark blocked
   with the sudo command and move on).
4. Do ONE increment of the current task. Run the test command. Stay green.
5. Commit your files (specific paths, clear message). Never `git add -A` blindly
   if unrelated files changed.
6. If a visual milestone: render/save figures into `overnight-reports/figs/`.
7. Update STATE.json: cycle_log entry (Toronto timestamp, what/Tests/Commit/
   Photos/Blockers), task statuses, `openems.status`. Commit STATE.json too.

## Final response format (delivered to Andre's Telegram, he is asleep)

≤4 lines: cycle #, what you did, test status, next step. Attach a photo ONLY
for visual milestones: `MEDIA:/absolute/path.png` on its own line.
Morning report is the exception: fuller summary + up to 6 photos.
