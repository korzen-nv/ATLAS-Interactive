# Upstream desktop integration — review handoff

The uncommitted merge is in
`/media/pkorzeniowsk/DEV/atlas/ATLAS-Interactive-Worktrees/merge-upstream-main`, on
`integration/upstream-main-2026-11-30`, with local parent `88e37f1` and upstream parent
`16f64da113ee1a3cdd5ee215d489eaafb9fbba23`. Fetch confirmed that upstream had not advanced
beyond the approved plan. No commit or push was made.

## Delivered behavior

- Retained the backend factory, CUTIE/SAM adapters, CUDA/Triton/TensorRT paths, editing
  tools, visualization modes, and byte-identical surgical palette (explicit background 30).
- Fixed departing-frame saves, partial annotations, blank seeds, and canonical channel
  mapping even when all 30 objects were registered in a different order. Kept sensory
  initialization and the existing mask/probability undo stack; added polygon-point undo.
- Added per-class/all-class manual locks. All desktop mutation routes preserve existing
  locked pixels and cannot add locked-class pixels. Propagation bypasses locks; saved
  mask versions remain accessible.
- Added `overlay+numbers`, using shared connected-component placement/rasterization for
  CPU exports and the transparent OpenGL label layer. Components below 20 pixels are
  ignored; numbering runs only for displayed frames in this mode.
- Consolidated workspace selection, filtered unreadable imports, and added the source
  picker and Load new source action. Candidate validation precedes release, pending edits
  and writes are drained, backends/runtime are recreated, and failed initialization
  reopens the previous source/frame/version with an inference-memory-reset notice.
- Added explicit idempotent resource shutdown, SAM loader/generator cleanup, ordered
  writes to the same output, startup feedback, crash logging/dialogs, and append-only
  `history.jsonl`. Existing history files and annotation palettes are not migrated.
- Updated README/usage documentation. Upstream Windows installer files are retained and
  explicitly marked unqualified for this branch's additional dependencies.

## Verification

The original 27 tests passed before implementation. The final suite passes **55 tests**,
including numerical CUDA/Triton tests and desktop regressions. `tests/__init__.py` now
makes the documented default unittest command discover the tests (previously it ran 0).

```bash
QT_QPA_PLATFORM=offscreen \
  /media/pkorzeniowsk/DEV/atlas/ATLAS-Interactive/.venv/bin/python -m unittest -v
```

Desktop coverage includes manual mutation routes, overlapping locked pixels, locked
negative-click targets, undo across frames, unfinished polygons/brushes, propagation
bypassing locks, bulk clearing, mask-version navigation, cancellation/invalid sources,
mixed/different frame dimensions and counts, repeated switches, same-workspace pending
edits, failed writes, backend-failure recovery, startup callbacks, stale startup timers,
and joined save/preload workers. Lifecycle doubles cover CUTIE and SAM 2/3/3.1 selections
and SAM generator/loader cleanup.

Real **CUTIE, configured SAM 2, SAM 3, and SAM 3.1 all passed**: propagate a three-frame
source at 360×640, reload weights while switching to a three-frame source at 480×640,
propagate again, verify output shape and joined old save workers. These are runtime and
lifecycle smoke tests, not anatomical-quality or full-video qualification. SAM 3 resolved
its required base video model through its existing loader. The smoke driver required a
Hydra reset between independent backend configurations; this was a harness correction.

OpenGL (NVIDIA renderer/CUDA interop) and CPU previews were inspected visually. Launcher
workspace-initialization-only mode and no-argument picker cancellation exited cleanly.
The crash hook was exercised with a synthetic exception and produced both log and dialog.
Python compilation and `git diff --check` pass. There are no unresolved merge conflicts.

## Matched CUTIE profiling

RTX PRO 6000 Blackwell; CUDA/AMP; default TensorRT setup and auto readout;
`max_internal_size=1080`, display skip 16, 20-second auto-pause limit. Each revision used
the identical **first 180 frames** of the standard `episode_000001.mp4` workspace in a
separate disposable workspace. Before every run, only the copied `0000000.png` seed was
retained. Original images were read through links; original annotations were never reset.
One warmup was discarded, followed by three measured runs per configuration, sequentially.
The initial exploratory baseline overlapped test execution and was excluded before
collecting this matched comparison.

| Configuration | Model median, ms/step | Desktop propagation median, s | Wall delta |
| --- | ---: | ---: | ---: |
| Baseline `88e37f1` | 29.1926 | 6.8844 | — |
| Merged, locks/numbers disabled | 29.1609 | 6.9212 | +0.54% |
| Merged, numbered overlay | 29.2028 | 7.8003 | +12.70% versus merged |

Model time changes by −0.11% with numbering disabled; neither disabled-mode measure
exceeds the 5% investigation threshold. Numbering adds 0.879 seconds to this workload's
median desktop wall time. Each run processed 179 propagated frames plus the seed; model
averages include all 180 steps. Desktop wall time includes the seed, propagation call,
and post-run uncertainty update. All **180 PNG masks are byte-identical** between the
final baseline and merged runs.

Measured wall seconds, in run order:

- Baseline: 6.8250, 6.8844, 6.9161.
- Merged: 6.9212, 6.8718, 6.9379.
- Numbers: 7.8003, 7.8710, 7.7769.

## Review evidence

- [OpenGL numbers and class locks](figures/upstream-integration/desktop-opengl.png)
- [CPU numbers and class locks](figures/upstream-integration/desktop-cpu.png)
- [Switched source](figures/upstream-integration/source-switch.png)
- [Startup feedback](figures/upstream-integration/startup.png)
- [Source picker](figures/upstream-integration/source-picker.png)
- [Synthetic crash dialog](figures/upstream-integration/crash-dialog.png)

Raw local evidence and executable smoke/profiling drivers are retained under
`.validation/` (ignored): `all-tests.log`, `desktop-tests.log`, `desktop-{cpu,gl}.log`,
`startup-{init-only,picker}.log`, `crash-smoke.log`, `real-backends.log`, `real-sam.log`,
`profile-{clean-baseline,merged,numbers}.log`, and each profiling workspace's
`measurements.json`. The baseline source archive is `.validation/baseline/`.

The original repository, separate annotation worktree, datasets, source masks, and
checkpoints were preserved. Validation used the existing sibling virtual environment;
no environment synchronization or package replacement was performed. Windows installation
and platforms other than this Linux/NVIDIA desktop remain unqualified.
