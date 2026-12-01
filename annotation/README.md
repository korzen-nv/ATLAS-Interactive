# Agent-operated annotation

The headless service and viewer use the existing CUTIE/RITM and SAM 3.1 adapters.
The desktop application remains separate. One active session and one serialized
inference worker are supported. Images and weights stay local.

## Launch in this worktree

```bash
cd /media/pkorzeniowsk/DEV/atlas/ATLAS-Interactive-Worktrees/agent-annotation
./.venv/bin/python -m annotation.server
```

Open <http://127.0.0.1:8776>. The service binds only to loopback. Port 8765 was
already occupied by an unrelated application and was left untouched. Override
`--source`, `--runs`, and `--port` when running elsewhere.

This worktree links to the original model environment and weights. Dependencies
for a different existing model environment are listed in
`annotation/requirements.txt` (`uv pip install -r annotation/requirements.txt`).
Do not blindly sync the inherited environment: the root project still references
an unavailable local SAM checkout at `/home/pkorzeniowsk/Projects/sam3/sam3`.
The installed SAM package works; no model dependency pins were changed. On this
host the system `uv` launcher also fails in snap-confine, so the launch above
uses the existing interpreter directly.

## Agent commands

```bash
./.venv/bin/python -m annotation.cli open example-agent --clip episode_000000.mp4 --backend cutie
./.venv/bin/python -m annotation.cli inspect 0 --kind raw --scale 0.5
./.venv/bin/python -m annotation.cli edit 0 --revision 0 --class-id 2 --points '[[1500,800]]'
./.venv/bin/python -m annotation.cli inspect 0
./.venv/bin/python -m annotation.cli commit 0 --revision 1
./.venv/bin/python -m annotation.cli propagate 0 --revision 2 --end 20
./.venv/bin/python -m annotation.cli status
./.venv/bin/python -m annotation.cli review 0 20
```

Use the actual returned revision for each subsequent mutation. A stale command
returns HTTP 409; inspect the current image and retry intentionally. Never blindly
retry edits with a newer revision. Coordinates are full-resolution `(x,y)` with
origin at the top left, regardless of viewer zoom. Inspect with
`--crop x0,y0,x1,y1` for a half-open crop; returned metadata gives the offset and
source pixels per output pixel. Exports contain absolute local file paths suitable
for inline display in chat.

`edit --negative` removes from the explicit class, not the class under the cursor.
`--kind polygon` fills a closed polygon; `--kind brush --radius 10` paints a stroke.
A negative brush or polygon erases only the selected class. `undo` restores the
previous mask and resets the click predictor. Switching frames/classes and reopening
also resets click refinement to the saved hard mask. Click history is recorded;
GPU predictor caches are not serialized.

`pause` finishes the in-flight frame; `resume` starts from the last completed frame.
Propagation excludes the seed frame and includes the destination, in either
direction. Accepted anchors are preserved. Editing invalidates generated masks
whose propagation dependencies include the corrected frame; they remain visible as **stale** until explicitly
regenerated. Committing an anchor incorporates it into model memory, and each new
propagation interval rebuilds accepted anchor memory before seeding its start.
This is deterministic session behavior, not an assertion of desktop-run equivalence.

Use `review-note FRAME --revision N --verdict unresolved --notes '...'` to record a
visual judgment. Contact-sheet exports alone do not count as confirmed visual
review. `acceptable` and `needs_correction` are also supported. An accepted anchor
is an operator decision, not a model quality guarantee.

The Python `annotation.client.Client` provides the same API and a bounded `wait()`.
HTTP schemas are available at <http://127.0.0.1:8776/docs>. `save` checkpoints the
session; `open` with the same name, clip and backend restores it. Runtime inference
state is reconstructed lazily from the last saved trace. New names start with empty
masks; source annotations/global memory are never loaded automatically.

## Viewer

The viewer shows raw and overlaid frames, class colors, annotation status, frame
navigation, zoom, opacity, click marks, editing tools, anchors, jobs and action history.
Browser edits pause the worker. If it advanced since the displayed revision, the
viewer refreshes and asks you to repeat the edit. Pause/resume and undo use the
same worker as the agent. The separate evaluation panel reads frozen references;
ordinary image exports never include references.

## Storage and evaluation

All outputs are in `agent_runs/` in this worktree:

- `baseline/`: original commit, working-tree patch, source hashes and audit evidence.
- `references/`: independent read-only copies and SHA-256 manifest of 18,000 masks.
- `sessions/NAME/`: session metadata, immutable indexed mask revisions, review exports,
  model hashes, actions and the latest inference trace.
- `evaluation-report.md`: measured validation/evaluation results and limitations.

Reference source masks are never rewritten. Legacy masks are remapped explicitly
when seeded/scored. Evaluation merges gallbladder subdivisions, fat variants,
other-tissue variants, all instrument/shaft/clip/endobag types, and
explicit/implicit background into the common ontology. Legacy generic instruments cannot reliably distinguish a blue tool cover from the
rest of the instrument; the shared score therefore groups IDs 20–28. It cannot
validate new subclasses against legacy annotations.

```bash
./.venv/bin/python -m annotation.evaluate agent_runs/sessions/NAME \
  --manifest agent_runs/references/manifest.json --clip 3
./.venv/bin/python -m annotation.references --verify agent_runs/references/manifest.json
./.venv/bin/python -m annotation.replay agent_runs/sessions/NAME/session.json new-replay-name
./.venv/bin/python -m unittest
```

Scoring defaults to every stored, non-stale prediction; missing frames are reported
as coverage rather than treated as background. Both-absent class/frame pairs are
excluded, false appearances are counted, and boundary F-score uses a Euclidean
three-pixel tolerance at native resolution. Macro scores average per-class means.
Use `--stride` only when explicitly reporting sampled coverage.

Action replay reproduces recorded edits and intervals without a vision API. It is
not an unattended annotation agent. The active chat supplies visual interpretation;
the service performs model inference and keeps state. The initial held-out benchmark
covers frames 0–100 on clips 3 and 4, with the same 20-frame schedule and at most 20
edits per reviewed frame. Full-clip and independent-surgery quality remain unqualified.
Replay exports contact sheets but does not copy visual judgments as new observations.
The recorded comparison is exploratory, not fully blinded: reference-derived previews
were visible earlier in the chat. See `agent_runs/evaluation-report.md` for measured
agreement, protocol limitations and unresolved cases.

SAM 3.1 has additional checks for malformed/exhausted tracker output and explicit
empty anchors. First clicks into an empty class do not supply a strongly negative
empty-mask prompt. The adapter explicitly sets evaluation mode: the standalone SAM
builder otherwise leaves training behavior enabled and produces different masks on
replay. Headless sessions use an eight-frame lazy cache with bit-identical
native SAM preprocessing, avoiding whole-video loader threads surviving a session
switch. Desktop loading retains its existing behavior.
