# Contributing

## Quick start (reproduce the 3-seed panel @ 4k)
See `README.md` and `scripts/run_panel_4k.sh`.

## Dev environment notes
- We use `uv` for dependency management.
- On Arch systems with system `torch-cuda`, a practical setup is:
  - `uv venv --python /usr/bin/python --system-site-packages`
  - `uv sync`
- If you do not have system torch, install torch for your platform into the venv before running.

## How to add a new task
- Implement task generator + encoder under `src/bihmoe/tasks/`.
- Add English renderers under `src/bihmoe/render/english.py`.
- Add a config under `configs/`.
- Run the panel script and paste KEYLINEs into `docs/preliminary_results.md` (new section).

## Output conventions
- Training logs print `KEYLINE ...` lines for grep-friendly tracking.
- Avoid shell snippets that can kill interactive terminals (no `set -euo pipefail` in paste blocks).

## Style
- Keep changes small and reviewable.
- Prefer config-level experimentation; keep architectural changes behind knobs.
