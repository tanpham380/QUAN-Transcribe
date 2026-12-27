---
name: validate
description: Run the Python validation gate (ruff check, ruff format --check, pytest) and report the results without fixing anything. Use when asked to validate, lint, verify, or run tests.
---

# Validate (Python)

Run the repository's Python validation gate and report results. Do not edit files unless asked.

Use `uv run` when available; otherwise use `.venv-test/bin/`. Run in order:

```bash
ruff check app tests scripts
ruff format --check app tests scripts
pytest
```

(`quan_transcribe/` is excluded from `ruff` in `pyproject.toml`; do not add it.)

Report:

1. **Lint (`ruff check`)** — pass/fail with each finding (`file:line`, rule, message).
2. **Format (`ruff format --check`)** — pass/fail with files needing formatting.
3. **Tests (`pytest`)** — pass/fail/skip counts and full assertion output for any failure.

Notes:

- Default tests need no GPU, no network, and no model download (use a fake `Transcriber` double). If a unit test tries to download weights or allocate CUDA, report that as a test bug.
- If `app/` or `tests/` does not exist yet (mid-rebuild), state clearly which target paths are missing instead of reporting a silent pass.
