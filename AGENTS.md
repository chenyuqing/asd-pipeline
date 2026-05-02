# Repository Guidelines

## Project Structure & Module Organization
This repository uses a Python `src` layout. Core package code lives in `src/asd_pipeline/`, including the CLI (`cli.py`), pipeline orchestration (`pipeline.py`), runtime adapters (`opencv_runtime.py`), and pure logic modules such as `audio.py`, `tracking.py`, and `metrics.py`. Tests live in `tests/` and cover the stdlib-first logic path. Design notes and example annotation data live in `docs/`. Treat `outputs/` as generated run artifacts, not source; it is ignored by Git.

## Build, Test, and Development Commands
Create an environment and install the base package:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Install video runtime support when you need OpenCV-backed runs:

```bash
pip install -e '.[video]'
```

Run the CLI directly from source:

```bash
PYTHONPATH=src python3 -m asd_pipeline.cli input.mp4 -o outputs/run-001
```

Run the test suite:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Smoke-check the CLI with:

```bash
PYTHONPATH=src python3 -m asd_pipeline.cli --help
```

## Coding Style & Naming Conventions
Target Python `3.9+`. Use 4-space indentation, type hints, and small focused modules. Follow existing naming patterns: `snake_case` for functions and variables, `PascalCase` for dataclasses and `unittest.TestCase` classes, and `test_*.py` for test files. Keep the pure logic path lightweight and stdlib-first; optional video dependencies should stay isolated behind runtime adapters. No formatter or linter is configured in the repository, so match the surrounding style closely.

## Testing Guidelines
Write tests with `unittest` and prefer synthetic inputs over heavyweight video fixtures. Keep new tests under `tests/` and name methods descriptively, for example `test_run_samples_prototype_picks_the_track_with_visual_and_audio_agreement`. Add or update tests for changes to tracking, scoring, metrics, or CLI behavior.

## Commit & Pull Request Guidelines
There is no established commit history yet, so use short imperative commit subjects such as `Add audio gate coverage for silent frames`. Keep commits scoped to one change. For pull requests, include the problem statement, the commands you ran, and any relevant artifact paths under `outputs/`. Include screenshots only when a visualization or overlay change affects rendered output.
