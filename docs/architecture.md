# Active Speaker Detection Validation Pipeline

## Goal

Build a small, local-first active-speaker-detection pipeline that can run on a Mac M2 with 8 GB RAM and answer one question quickly: is there enough signal in lightweight audio + visual heuristics to justify a heavier ASD investment?

The target is validation, not production inference.

## Constraints

- Python implementation
- local execution on Apple Silicon
- small, realistic dependency surface
- inspectable outputs over model sophistication
- testable core logic even when video runtime dependencies are absent

## Implemented Shape

The repository now follows a split design:

- pure core logic in `src/asd_pipeline` using the Python standard library
- optional OpenCV runtime adapter in `src/asd_pipeline/opencv_runtime.py`
- `ffmpeg` for audio extraction
- `unittest` coverage over the pure logic path

This keeps imports and tests lightweight while still allowing real video runs once OpenCV is installed.

## Pipeline Stages

### 1. Sample Video Frames

- Open the video with OpenCV
- sample at a low fixed rate, default `8 FPS`
- keep only grayscale face crops needed for the heuristic

Reason:

- low enough for CPU-only validation on an 8 GB machine
- enough temporal resolution for coarse speaking activity

### 2. Detect Faces

- run Haar-cascade face detection on sampled grayscale frames

Reason:

- zero separate model-management layer
- acceptable for frontal conversational footage

Known weakness:

- weak on profiles, occlusion, and difficult lighting

### 3. Track Faces

- match detections to active tracks using greedy IoU
- keep tracks alive for a short missed-frame budget
- drop very short tracks as likely noise

Reason:

- deterministic and easy to inspect
- adequate for lightly edited footage

Known weakness:

- identity can drift on crossings or fast motion

### 4. Score Visual Speaking Cues

- resize each face crop to a small fixed grid
- measure frame-to-frame absolute difference inside a mouth-focused region

Reason:

- cheap to compute
- no landmark model required

Known weakness:

- head motion and blur can look like speaking

### 5. Score Audio Activity

- extract mono `16 kHz` PCM audio with `ffmpeg`
- compute centered RMS energy at sampled frame timestamps
- smooth across nearby frames

Reason:

- robust and inexpensive
- gives a useful speech-presence prior

Known weakness:

- does not separate overlapping speakers
- reacts to music and non-speech bursts

### 6. Fuse and Predict

- normalize visual scores within each track
- normalize audio scores across the sampled timeline
- compute a fused score per visible track observation
- emit the highest-scoring track only if it clears an activity threshold and minimum audio gate

Reason:

- simple enough to understand from exported artifacts
- conservative enough to avoid predicting speech in clearly silent frames

## Annotation Model

Annotations are keyed by run-specific `track_id` values produced by the tracker. The workflow is:

1. Run the prototype on a video.
2. Inspect `tracks.json` and `frame_scores.json`.
3. Create intervals for the generated `track_id` values.
4. Re-run with `--annotations`.

Tradeoff:

- `track_id` values are not stable across parameter changes or reruns

That is acceptable for a validation loop because the point is to test whether the heuristic separates visible speakers within a run.

## Output Artifacts

Each run writes:

- `audio.wav`
- `config.json`
- `tracks.json`
- `frame_scores.json`
- `predictions.json`
- `metrics.json` when annotations are supplied

These artifacts matter more than a single score because they expose where the heuristic succeeds or fails.

## Why This Prototype Instead Of A Deep Model

Not chosen for v1:

- neural ASD checkpoints
- landmark stacks
- diarization-style evaluation layers

Reason:

- heavier setup
- higher failure surface
- worse inspectability for an initial feasibility check

The repo should first prove that the data, labeling workflow, and rough signal quality are worth deeper work.

## Expected Performance Envelope

This prototype should be most useful on:

- single-scene conversational clips
- one or a few visible faces
- moderate motion
- limited background music

It will predict poorly on:

- profile faces
- strong camera motion
- fast cuts
- tiny faces
- off-screen speakers
- overlapping speech

## Implementation Plan

### Phase 1. Project Skeleton and Docs

- create Python package structure
- define data classes for detections, tracks, frame scores, predictions, and metrics
- document setup, usage, and annotation format

### Phase 2. Prototype Pipeline

- implement audio extraction with `ffmpeg`
- implement audio RMS feature extraction
- implement frame sampling from video
- implement Haar-cascade face detection
- implement greedy IoU tracker
- implement mouth-motion scoring from track-aligned crops
- implement score fusion and final prediction smoothing
- implement CLI entrypoint

### Phase 3. Validation Logic

- define annotation JSON schema
- score predictions against annotations
- export metrics and machine-readable artifacts

### Phase 4. Tests

- unit test IoU matching and tracker behavior
- unit test audio feature extraction on synthetic waveforms
- unit test mouth-motion scoring on synthetic crops
- unit test fusion and frame-level evaluation

### Phase 5. Tightening Pass

- review obvious thresholding issues
- improve error handling and artifact writing
- keep defaults conservative for local execution

## Non-Goals For This Initial Version

- speaker diarization
- robust identity persistence across scene cuts
- multi-camera support
- real-time streaming
- GPU acceleration
- training a custom ASD model
- production-grade annotation tooling

## Recommended Next Step After Validation

If the heuristic pipeline produces useful signal on representative local videos, the next practical upgrade path is:

1. replace Haar cascades with a stronger face detector
2. replace mouth-motion heuristics with landmarks or a small lip-motion model
3. keep the same artifact and validation interfaces so improvements are measurable
