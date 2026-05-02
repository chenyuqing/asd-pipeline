# ASD Research Report

## Current Status

The repository can now run end-to-end on local clips with `mediapipe`, `opencv-cascade`, and a simple `hybrid` fallback mode. On the `60s-120s` slice from `01.mp4`, overlay inspection and run statistics showed that detector choice matters, but it is not the main bottleneck.

The decisive finding came from evaluating the current ASD logic on a UniTalk-ASD sample with known face tracks. That removes detector and tracker noise from the measurement and isolates the speaking-decision logic itself.

## What We Measured

A UniTalk-ASD sample under `~/Downloads/val-asd-1` was parsed and summarized with:

- [scripts/analyze_unitalk_sample.py](/Users/lay/Documents/vibe-coding/huayang/asd-pipeline/scripts/analyze_unitalk_sample.py)
- [scripts/evaluate_unitalk_track_asd.py](/Users/lay/Documents/vibe-coding/huayang/asd-pipeline/scripts/evaluate_unitalk_track_asd.py)

The sample contains one clip (`6U6MBKqK_6s`), `27,740` frame-level rows, `457` face-track entities, and binary labels `SPEAKING_AUDIBLE` / `NOT_SPEAKING`.

On the first `5,000` rows, the current rule-based ASD logic reached:

- Accuracy: `0.6640`
- Precision: `0.2394`
- Recall: `0.4817`
- F1: `0.3198`

These results are stored in [metrics.json](/Users/lay/Documents/vibe-coding/huayang/asd-pipeline/outputs/unitalk_6U6MBKqK_6s_eval_5k/metrics.json).

An additional inference-only context scoring pass was also tested. It did not improve the track-level ASD result enough to justify further heuristic complexity:

- baseline current-rule F1: `0.3198`
- context-aware current-rule F1: `0.2089`
- baseline best fused-threshold F1: `0.3366`
- context-aware best fused-threshold F1: `0.3289`

These results are stored in [metrics.json](/Users/lay/Documents/vibe-coding/huayang/asd-pipeline/outputs/unitalk_6U6MBKqK_6s_eval_5k_context/metrics.json).

## Main Conclusion

The core ASD logic is the bottleneck.

This conclusion is robust because the UniTalk evaluation already assumes known face tracks. In other words, the poor F1 is not caused by face detection or tracking. It comes from the current heuristic design:

- visual cue = mouth-region frame difference
- audio cue = local RMS energy
- fusion = hand-tuned weighted sum plus threshold gate

That logic is too weak compared with modern ASD systems.

The failed context-scoring experiment is important: it shows that more heuristic layering is not a reliable path forward. The repo should stop spending iterations on hand-designed fusion tweaks and move to a pretrained or learned track-level ASD model.

## SOTA Direction

Recent strong ASD models such as TalkNet, LoCoNet, and GateFusion follow a common structure:

1. operate on known face tracks rather than raw frames
2. encode short audio windows with learned features
3. encode face or lip crop sequences with learned temporal visual features
4. fuse audio and visual streams with cross-modal attention or gated fusion
5. model long-term intra-speaker context and short-term inter-speaker context

LoCoNet is the clearest architectural reference for the next version. GateFusion is a useful reference for stronger fusion logic on more realistic datasets beyond AVA.

## Machine Constraints

The target machine is an Apple Silicon Mac with an M2 chip and `8 GB` unified memory. In the current `.venv311` environment:

- `torch` is installed
- `torch.backends.mps.is_built()` is `True`
- `torch.backends.mps.is_available()` is `False`

That means the practical near-term path is CPU-first or very lightweight inference, not a large custom training run.

## Deployment Choice

For this machine and project state, the most pragmatic ranking is:

1. `LR-ASD` first
2. `TalkNet-ASD` second
3. defer `LoCoNet` and newer heavy research code until a lighter inference path is proven

`LR-ASD` is the preferred first integration target because it is explicitly lightweight, has a lower memory-risk profile on `8 GB` hardware, and is more realistic to run CPU-first if MPS remains unavailable.

## Integration Decision

`LR-ASD` has now been validated on local clips on the target machine:

- the `20s` clip `01_80s_to_100s.mp4`
- the full `60s` clip `01_60s_to_120s.mp4`

Both runs completed successfully on CPU, and the visual output quality is clearly better than the repository's heuristic pipeline. The output video for the full clip is:

- [video_out.mp4](/Users/lay/Documents/vibe-coding/huayang/asd-pipeline/outputs/lrasd_demo/01_60s_to_120s/pyavi/video_out.mp4)

This is enough evidence to make a repository-level decision:

1. `LR-ASD` becomes the main ASD path.
2. The old heuristic pipeline (`opencv` / `mediapipe` / `hybrid`) is no longer the primary direction.
3. Future work should focus on formalizing LR-ASD integration and normalizing its outputs into the repository artifact format.

## Recommended Next Step

Do not spend the next iteration tuning detector details.

Instead, replace the heuristic ASD core with `LR-ASD` as the pretrained mainline:

1. integrate `LR-ASD` inference first
2. run it on short local clips with downscaled inputs and chunked execution
3. compare its outputs against the current heuristic pipeline and local overlays
4. only if that works, consider `TalkNet-ASD` as a second baseline
5. defer custom learned training or heavy LoCoNet-style replication until pretrained inference is stable

Only after that baseline is working should the detector/tracker be reintroduced for full end-to-end evaluation.
