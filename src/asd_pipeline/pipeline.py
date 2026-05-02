from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from .audio import extract_audio_to_wav, load_wav_mono16, moving_average, rms_for_timestamps
from .config import PrototypeConfig
from .metrics import evaluate_predictions, load_annotations
from .models import (
    CandidateScore,
    FrameSample,
    FrameScore,
    FrameStamp,
    Prediction,
    RunArtifacts,
    Track,
)
from .scoring import apply_audio_gain, normalize_visual_track_scores, relative_competition_scores, visual_context_score
from .tracking import build_tracks
from .utils import dump_json, minmax_scale


def run_samples_prototype(
    frames: Iterable[FrameSample],
    audio_scores: Sequence[float],
    config: Optional[PrototypeConfig] = None,
) -> RunArtifacts:
    prototype_config = config or PrototypeConfig()
    build_result = build_tracks(frames, prototype_config)
    if len(audio_scores) != len(build_result.timeline):
        raise ValueError("audio_scores must align 1:1 with sampled frames")
    smoothed_audio_scores = moving_average(audio_scores, prototype_config.audio_smoothing_radius)
    return _assemble_run(
        timeline=build_result.timeline,
        tracks=build_result.tracks,
        audio_scores=smoothed_audio_scores,
        config=prototype_config,
        metrics=None,
    )


def run_video_prototype(
    video_path: Path,
    output_dir: Path,
    annotations_path: Optional[Path] = None,
    config: Optional[PrototypeConfig] = None,
) -> RunArtifacts:
    prototype_config = config or PrototypeConfig()
    output_dir.mkdir(parents=True, exist_ok=True)

    from .opencv_runtime import build_frame_samples

    runtime_metadata: Dict[str, object] = {}
    build_result = build_tracks(
        build_frame_samples(video_path, prototype_config, runtime_metadata=runtime_metadata),
        prototype_config,
    )

    wav_path = output_dir / "audio.wav"
    extract_audio_to_wav(video_path, wav_path, sample_rate=prototype_config.audio_sample_rate)
    sample_rate, audio_samples = load_wav_mono16(wav_path)
    timestamps = [stamp.timestamp_s for stamp in build_result.timeline]
    audio_scores = rms_for_timestamps(
        audio_samples,
        sample_rate=sample_rate,
        timestamps_s=timestamps,
        window_ms=prototype_config.audio_window_ms,
    )
    smoothed_audio_scores = moving_average(audio_scores, prototype_config.audio_smoothing_radius)

    metrics = None
    artifacts = _assemble_run(
        timeline=build_result.timeline,
        tracks=build_result.tracks,
        audio_scores=smoothed_audio_scores,
        config=prototype_config,
        metrics=metrics,
        runtime_metadata=runtime_metadata,
    )
    if annotations_path is not None:
        annotations = load_annotations(annotations_path)
        artifacts.metrics = evaluate_predictions(artifacts.predictions, annotations)

    write_artifacts(output_dir, artifacts)
    return artifacts


def write_artifacts(output_dir: Path, artifacts: RunArtifacts) -> None:
    dump_json(output_dir / "config.json", {"config": artifacts.config})
    dump_json(
        output_dir / "tracks.json",
        {
            "tracks": [track.to_dict() for track in artifacts.tracks],
        },
    )
    dump_json(
        output_dir / "frame_scores.json",
        {
            "frames": [frame_score.to_dict() for frame_score in artifacts.frame_scores],
        },
    )
    dump_json(
        output_dir / "predictions.json",
        {
            "predictions": [prediction.to_dict() for prediction in artifacts.predictions],
        },
    )
    if artifacts.metrics is not None:
        dump_json(output_dir / "metrics.json", artifacts.metrics)


def _assemble_run(
    timeline: Sequence[FrameStamp],
    tracks: Sequence[Track],
    audio_scores: Sequence[float],
    config: PrototypeConfig,
    metrics: Optional[Dict[str, float]],
    runtime_metadata: Optional[Dict[str, object]] = None,
) -> RunArtifacts:
    config_payload = config.to_dict()
    if runtime_metadata:
        config_payload["runtime"] = dict(runtime_metadata)
    audio_scores_normalized = minmax_scale(audio_scores)
    candidates_by_frame: Dict[int, List[CandidateScore]] = {}
    observations_by_key = {}

    for track in tracks:
        visual_scores_normalized = normalize_visual_track_scores(
            [observation.visual_score for observation in track.observations]
        )
        for observation, visual_score_normalized in zip(track.observations, visual_scores_normalized):
            observations_by_key[(track.track_id, observation.frame_index)] = observation
            observation.visual_score_normalized = visual_score_normalized
            observation.audio_score = audio_scores[observation.frame_index]
            observation.audio_score_normalized = audio_scores_normalized[observation.frame_index]
            candidate = CandidateScore(
                track_id=track.track_id,
                bbox=observation.bbox,
                visual_score=observation.visual_score,
                visual_score_normalized=observation.visual_score_normalized,
                audio_score=observation.audio_score,
                audio_score_normalized=observation.audio_score_normalized,
                fused_score=0.0,
            )
            candidates_by_frame.setdefault(observation.frame_index, []).append(candidate)

    frame_scores: List[FrameScore] = []
    predictions: List[Prediction] = []
    for stamp in timeline:
        frame_candidates = candidates_by_frame.get(stamp.frame_index, [])
        relative_scores = relative_competition_scores(
            candidate.visual_score_normalized for candidate in frame_candidates
        )
        candidates: List[CandidateScore] = []
        for candidate, relative_score in zip(frame_candidates, relative_scores):
            context_score = visual_context_score(
                visual_track_score=candidate.visual_score_normalized,
                relative_competition_score=relative_score,
            )
            fused_score = apply_audio_gain(
                base_score=context_score,
                audio_score_normalized=candidate.audio_score_normalized,
            )
            observation = observations_by_key.get((candidate.track_id, stamp.frame_index))
            if observation is not None:
                observation.fused_score = fused_score
            candidates.append(
                CandidateScore(
                    track_id=candidate.track_id,
                    bbox=candidate.bbox,
                    visual_score=candidate.visual_score,
                    visual_score_normalized=candidate.visual_score_normalized,
                    audio_score=candidate.audio_score,
                    audio_score_normalized=candidate.audio_score_normalized,
                    fused_score=fused_score,
                )
            )
        candidates.sort(key=lambda candidate: candidate.fused_score, reverse=True)
        winning_track_id = None
        winning_score = 0.0
        if candidates:
            best_candidate = candidates[0]
            if (
                best_candidate.fused_score >= config.active_threshold
                and best_candidate.audio_score_normalized >= config.min_audio_gate
            ):
                winning_track_id = best_candidate.track_id
                winning_score = best_candidate.fused_score
        frame_scores.append(
            FrameScore(
                frame_index=stamp.frame_index,
                timestamp_s=stamp.timestamp_s,
                candidates=candidates,
                winning_track_id=winning_track_id,
                winning_score=winning_score,
            )
        )
        predictions.append(
            Prediction(
                frame_index=stamp.frame_index,
                timestamp_s=stamp.timestamp_s,
                active_track_id=winning_track_id,
                score=winning_score,
            )
        )

    return RunArtifacts(
        config=config_payload,
        timeline=list(timeline),
        tracks=list(tracks),
        frame_scores=frame_scores,
        predictions=predictions,
        metrics=metrics,
    )
