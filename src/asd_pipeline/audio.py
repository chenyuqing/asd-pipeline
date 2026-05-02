from math import sqrt
from pathlib import Path
from typing import List, Sequence, Tuple
import struct
import subprocess
import wave


def extract_audio_to_wav(video_path: Path, wav_path: Path, sample_rate: int) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-acodec",
        "pcm_s16le",
        str(wav_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "ffmpeg audio extraction failed")


def load_wav_mono16(wav_path: Path) -> Tuple[int, List[float]]:
    with wave.open(str(wav_path), "rb") as handle:
        channel_count = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frame_count = handle.getnframes()
        payload = handle.readframes(frame_count)

    if channel_count != 1:
        raise ValueError(f"expected mono WAV, received {channel_count} channels")
    if sample_width != 2:
        raise ValueError(f"expected 16-bit PCM WAV, received sample width {sample_width}")

    samples = [sample[0] / 32768.0 for sample in struct.iter_unpack("<h", payload)]
    return sample_rate, samples


def rms_for_timestamps(
    samples: Sequence[float],
    sample_rate: int,
    timestamps_s: Sequence[float],
    window_ms: int,
) -> List[float]:
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    half_window = max(1, int(sample_rate * window_ms / 2000.0))
    sample_count = len(samples)
    scores: List[float] = []
    for timestamp_s in timestamps_s:
        center_index = int(round(timestamp_s * sample_rate))
        start_index = max(0, center_index - half_window)
        end_index = min(sample_count, center_index + half_window)
        if end_index <= start_index:
            scores.append(0.0)
            continue
        squared_sum = 0.0
        window_size = end_index - start_index
        for index in range(start_index, end_index):
            squared_sum += float(samples[index]) * float(samples[index])
        scores.append(sqrt(squared_sum / window_size))
    return scores


def moving_average(values: Sequence[float], radius: int) -> List[float]:
    if radius <= 0:
        return [float(value) for value in values]
    smoothed: List[float] = []
    for index in range(len(values)):
        start_index = max(0, index - radius)
        end_index = min(len(values), index + radius + 1)
        window = values[start_index:end_index]
        smoothed.append(sum(window) / len(window))
    return smoothed
