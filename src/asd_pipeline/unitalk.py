from __future__ import annotations

import csv
import io
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List
import wave
import zipfile

import cv2  # type: ignore
import numpy as np
import torch
import torch.nn.functional as F


UNITALK_COLUMNS = [
    "clip_id",
    "frame_timestamp",
    "x1",
    "y1",
    "x2",
    "y2",
    "label",
    "entity_id",
    "label_id",
    "sample_id",
]


@dataclass(frozen=True)
class UniTalkRow:
    clip_id: str
    frame_timestamp: float
    x1: float
    y1: float
    x2: float
    y2: float
    label: str
    entity_id: str
    label_id: int
    sample_id: str


@dataclass
class UniTalkSequence:
    entity_id: str
    clip_id: str
    timestamps_s: torch.Tensor
    visual: torch.Tensor
    audio: torch.Tensor
    labels: torch.Tensor


def load_unitalk_rows(csv_path: Path, max_rows: int = 0) -> List[UniTalkRow]:
    rows: List[UniTalkRow] = []
    with csv_path.open(newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if not row:
                continue
            if len(row) != len(UNITALK_COLUMNS):
                raise ValueError(f"unexpected row width {len(row)} in {csv_path}")
            rows.append(
                UniTalkRow(
                    clip_id=row[0],
                    frame_timestamp=float(row[1]),
                    x1=float(row[2]),
                    y1=float(row[3]),
                    x2=float(row[4]),
                    y2=float(row[5]),
                    label=row[6],
                    entity_id=row[7],
                    label_id=int(row[8]),
                    sample_id=row[9],
                )
            )
            if max_rows > 0 and len(rows) >= max_rows:
                break
    if not rows:
        raise ValueError(f"no rows found in {csv_path}")
    return rows


def build_unitalk_sequences(
    sample_dir: Path,
    max_rows: int = 0,
    image_size: int = 48,
    audio_time_bins: int = 16,
    audio_freq_bins: int = 32,
    audio_window_s: float = 0.32,
    n_fft: int = 256,
    hop_length: int = 64,
) -> List[UniTalkSequence]:
    csv_files = sorted(sample_dir.glob("*.csv"))
    if len(csv_files) != 1:
        raise ValueError(f"expected exactly one CSV file in {sample_dir}")
    rows = load_unitalk_rows(csv_files[0], max_rows=max_rows)

    rows_by_entity: Dict[str, List[UniTalkRow]] = defaultdict(list)
    for row in rows:
        rows_by_entity[row.entity_id].append(row)
    for entity_rows in rows_by_entity.values():
        entity_rows.sort(key=lambda item: item.frame_timestamp)

    video_zip_path = next(sample_dir.joinpath("clips_videos").glob("*.zip"))
    audio_zip_path = next(sample_dir.joinpath("clips_audios").glob("*.zip"))
    with zipfile.ZipFile(video_zip_path) as video_zip, zipfile.ZipFile(audio_zip_path) as audio_zip:
        image_index = _build_image_index(video_zip)
        sequences: List[UniTalkSequence] = []
        for entity_id, entity_rows in sorted(rows_by_entity.items()):
            clip_id = entity_rows[0].clip_id
            audio_member = f"{clip_id}/{entity_id}.wav"
            if audio_member not in audio_zip.namelist():
                continue
            sample_rate, audio_samples = _load_wav_from_zip(audio_zip, audio_member)
            start_s = entity_rows[0].frame_timestamp

            timestamps = []
            visual_frames = []
            audio_frames = []
            labels = []
            for row in entity_rows:
                member_name = image_index[entity_id][f"{row.frame_timestamp:.2f}"]
                image = _load_gray_image_from_zip(video_zip, member_name)
                visual_frames.append(_visual_tensor_from_image(image, image_size=image_size))
                local_timestamp = row.frame_timestamp - start_s
                audio_frames.append(
                    _audio_tensor_for_timestamp(
                        samples=audio_samples,
                        sample_rate=sample_rate,
                        timestamp_s=local_timestamp,
                        window_s=audio_window_s,
                        freq_bins=audio_freq_bins,
                        time_bins=audio_time_bins,
                        n_fft=n_fft,
                        hop_length=hop_length,
                    )
                )
                timestamps.append(row.frame_timestamp)
                labels.append(1.0 if row.label == "SPEAKING_AUDIBLE" else 0.0)

            sequences.append(
                UniTalkSequence(
                    entity_id=entity_id,
                    clip_id=clip_id,
                    timestamps_s=torch.tensor(timestamps, dtype=torch.float32),
                    visual=torch.stack(visual_frames, dim=0),
                    audio=torch.stack(audio_frames, dim=0),
                    labels=torch.tensor(labels, dtype=torch.float32),
                )
            )
    if not sequences:
        raise ValueError(f"no sequences built from {sample_dir}")
    return sequences


def split_sequences_by_entity(
    sequences: List[UniTalkSequence],
    val_modulo: int = 5,
) -> tuple[List[UniTalkSequence], List[UniTalkSequence]]:
    if val_modulo <= 1:
        raise ValueError("val_modulo must be > 1")
    train_sequences: List[UniTalkSequence] = []
    val_sequences: List[UniTalkSequence] = []
    for index, sequence in enumerate(sorted(sequences, key=lambda item: item.entity_id)):
        if index % val_modulo == 0:
            val_sequences.append(sequence)
        else:
            train_sequences.append(sequence)
    if not train_sequences or not val_sequences:
        raise ValueError("sequence split produced an empty train or val set")
    return train_sequences, val_sequences


def collate_unitalk_sequences(batch: List[UniTalkSequence]) -> Dict[str, torch.Tensor]:
    lengths = [sequence.labels.shape[0] for sequence in batch]
    max_length = max(lengths)
    batch_size = len(batch)
    visual_shape = batch[0].visual.shape[1:]
    audio_shape = batch[0].audio.shape[1:]

    visual = torch.zeros((batch_size, max_length, *visual_shape), dtype=torch.float32)
    audio = torch.zeros((batch_size, max_length, *audio_shape), dtype=torch.float32)
    labels = torch.zeros((batch_size, max_length), dtype=torch.float32)
    mask = torch.zeros((batch_size, max_length), dtype=torch.bool)

    for index, sequence in enumerate(batch):
        length = sequence.labels.shape[0]
        visual[index, :length] = sequence.visual
        audio[index, :length] = sequence.audio
        labels[index, :length] = sequence.labels
        mask[index, :length] = True

    return {
        "visual": visual,
        "audio": audio,
        "labels": labels,
        "mask": mask,
        "lengths": torch.tensor(lengths, dtype=torch.long),
    }


def _build_image_index(archive: zipfile.ZipFile) -> Dict[str, Dict[str, str]]:
    index: Dict[str, Dict[str, str]] = defaultdict(dict)
    for member_name in archive.namelist():
        if not member_name.lower().endswith(".jpg"):
            continue
        member_path = Path(member_name)
        entity_id = member_path.parent.name
        timestamp_key = member_path.stem
        index[entity_id][timestamp_key] = member_name
    return index


def _load_wav_from_zip(archive: zipfile.ZipFile, member_name: str) -> tuple[int, np.ndarray]:
    payload = archive.read(member_name)
    with wave.open(io.BytesIO(payload), "rb") as handle:
        channel_count = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frame_count = handle.getnframes()
        raw_frames = handle.readframes(frame_count)
    if channel_count != 1:
        raise ValueError(f"expected mono wav, got {channel_count}")
    if sample_width != 2:
        raise ValueError(f"expected 16-bit wav, got {sample_width}")
    samples = np.frombuffer(raw_frames, dtype="<i2").astype(np.float32) / 32768.0
    return sample_rate, samples


def _load_gray_image_from_zip(archive: zipfile.ZipFile, member_name: str) -> np.ndarray:
    payload = archive.read(member_name)
    image_array = np.frombuffer(payload, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"failed to decode image {member_name}")
    return image


def _visual_tensor_from_image(image: np.ndarray, image_size: int) -> torch.Tensor:
    resized = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    normalized = resized.astype(np.float32) / 255.0
    return torch.from_numpy(normalized).unsqueeze(0)


def _audio_tensor_for_timestamp(
    samples: np.ndarray,
    sample_rate: int,
    timestamp_s: float,
    window_s: float,
    freq_bins: int,
    time_bins: int,
    n_fft: int,
    hop_length: int,
) -> torch.Tensor:
    window_samples = max(n_fft, int(round(window_s * sample_rate)))
    center = int(round(timestamp_s * sample_rate))
    half_window = window_samples // 2
    start = max(0, center - half_window)
    end = min(len(samples), center + half_window)
    chunk = samples[start:end]
    if chunk.shape[0] < window_samples:
        pad_before = max(0, half_window - center)
        pad_after = window_samples - chunk.shape[0] - pad_before
        chunk = np.pad(chunk, (pad_before, pad_after))
    waveform = torch.from_numpy(chunk.astype(np.float32))
    stft = torch.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        return_complex=True,
        center=True,
    )
    spectrogram = stft.abs().clamp_min(1e-5).log()
    spectrogram = spectrogram.unsqueeze(0).unsqueeze(0)
    pooled = F.adaptive_avg_pool2d(spectrogram, (freq_bins, time_bins))
    return pooled.squeeze(0)
