"""Male vs. Female speaker pitch detection and reference WAV extraction."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Callable, Optional

import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf

from config import AppSettings, KHMER_VOICES, ProjectState, Segment, save_project

ProgressCallback = Optional[Callable[[str, float], None]]

FEMALE_F0_THRESHOLD_HZ = 165.0
MIN_VOICE_F0_HZ = 75.0
MAX_VOICE_F0_HZ = 310.0


def estimate_pitch_f0_hz(samples: np.ndarray, sample_rate: int) -> Optional[float]:
    """Estimate median fundamental frequency (Hz) of voiced frames via normalized autocorrelation."""
    if samples.size < int(sample_rate * 0.12):
        return None

    # Downsample ~2x for fast, clean pitch estimation on 44.1kHz vocals
    step = 2 if sample_rate >= 32000 else 1
    mono = samples[::step].astype(np.float32, copy=False)
    sr = sample_rate // step

    # Bandpass 65 Hz - 380 Hz to isolate fundamental vocal pitch
    sos = butter(4, [65.0, min(380.0, sr * 0.45)], btype="bandpass", fs=sr, output="sos")
    filtered = sosfilt(sos, mono)

    frame_len = int(0.04 * sr)  # 40 ms frames
    hop_len = int(0.02 * sr)    # 20 ms hop
    if filtered.size < frame_len:
        return None

    min_lag = max(1, int(sr / MAX_VOICE_F0_HZ))
    max_lag = min(frame_len - 1, int(sr / MIN_VOICE_F0_HZ))
    if max_lag <= min_lag:
        return None

    overall_rms = float(np.sqrt(np.mean(filtered**2) + 1e-12))
    if overall_rms < 1e-4:
        return None
    energy_floor = max(1e-4, overall_rms * 0.35)

    pitches: list[float] = []
    window = np.hanning(frame_len).astype(np.float32)

    for start in range(0, filtered.size - frame_len + 1, hop_len):
        frame = filtered[start : start + frame_len]
        rms = float(np.sqrt(np.mean(frame**2) + 1e-12))
        if rms < energy_floor:
            continue

        w_frame = frame * window
        w_frame = w_frame - np.mean(w_frame)
        acf = np.correlate(w_frame, w_frame, mode="full")[frame_len - 1 :]
        if acf[0] <= 1e-9:
            continue

        acf_norm = acf / acf[0]
        search = acf_norm[min_lag : max_lag + 1]
        if search.size == 0:
            continue
        best_idx = int(np.argmax(search))
        peak = float(search[best_idx])
        if peak >= 0.42:
            lag = min_lag + best_idx
            pitches.append(sr / float(lag))

    if not pitches:
        return None
    return float(np.median(np.array(pitches, dtype=np.float32)))


def classify_gender_from_samples(samples: np.ndarray, sample_rate: int) -> str:
    """Classify speaker as 'M' or 'F' from a mono vocal waveform slice."""
    f0 = estimate_pitch_f0_hz(samples, sample_rate)
    if f0 is None:
        return "M"
    return "F" if f0 >= FEMALE_F0_THRESHOLD_HZ else "M"


def extract_speaker_reference_wav(
    vocals_path: str | Path,
    seg: Segment,
    out_wav_path: str | Path,
    min_dur: float = 4.0,
    max_dur: float = 12.0,
) -> Optional[Path]:
    """Extract a clean reference WAV clip for future VoxCPM 2 speaker cloning."""
    dur = seg.slot_duration
    if dur < min_dur:
        return None

    out_path = Path(out_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clip_dur = min(max_dur, dur)

    with sf.SoundFile(str(vocals_path), mode="r") as vf:
        sr = vf.samplerate
        start_frame = max(0, min(vf.frames - 1, int(seg.start * sr)))
        num_frames = min(vf.frames - start_frame, int(clip_dur * sr))
        if num_frames <= 0:
            return None
        vf.seek(start_frame)
        audio = vf.read(num_frames, dtype="float32", always_2d=True)
        mono = np.mean(audio, axis=1)
        sf.write(str(out_path), mono, sr, subtype="PCM_16")
    return out_path


def detect_genders_and_extract_refs(
    project: ProjectState,
    settings: AppSettings,
    progress_cb: ProgressCallback = None,
    cancel_event: Optional[threading.Event] = None,
    max_refs_per_gender: int = 5,
) -> None:
    """Run streaming Male/Female detection across all segments and extract speaker reference WAVs."""
    vocals_path = Path(project.vocals_path or project.extracted_audio_path)
    if not vocals_path.is_file() or not project.segments:
        return

    refs_dir = project.project_dir / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)

    male_voice = settings.male_voice or KHMER_VOICES["M"]
    female_voice = settings.female_voice or KHMER_VOICES["F"]

    ref_counts = {"M": 0, "F": 0}
    total = len(project.segments)

    with sf.SoundFile(str(vocals_path), mode="r") as vf:
        sr = vf.samplerate
        total_frames = vf.frames

        for i, seg in enumerate(project.segments):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Gender detection cancelled by user.")

            start_frame = max(0, min(total_frames - 1, int(seg.start * sr)))
            end_frame = max(start_frame + 1, min(total_frames, int(seg.end * sr)))
            num_frames = min(end_frame - start_frame, sr * 15)  # cap analysis slice at 15s

            vf.seek(start_frame)
            data = vf.read(num_frames, dtype="float32", always_2d=True)
            mono = np.mean(data, axis=1) if data.size > 0 else np.zeros(0, dtype=np.float32)

            gender = classify_gender_from_samples(mono, sr)
            seg.gender = gender
            seg.voice = female_voice if gender == "F" else male_voice

            # Save top representative speaker reference clips (>= 4s) for future VoxCPM 2 cloning
            if ref_counts[gender] < max_refs_per_gender and seg.slot_duration >= 4.0:
                ref_path = refs_dir / f"ref_{gender}_{seg.id:04d}.wav"
                clip_frames = min(len(mono), int(12.0 * sr))
                if clip_frames >= int(4.0 * sr):
                    sf.write(str(ref_path), mono[:clip_frames], sr, subtype="PCM_16")
                    seg.speaker_ref_wav = str(ref_path)
                    ref_counts[gender] += 1

            if progress_cb and (i % 10 == 0 or i == total - 1):
                progress_cb(f"Detecting speaker gender ({i + 1}/{total})...", (i + 1) / total)

    save_project(project)
