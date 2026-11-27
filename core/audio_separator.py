"""FFmpeg audio extraction and chunk-safe Demucs vocal/SFX separation."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
from typing import Callable, Optional

import numpy as np
import soundfile as sf

from config import AppSettings, DEMUCS_CACHE_DIR, ProjectState, save_project
from core.model_manager import is_demucs_downloaded, resolve_device_and_compute_type

ProgressCallback = Optional[Callable[[str, float], None]]

SAMPLE_RATE = 44100
CHANNELS = 2
CHUNK_DURATION_SEC = 600.0  # 10-minute outer chunks keep RAM/VRAM flat on 2+ hour videos
CHUNK_OVERLAP_SEC = 2.0


def probe_media_info(video_path: str | Path) -> dict[str, object]:
    """Probe duration, audio stream presence, and video dimensions using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {video_path}: {res.stderr.strip()}")

    info = json.loads(res.stdout or "{}")
    fmt = info.get("format", {})
    streams = info.get("streams", [])
    duration = float(fmt.get("duration") or 0.0)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if duration <= 0.0 and video_stream and video_stream.get("duration"):
        duration = float(video_stream["duration"])

    return {
        "duration": max(0.0, duration),
        "has_audio": has_audio,
        "width": int(video_stream.get("width", 0)) if video_stream else 0,
        "height": int(video_stream.get("height", 0)) if video_stream else 0,
    }


def extract_audio_wav(
    video_path: str | Path,
    out_wav_path: str | Path,
    sample_rate: int = SAMPLE_RATE,
    channels: int = CHANNELS,
) -> Path:
    """Extract 44.1kHz stereo PCM WAV via FFmpeg (or generate silence if video has no audio)."""
    out_path = Path(out_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    media = probe_media_info(video_path)

    if not media["has_audio"]:
        dur = max(1.0, float(media["duration"] or 1.0))
        _write_silent_wav(out_path, dur, sample_rate, channels)
        return out_path

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 or not out_path.is_file():
        raise RuntimeError(f"FFmpeg audio extraction failed:\n{res.stderr.strip()}")
    return out_path


def _write_silent_wav(
    out_path: Path,
    duration_sec: float,
    sample_rate: int = SAMPLE_RATE,
    channels: int = CHANNELS,
) -> None:
    """Stream-write a silent WAV file without allocating a huge full-length array."""
    total_frames = max(1, int(round(duration_sec * sample_rate)))
    block_frames = sample_rate * 10
    zeros = np.zeros((block_frames, channels), dtype=np.int16)

    with sf.SoundFile(
        str(out_path),
        mode="w",
        samplerate=sample_rate,
        channels=channels,
        subtype="PCM_16",
    ) as wf:
        written = 0
        while written < total_frames:
            n = min(block_frames, total_frames - written)
            wf.write(zeros[:n])
            written += n


def _run_demucs_on_chunk(
    chunk_wav: Path,
    demucs_out_dir: Path,
    model_name: str,
    device: str,
    segment_sec: int,
    progress_cb: Optional[Callable[[float], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[Path, Path]:
    """Run Demucs subprocess on one WAV chunk with --segment chunking and clean cancellation."""
    # htdemucs transformer bag enforces max segment <= 7.8s; clamp integer --segment to [4, 7]
    safe_segment = max(4, min(7, int(segment_sec))) if "htdemucs" in model_name else max(4, int(segment_sec))

    env = os.environ.copy()
    env["TORCH_HOME"] = str(DEMUCS_CACHE_DIR)
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [
        sys.executable,
        "-m",
        "demucs",
        "-n",
        model_name,
        "--two-stems=vocals",
        "--segment",
        str(safe_segment),
        "-d",
        device,
        "-o",
        str(demucs_out_dir),
        str(chunk_wav),
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )

    pct_re = re.compile(r"(\d{1,3})%\|")
    tail_lines: list[str] = []

    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            if cancel_event and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise InterruptedError("Vocal separation cancelled by user.")

            line = raw_line.strip()
            if line:
                tail_lines.append(line)
                if len(tail_lines) > 25:
                    tail_lines.pop(0)
                match = pct_re.search(line)
                if match and progress_cb:
                    progress_cb(min(1.0, int(match.group(1)) / 100.0))

        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(
                f"Demucs failed (exit {rc}). Output:\n" + "\n".join(tail_lines)
            )
    finally:
        if proc.poll() is None:
            proc.kill()

    stem_dir = demucs_out_dir / model_name / chunk_wav.stem
    vocals = stem_dir / "vocals.wav"
    no_vocals = stem_dir / "no_vocals.wav"
    if not vocals.is_file() or not no_vocals.is_file():
        raise FileNotFoundError(
            f"Expected Demucs stems missing in {stem_dir}. Logs:\n" + "\n".join(tail_lines)
        )
    return vocals, no_vocals


def _stream_copy_slice(
    src_sf: sf.SoundFile,
    dst_sf: sf.SoundFile,
    start_frame: int,
    frame_count: int,
    fade_in_frames: int = 0,
    fade_out_frames: int = 0,
) -> None:
    """Copy a frame range from src_sf to dst_sf in bounded 64k-frame blocks."""
    src_sf.seek(start_frame)
    remaining = frame_count
    processed = 0
    block_size = 65536

    while remaining > 0:
        n = min(block_size, remaining)
        data = src_sf.read(n, dtype="float32", always_2d=True)
        if len(data) == 0:
            break
        actual = len(data)

        if fade_in_frames > 0 and processed < fade_in_frames:
            end_idx = min(actual, fade_in_frames - processed)
            ramp = np.linspace(
                processed / fade_in_frames,
                (processed + end_idx) / fade_in_frames,
                end_idx,
                dtype=np.float32,
            )[:, None]
            data[:end_idx] *= ramp

        if fade_out_frames > 0 and (processed + actual) > (frame_count - fade_out_frames):
            fade_start_global = frame_count - fade_out_frames
            local_start = max(0, fade_start_global - processed)
            count = actual - local_start
            if count > 0:
                g0 = processed + local_start - fade_start_global
                ramp = np.linspace(
                    1.0 - (g0 / fade_out_frames),
                    1.0 - ((g0 + count) / fade_out_frames),
                    count,
                    dtype=np.float32,
                )[:, None]
                data[local_start:] *= ramp

        dst_sf.write(data)
        processed += actual
        remaining -= actual


def separate_vocals_and_sfx(
    project: ProjectState,
    settings: AppSettings,
    progress_cb: ProgressCallback = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[Path, Path]:
    """Extract audio and separate into vocals.wav and no_vocals.wav safely for short or 2+ hour videos."""
    proj_dir = project.project_dir
    proj_dir.mkdir(parents=True, exist_ok=True)
    extracted_wav = proj_dir / "extracted.wav"
    vocals_out = proj_dir / "vocals.wav"
    no_vocals_out = proj_dir / "no_vocals.wav"

    if progress_cb:
        progress_cb("Probing media & extracting 44.1kHz stereo WAV...", 0.05)

    media_info = probe_media_info(project.video_path)
    if project.duration <= 0.0 and media_info["duration"] > 0.0:
        project.duration = float(media_info["duration"])

    extract_audio_wav(project.video_path, extracted_wav)
    project.extracted_audio_path = str(extracted_wav)

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Cancelled during audio extraction.")

    info = sf.info(str(extracted_wav))
    total_frames = info.frames
    sr = info.samplerate
    duration_sec = total_frames / float(sr)
    if project.duration <= 0.0:
        project.duration = duration_sec

    if settings.bypass_demucs:
        if progress_cb:
            progress_cb("Demucs bypassed: copying raw audio as vocals & silent SFX stem...", 0.7)
        shutil.copyfile(extracted_wav, vocals_out)
        _write_silent_wav(no_vocals_out, duration_sec, sr, info.channels)
        project.vocals_path = str(vocals_out)
        project.no_vocals_path = str(no_vocals_out)
        save_project(project)
        if progress_cb:
            progress_cb("Audio preparation complete (Demucs bypassed).", 1.0)
        return vocals_out, no_vocals_out

    model_name = settings.demucs_model or "htdemucs"
    if not is_demucs_downloaded(model_name):
        raise RuntimeError(
            f"Demucs model '{model_name}' is not downloaded yet. "
            "Open 'Models & Hardware' to download it (or enable 'Bypass Demucs')."
        )

    device, _, warn_msg = resolve_device_and_compute_type(settings)
    if warn_msg and progress_cb:
        progress_cb(warn_msg, 0.08)

    chunk_frames = int(CHUNK_DURATION_SEC * sr)
    overlap_frames = int(CHUNK_OVERLAP_SEC * sr)
    num_chunks = max(1, math.ceil(total_frames / chunk_frames))

    tmp_root = proj_dir / "_demucs_tmp"
    if tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        if num_chunks == 1:
            if progress_cb:
                progress_cb(f"Separating vocals & SFX with Demucs ({device})...", 0.15)
            v_chunk, nv_chunk = _run_demucs_on_chunk(
                extracted_wav,
                tmp_root,
                model_name,
                device,
                settings.demucs_segment_sec,
                progress_cb=lambda p: progress_cb(
                    f"Demucs separating vocals/SFX ({int(p * 100)}%)...",
                    0.15 + p * 0.8,
                )
                if progress_cb
                else None,
                cancel_event=cancel_event,
            )
            shutil.move(str(v_chunk), str(vocals_out))
            shutil.move(str(nv_chunk), str(no_vocals_out))
        else:
            # Stream-stitch 10-minute separated chunks into vocals.wav and no_vocals.wav
            with (
                sf.SoundFile(str(extracted_wav), mode="r") as src_sf,
                sf.SoundFile(
                    str(vocals_out), mode="w", samplerate=sr, channels=info.channels, subtype="PCM_16"
                ) as v_dst,
                sf.SoundFile(
                    str(no_vocals_out), mode="w", samplerate=sr, channels=info.channels, subtype="PCM_16"
                ) as nv_dst,
            ):
                for idx in range(num_chunks):
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("Vocal separation cancelled by user.")

                    core_start = idx * chunk_frames
                    core_end = min(total_frames, core_start + chunk_frames)
                    pad_start = max(0, core_start - overlap_frames)
                    pad_end = min(total_frames, core_end + overlap_frames)

                    chunk_wav = tmp_root / f"chunk_{idx:03d}.wav"
                    with sf.SoundFile(
                        str(chunk_wav),
                        mode="w",
                        samplerate=sr,
                        channels=info.channels,
                        subtype="PCM_16",
                    ) as c_sf:
                        _stream_copy_slice(src_sf, c_sf, pad_start, pad_end - pad_start)

                    base_prog = 0.1 + (idx / num_chunks) * 0.85
                    span_prog = 0.85 / num_chunks

                    v_chunk, nv_chunk = _run_demucs_on_chunk(
                        chunk_wav,
                        tmp_root / f"out_{idx:03d}",
                        model_name,
                        device,
                        settings.demucs_segment_sec,
                        progress_cb=lambda p, b=base_prog, s=span_prog, i=idx: progress_cb(
                            f"Demucs chunk {i + 1}/{num_chunks} ({int(p * 100)}%)...",
                            b + p * s,
                        )
                        if progress_cb
                        else None,
                        cancel_event=cancel_event,
                    )

                    trim_offset = core_start - pad_start
                    keep_frames = core_end - core_start
                    with (
                        sf.SoundFile(str(v_chunk), mode="r") as vs,
                        sf.SoundFile(str(nv_chunk), mode="r") as nvs,
                    ):
                        _stream_copy_slice(vs, v_dst, trim_offset, keep_frames)
                        _stream_copy_slice(nvs, nv_dst, trim_offset, keep_frames)

                    chunk_wav.unlink(missing_ok=True)
                    shutil.rmtree(tmp_root / f"out_{idx:03d}", ignore_errors=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    project.vocals_path = str(vocals_out)
    project.no_vocals_path = str(no_vocals_out)
    save_project(project)

    if progress_cb:
        progress_cb("Vocal & SFX separation complete.", 1.0)
    return vocals_out, no_vocals_out


def compute_waveform_peaks(
    wav_path: str | Path,
    peaks_per_sec: int = 12,
    max_points: int = 60000,
) -> tuple[list[float], float]:
    """Stream-compute normalized [-1, 1] amplitude peaks for WaveSurfer.js without loading full WAV into RAM."""
    path = Path(wav_path)
    if not path.is_file():
        return [], 0.0

    info = sf.info(str(path))
    sr = max(1, info.samplerate)
    total_frames = max(0, info.frames)
    duration = total_frames / float(sr)
    if total_frames == 0:
        return [], 0.0

    target_points = min(max_points, max(100, int(math.ceil(duration * peaks_per_sec))))
    frames_per_bin = max(1, total_frames // target_points)
    peaks: list[float] = []

    with sf.SoundFile(str(path), mode="r") as af:
        while True:
            block = af.read(frames_per_bin * 64, dtype="float32", always_2d=True)
            if len(block) == 0:
                break
            mono = np.mean(block, axis=1)
            usable = (len(mono) // frames_per_bin) * frames_per_bin
            if usable > 0:
                reshaped = mono[:usable].reshape(-1, frames_per_bin)
                mins = np.min(reshaped, axis=1)
                maxs = np.max(reshaped, axis=1)
                # Interleave peak magnitudes cleanly as signed peak or normalized abs peaks
                abs_peaks = np.maximum(np.abs(mins), np.abs(maxs))
                peaks.extend(round(float(v), 4) for v in abs_peaks)
            rem = mono[usable:]
            if rem.size > 0:
                peaks.append(round(float(np.max(np.abs(rem))), 4))

    max_val = max(peaks) if peaks else 1.0
    if max_val > 1e-6:
        peaks = [round(p / max_val, 4) for p in peaks]
    return peaks, round(duration, 3)

