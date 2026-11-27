"""faster-whisper speech transcription and SRT subtitle import/export."""

from __future__ import annotations

import gc
from pathlib import Path
import re
import threading
from typing import Callable, Optional

from config import (
    AppSettings,
    KHMER_VOICES,
    ProjectState,
    Segment,
    format_timestamp_srt,
    parse_timestamp_str,
    save_project,
)
from core.model_manager import (
    is_whisper_downloaded,
    resolve_device_and_compute_type,
    whisper_model_dir,
)

ProgressCallback = Optional[Callable[[str, float], None]]

_SRT_TIME_RE = re.compile(
    r"(\d{1,2}:\d{2}:\d{2}[,\.]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[,\.]\d{1,3})"
)


def transcribe_project_audio(
    project: ProjectState,
    settings: AppSettings,
    progress_cb: ProgressCallback = None,
    cancel_event: Optional[threading.Event] = None,
) -> list[Segment]:
    """Transcribe vocals.wav (or extracted audio) with faster-whisper into timeline segments."""
    audio_path = Path(project.vocals_path or project.extracted_audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(
            "No separated vocals or extracted audio found. Run 'Separate SFX' first."
        )

    model_name = settings.active_whisper_model or "large-v3-turbo"
    if not is_whisper_downloaded(model_name):
        raise RuntimeError(
            f"Whisper model '{model_name}' is not downloaded. "
            "Open 'Models & Hardware' to download it first."
        )

    try:
        from faster_whisper import WhisperModel
    except ModuleNotFoundError as exc:
        if "pkg_resources" in str(exc):
            raise RuntimeError(
                "faster-whisper/ctranslate2 requires pkg_resources. Install 'setuptools<81' in your environment."
            ) from exc
        raise

    device, compute_type, warn_msg = resolve_device_and_compute_type(settings)
    if warn_msg and progress_cb:
        progress_cb(warn_msg, 0.02)

    model_path = whisper_model_dir(model_name)
    if progress_cb:
        progress_cb(f"Loading Whisper '{model_name}' on {device} ({compute_type})...", 0.05)

    model = WhisperModel(
        str(model_path),
        device=device,
        compute_type=compute_type,
        local_files_only=True,
    )

    lang_arg = None if settings.source_language in ("", "auto", None) else settings.source_language
    segments_out: list[Segment] = []

    try:
        raw_segments, info = model.transcribe(
            str(audio_path),
            language=lang_arg,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 450},
            beam_size=5,
        )
        total_dur = float(getattr(info, "duration", 0.0) or project.duration or 1.0)
        detected_lang = str(getattr(info, "language", "") or settings.source_language)
        project.detected_language = detected_lang
        if project.duration <= 0.0 and total_dur > 0.0:
            project.duration = total_dur

        if progress_cb:
            progress_cb(f"Transcribing audio (detected: {detected_lang})...", 0.1)

        idx = 1
        for seg in raw_segments:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Transcription cancelled by user.")

            text = (seg.text or "").strip()
            if not text:
                continue

            start = max(0.0, float(seg.start))
            end = max(start + 0.1, float(seg.end))
            segments_out.append(
                Segment(
                    id=idx,
                    start=round(start, 3),
                    end=round(end, 3),
                    source_text=text,
                    khmer_text="",
                    gender="M",
                    voice=settings.male_voice or KHMER_VOICES["M"],
                )
            )
            idx += 1

            if progress_cb and total_dur > 0:
                frac = min(0.95, 0.1 + 0.85 * (end / total_dur))
                progress_cb(f"Transcribed {len(segments_out)} lines ({end:.1f}s / {total_dur:.1f}s)...", frac)
    finally:
        del model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    project.segments = segments_out
    project.translated_batches_done = 0
    save_project(project)

    if progress_cb:
        progress_cb(f"Transcription complete: {len(segments_out)} segments.", 1.0)
    return segments_out


def parse_srt_text(
    srt_content: str,
    default_voice: str = KHMER_VOICES["M"],
    import_as_khmer: bool = False,
) -> list[Segment]:
    """Parse standard SRT text into Segment objects."""
    clean = srt_content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n{2,}", clean.strip())
    segments: list[Segment] = []

    idx = 1
    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue

        time_line_idx = -1
        match = None
        for i, line in enumerate(lines[:2]):
            m = _SRT_TIME_RE.search(line)
            if m:
                time_line_idx = i
                match = m
                break
        if match is None:
            continue

        start = parse_timestamp_str(match.group(1))
        end = max(start + 0.1, parse_timestamp_str(match.group(2)))
        text = " ".join(lines[time_line_idx + 1 :]).strip()
        if not text:
            continue

        segments.append(
            Segment(
                id=idx,
                start=round(start, 3),
                end=round(end, 3),
                source_text="" if import_as_khmer else text,
                khmer_text=text if import_as_khmer else "",
                gender="M",
                voice=default_voice,
            )
        )
        idx += 1

    return segments


def parse_srt_file(
    srt_path: str | Path,
    default_voice: str = KHMER_VOICES["M"],
    import_as_khmer: bool = False,
) -> list[Segment]:
    """Read and parse an .srt file from disk."""
    content = Path(srt_path).read_text(encoding="utf-8", errors="replace")
    return parse_srt_text(content, default_voice=default_voice, import_as_khmer=import_as_khmer)


def segments_to_srt_text(segments: list[Segment], use_khmer: bool = True) -> str:
    """Serialize segments to standard UTF-8 SRT subtitle text."""
    blocks: list[str] = []
    cue_num = 1
    for seg in sorted(segments, key=lambda s: (s.start, s.id)):
        text = (seg.khmer_text if use_khmer else seg.source_text).strip()
        if not text:
            text = (seg.source_text or seg.khmer_text).strip()
        if not text:
            continue
        start_ts = format_timestamp_srt(seg.start)
        end_ts = format_timestamp_srt(max(seg.start + 0.1, seg.end))
        blocks.append(f"{cue_num}\n{start_ts} --> {end_ts}\n{text}")
        cue_num += 1
    return "\n\n".join(blocks) + ("\n" if blocks else "")
