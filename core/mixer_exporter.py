"""Memory-safe streaming audio mixer, SFX ducking, SRT exporter, and FFmpeg MP4 muxer."""

from __future__ import annotations

from collections import OrderedDict
import math
from pathlib import Path
import subprocess
import threading
from typing import Callable, Optional

import numpy as np
import soundfile as sf

from config import (
    EXPORTS_DIR,
    ProjectState,
    Segment,
    format_timestamp_srt,
    resolve_khmer_font_path,
)
from core.transcriber import segments_to_srt_text

ProgressCallback = Optional[Callable[[str, float], None]]

MIX_SAMPLE_RATE = 44100
MIX_CHANNELS = 2
CHUNK_SECONDS = 10.0


def db_to_linear(db: float) -> float:
    return float(10.0 ** (float(db) / 20.0))


def _decode_clip_to_stereo_float32(audio_path: Path, sample_rate: int = MIX_SAMPLE_RATE) -> np.ndarray:
    """Decode an audio clip (mp3/wav) to 44.1kHz stereo float32 via FFmpeg pipe."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        "2",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        return np.zeros((0, 2), dtype=np.float32)
    arr = np.frombuffer(res.stdout, dtype=np.float32)
    frames = arr.size // 2
    if frames <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    return arr[: frames * 2].reshape(frames, 2).copy()


class _BoundedClipCache:
    """Tiny LRU cache so clips crossing a 10s chunk boundary are decoded only once."""

    def __init__(self, max_items: int = 8) -> None:
        self._max = max_items
        self._store: OrderedDict[str, np.ndarray] = OrderedDict()

    def get(self, path: Path) -> np.ndarray:
        key = str(path)
        if key in self._store:
            self._store.move_to_end(key)
            return self._store[key]
        arr = _decode_clip_to_stereo_float32(path)
        self._store[key] = arr
        if len(self._store) > self._max:
            self._store.popitem(last=False)
        return arr


def _compute_duck_envelope(
    speech_chunk: np.ndarray,
    duck_gain: float,
    sample_rate: int = MIX_SAMPLE_RATE,
) -> np.ndarray:
    """Compute smooth per-sample SFX ducking gain envelope for a single 10s chunk."""
    n = speech_chunk.shape[0]
    if n == 0 or duck_gain >= 0.999:
        return np.ones((n, 1), dtype=np.float32)

    # Detect active speech in 20ms windows, pad by 120ms attack/release, smooth with box filter
    win = max(1, int(0.02 * sample_rate))
    mono_abs = np.max(np.abs(speech_chunk), axis=1)
    active = (mono_abs > 0.004).astype(np.float32)

    pad = int(0.14 * sample_rate)
    if np.any(active > 0):
        kernel = np.ones(pad * 2 + 1, dtype=np.float32)
        dilated = np.convolve(active, kernel, mode="same")
        mask = np.clip(dilated, 0.0, 1.0)
        # Smooth edges over 80ms
        smooth_len = max(1, int(0.08 * sample_rate))
        smooth_k = np.ones(smooth_len, dtype=np.float32) / float(smooth_len)
        mask = np.convolve(mask, smooth_k, mode="same")
        mask = np.clip(mask, 0.0, 1.0)
    else:
        mask = np.zeros(n, dtype=np.float32)

    gain = 1.0 - mask * (1.0 - duck_gain)
    return gain[:, None].astype(np.float32)


def build_dubbed_mix_wav(
    project: ProjectState,
    out_wav_path: Optional[Path] = None,
    progress_cb: ProgressCallback = None,
    cancel_event: Optional[threading.Event] = None,
    background_gain_db: Optional[float] = None,
) -> Path:
    """Stream-mix Khmer dubbed clips + ducked no_vocals.wav into dubbed_mix.wav with flat RAM usage.

    Original voice handling (project.original_voice_mode):
      - "remove"      : professional dub - only dub voice + background stem (default)
      - "keep_ducked" : also mix the original vocals stem back in, ducked under the
                        dub (voice-over style). Requires a real Demucs separation;
                        when the background stem is silent (Demucs bypassed) the
                        original voice cannot be isolated, so it is skipped with a
                        warning instead of duplicating the full original audio.
    """
    out_path = out_wav_path or (project.project_dir / "dubbed_mix.wav")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sfx_path = Path(project.no_vocals_path) if project.no_vocals_path else None
    sfx_sf: Optional[sf.SoundFile] = None
    background_is_silent = True

    total_dur = float(project.duration or 0.0)
    if sfx_path and sfx_path.is_file():
        sfx_sf = sf.SoundFile(str(sfx_path), mode="r")
        sfx_dur = sfx_sf.frames / float(sfx_sf.samplerate)
        total_dur = max(total_dur, sfx_dur)
        # Cheap separation check: a real Demucs stem has music/SFX energy while a
        # bypassed project writes a fully silent stem.
        probe = sfx_sf.read(min(sfx_sf.frames, int(sfx_sf.samplerate * 10)), dtype="float32", always_2d=True)
        background_is_silent = float(np.sqrt(np.mean(probe**2) + 1e-12)) < 1e-4
        del probe

    original_voice_mode = getattr(project, "original_voice_mode", "remove")
    vocals_path = Path(project.vocals_path) if project.vocals_path else None
    vocals_sf: Optional[sf.SoundFile] = None
    keep_original = False
    if original_voice_mode == "keep_ducked":
        if background_is_silent:
            if progress_cb:
                progress_cb(
                    "Original voice kept skipped: Demucs was bypassed (no isolated vocals stem). "
                    "Disable 'Bypass Demucs' and re-run separation for voice-over mixing.",
                    0.12,
                )
        elif vocals_path and vocals_path.is_file():
            vocals_sf = sf.SoundFile(str(vocals_path), mode="r")
            keep_original = True

    if project.segments:
        last_seg_end = max(max(s.end, s.start + s.tts_duration) for s in project.segments)
        total_dur = max(total_dur, last_seg_end)

    total_dur = max(1.0, total_dur)
    total_frames = int(round(total_dur * MIX_SAMPLE_RATE))
    chunk_frames = int(CHUNK_SECONDS * MIX_SAMPLE_RATE)

    # Pre-index synthesized segments sorted by start time
    active_clips: list[tuple[int, int, Path]] = []
    sorted_segs = sorted(project.segments, key=lambda s: (s.start, s.id))
    for i, seg in enumerate(sorted_segs):
        clip_path = Path(seg.tts_audio_path) if seg.tts_audio_path else (project.project_dir / f"seg_{seg.id:04d}.mp3")
        if not clip_path.is_file():
            continue
        start_f = max(0, int(round(seg.start * MIX_SAMPLE_RATE)))
        # Prevent runaway clip from colliding into the very next cue if it's heavily overflowed
        if i + 1 < len(sorted_segs):
            next_start_f = max(start_f + 1, int(round(sorted_segs[i + 1].start * MIX_SAMPLE_RATE)))
            max_end_f = next_start_f
        else:
            max_end_f = total_frames
        active_clips.append((start_f, max_end_f, clip_path))

    sfx_gain = db_to_linear(background_gain_db if background_gain_db is not None else project.sfx_volume_db)
    duck_gain = db_to_linear(project.ducking_db)
    clip_cache = _BoundedClipCache(max_items=8)
    num_chunks = max(1, math.ceil(total_frames / chunk_frames))

    try:
        with sf.SoundFile(
            str(out_path),
            mode="w",
            samplerate=MIX_SAMPLE_RATE,
            channels=MIX_CHANNELS,
            subtype="PCM_16",
        ) as dst_sf:
            for c_idx in range(num_chunks):
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Audio mixing cancelled by user.")

                c_start = c_idx * chunk_frames
                c_end = min(total_frames, c_start + chunk_frames)
                c_len = c_end - c_start

                # 1. Read SFX chunk
                if sfx_sf is not None and c_start < sfx_sf.frames:
                    sfx_sf.seek(c_start)
                    raw_sfx = sfx_sf.read(min(c_len, sfx_sf.frames - c_start), dtype="float32", always_2d=True)
                    if raw_sfx.shape[1] == 1:
                        raw_sfx = np.repeat(raw_sfx, 2, axis=1)
                    elif raw_sfx.shape[1] > 2:
                        raw_sfx = raw_sfx[:, :2]
                    if raw_sfx.shape[0] < c_len:
                        sfx_chunk = np.zeros((c_len, 2), dtype=np.float32)
                        sfx_chunk[: raw_sfx.shape[0]] = raw_sfx
                    else:
                        sfx_chunk = raw_sfx
                else:
                    sfx_chunk = np.zeros((c_len, 2), dtype=np.float32)

                sfx_chunk *= sfx_gain

                # 1b. Read original-vocals chunk (voice-over mode only)
                vocals_chunk = np.zeros((c_len, 2), dtype=np.float32)
                if vocals_sf is not None and c_start < vocals_sf.frames:
                    vocals_sf.seek(c_start)
                    raw_voc = vocals_sf.read(min(c_len, vocals_sf.frames - c_start), dtype="float32", always_2d=True)
                    if raw_voc.shape[1] == 1:
                        raw_voc = np.repeat(raw_voc, 2, axis=1)
                    elif raw_voc.shape[1] > 2:
                        raw_voc = raw_voc[:, :2]
                    if raw_voc.shape[0] < c_len:
                        vocals_chunk[: raw_voc.shape[0]] = raw_voc
                    else:
                        vocals_chunk = raw_voc

                # 2. Mix overlapping Khmer TTS clips into speech_chunk
                speech_chunk = np.zeros((c_len, 2), dtype=np.float32)
                for seg_start_f, seg_max_end_f, clip_path in active_clips:
                    if seg_start_f >= c_end:
                        break
                    if seg_max_end_f <= c_start:
                        continue
                    clip_audio = clip_cache.get(clip_path)
                    if clip_audio.shape[0] == 0:
                        continue
                    clip_end_f = min(seg_max_end_f, seg_start_f + clip_audio.shape[0])
                    ov_start = max(c_start, seg_start_f)
                    ov_end = min(c_end, clip_end_f)
                    if ov_end <= ov_start:
                        continue

                    dst_s = ov_start - c_start
                    dst_e = ov_end - c_start
                    src_s = ov_start - seg_start_f
                    src_e = ov_end - seg_start_f
                    piece = clip_audio[src_s:src_e]

                    # Overflowed clip truncated by the next cue: fade the tail so a
                    # mid-word cut becomes a smooth fade instead of a hard chop.
                    if seg_start_f + clip_audio.shape[0] > seg_max_end_f and ov_end >= clip_end_f:
                        n_fade = min(int(0.08 * MIX_SAMPLE_RATE), piece.shape[0])
                        if n_fade > 0:
                            ramp = np.linspace(1.0, 0.0, n_fade, dtype=np.float32)[:, None]
                            piece = piece.copy()
                            piece[-n_fade:] *= ramp

                    speech_chunk[dst_s:dst_e] += piece

                # 3. Apply smooth ducking and soft clip protection. The same
                # envelope ducks background AND original voice under the dub.
                duck_env = _compute_duck_envelope(speech_chunk, duck_gain, MIX_SAMPLE_RATE)
                mixed = speech_chunk + (sfx_chunk * duck_env)
                if keep_original:
                    mixed = mixed + (vocals_chunk * duck_env)
                peak = float(np.max(np.abs(mixed))) if mixed.size > 0 else 0.0
                if peak > 0.98:
                    mixed = np.tanh(mixed * 0.95)

                dst_sf.write(np.clip(mixed, -1.0, 1.0))

                if progress_cb and (c_idx % 3 == 0 or c_idx == num_chunks - 1):
                    progress_cb(
                        f"Streaming audio mix ({c_idx + 1}/{num_chunks} chunks)...",
                        (c_idx + 1) / num_chunks,
                    )
    finally:
        if sfx_sf is not None:
            sfx_sf.close()
        if vocals_sf is not None:
            vocals_sf.close()

    return out_path


def export_project_srt(
    project: ProjectState,
    out_srt_path: Optional[Path] = None,
    use_khmer: bool = True,
    style: Any = None,
) -> Path:
    """Export project segments as UTF-8 .srt file.

    When a SubtitleStyle is given, Khmer text is wrapped with the style's
    max-chars/line and max-lines rules so burned subtitles match the preview.
    """
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(project.video_name or project.project_id).stem
    target = out_srt_path or (EXPORTS_DIR / f"{stem}_kh.srt")
    target.parent.mkdir(parents=True, exist_ok=True)

    if style is not None and use_khmer:
        from core.subtitle_studio import wrap_subtitle_lines

        entries: list[str] = []
        idx = 1
        for seg in sorted(project.segments, key=lambda s: (s.start, s.id)):
            text = (seg.khmer_text or "").strip()
            if not text:
                continue
            lines = wrap_subtitle_lines(text, style)
            if not lines:
                continue
            start_ts = format_timestamp_srt(seg.start)
            end_ts = format_timestamp_srt(max(seg.start + 0.2, seg.end))
            entries.append(f"{idx}\n{start_ts} --> {end_ts}\n" + "\n".join(lines))
            idx += 1
        content = "\n\n".join(entries) + ("\n" if entries else "")
        target.write_text(content, encoding="utf-8")
        return target

    content = segments_to_srt_text(project.segments, use_khmer=use_khmer)
    target.write_text(content, encoding="utf-8")
    return target


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape Windows/POSIX path for FFmpeg libass/subtitles filter."""
    posix = path.resolve().as_posix()
    # Escape drive colon e.g. C:/ -> C\:/
    posix = posix.replace(":", r"\:")
    posix = posix.replace("'", r"\'")
    return posix


def export_project_mp4(
    project: ProjectState,
    out_mp4_path: Optional[Path] = None,
    burn_subtitles: Optional[bool] = None,
    progress_cb: ProgressCallback = None,
    cancel_event: Optional[threading.Event] = None,
    export_cfg: Optional[dict] = None,
    masks: Optional[list] = None,
    transform: Optional[dict] = None,
    studio: Optional[dict] = None,
) -> Path:
    """Mix dubbed Khmer audio + optional studio edits (masks/transform/style) and export.

    With no studio settings passed the legacy fast path is used (video copy or
    simple burn), preserving the original behavior for batch jobs.
    """
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(project.video_name or project.project_id).stem

    from core.video_edit import MaskRegion, TransformSettings, ExportSettings, build_export_cmd
    from core.subtitle_studio import SubtitleStyleManager, ass_force_style

    e_cfg = ExportSettings.from_dict(export_cfg if export_cfg is not None else getattr(project, "export_cfg", None) or {})
    mask_objs = [MaskRegion.from_dict(m) for m in (masks if masks is not None else getattr(project, "masks", []) or [])]
    t_obj = TransformSettings.from_dict(transform if transform is not None else getattr(project, "transform", None) or {})
    studio = studio if studio is not None else getattr(project, "studio", None) or {}
    style = SubtitleStyleManager(studio).active()

    do_burn = project.burn_subtitles if burn_subtitles is None else bool(burn_subtitles)
    editing = bool(mask_objs) or not t_obj.is_identity or e_cfg.resolution != "original" or e_cfg.aspect != "original" or e_cfg.fps

    ext = e_cfg.container if e_cfg.container in ("mp4", "mkv", "mov", "webm") else "mp4"
    target_mp4 = out_mp4_path or (EXPORTS_DIR / f"{stem}_kh_dubbed.{ext}")
    target_mp4.parent.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb("Building streaming Khmer + ducked SFX mix...", 0.05)

    # Audio mode: dubbed mix (music+dub), dub-only, or untouched original audio.
    if e_cfg.audio_mode == "original" and project.extracted_audio_path and Path(project.extracted_audio_path).is_file():
        audio_source: Path = Path(project.extracted_audio_path)
    elif e_cfg.audio_mode == "dub_only":
        audio_source = build_dubbed_mix_wav(
            project,
            progress_cb=lambda msg, p: progress_cb(msg, 0.05 + p * 0.45) if progress_cb else None,
            cancel_event=cancel_event,
            background_gain_db=-120.0,
        )
    else:
        audio_source = build_dubbed_mix_wav(
            project,
            progress_cb=lambda msg, p: progress_cb(msg, 0.05 + p * 0.45) if progress_cb else None,
            cancel_event=cancel_event,
        )

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Export cancelled by user.")

    # Probe source dimensions for the filter graph
    from core.audio_separator import probe_media_info
    media = probe_media_info(project.video_path)
    src_w = int(media.get("width") or 1920)
    src_h = int(media.get("height") or 1080)
    duration = float(media.get("duration") or project.duration or 0.0)

    if not do_burn and not editing:
        if progress_cb:
            progress_cb("Muxing dubbed audio onto original video (-c:v copy)...", 0.7)
        cmd = [
            "ffmpeg", "-y",
            "-i", str(project.video_path),
            "-i", str(audio_source),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            str(target_mp4),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0 or not target_mp4.is_file():
            raise RuntimeError(f"FFmpeg MP4 export failed:\n{res.stderr.strip()}")
        if progress_cb:
            progress_cb(f"Exported MP4: {target_mp4.name}", 1.0)
        return target_mp4

    # Studio pipeline: build the full filter graph.
    subtitles_filter: Optional[str] = None
    if do_burn:
        srt_path = export_project_srt(project, project.project_dir / "burn_subs.srt", use_khmer=True, style=style)
        font_path = resolve_khmer_font_path()
        esc_srt = _escape_ffmpeg_filter_path(srt_path)
        force_style = ass_force_style(style, video_h=src_h)
        if font_path:
            esc_fonts_dir = _escape_ffmpeg_filter_path(font_path.parent)
            subtitles_filter = f"subtitles='{esc_srt}':fontsdir='{esc_fonts_dir}':force_style='{force_style}'"
        else:
            subtitles_filter = f"subtitles='{esc_srt}':force_style='{force_style}'"

    cmd, est_mb = build_export_cmd(
        str(project.video_path), str(audio_source), str(target_mp4),
        mask_objs, t_obj, e_cfg, src_w, src_h, duration,
        subtitles_filter=subtitles_filter,
    )

    if progress_cb:
        progress_cb(f"Rendering studio export (~{est_mb:.0f} MB est.): {target_mp4.name}", 0.7)

    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if (res.returncode != 0 or not target_mp4.is_file()) and "h264_nvenc" in cmd:
        # Graceful fallback: no usable NVENC -> software encode.
        if progress_cb:
            progress_cb("NVENC unavailable - falling back to software x264...", 0.75)
        fallback_cfg = replace_export_cfg_codec(e_cfg)
        cmd, _ = build_export_cmd(
            str(project.video_path), str(audio_source), str(target_mp4),
            mask_objs, t_obj, fallback_cfg, src_w, src_h, duration,
            subtitles_filter=subtitles_filter,
        )
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")

    if res.returncode != 0 or not target_mp4.is_file():
        raise RuntimeError(f"FFmpeg MP4 export failed:\n{res.stderr.strip()}")

    if progress_cb:
        progress_cb(f"Exported MP4: {target_mp4.name}", 1.0)
    return target_mp4


def replace_export_cfg_codec(e_cfg: "ExportSettings") -> "ExportSettings":
    """Return a copy of the export config with software encoding (NVENC fallback)."""
    return ExportSettings.from_dict({**e_cfg.to_dict(), "vcodec": "libx264", "hw_accel": False})
