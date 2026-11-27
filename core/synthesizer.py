"""Concurrent Edge-TTS Khmer synthesis with disk caching and VoxCPM 2 pending schema stub."""

from __future__ import annotations

import asyncio
from pathlib import Path
import random
import subprocess
import threading
from typing import Callable, Optional

import edge_tts

from config import AppSettings, KHMER_VOICES, ProjectState, Segment, save_project

ProgressCallback = Optional[Callable[[str, float], None]]

# Edge's service intermittently returns a "turn.end" without audio (NoAudioReceived).
# Outages can last a minute or more, so retry with a generous backoff before giving up.
EDGE_TTS_ATTEMPTS = 8
EDGE_TTS_BASE_DELAY = 1.0
EDGE_TTS_MAX_DELAY = 12.0
# Common Khmer word starts used to prefer natural split points in the fallback path.
KHMER_COMMON_WORD_STARTS = (
    "ខ្ញុំ", "អ្នក", "គាត់", "យើង", "វា", "ពួកគេ", "នេះ", "នោះ", "មិន", "គឺ",
    "ជា", "បាន", "ទេ", "ណា", "អី", "អ្វី", "ធ្វើ", "ទៅ", "មក", "ឲ្យ", "នឹង",
    "ក៏", "តែ", "ហើយ", "របស់", "ពី", "នៅ", "ដោយ", "ជាមួយ", "ថា", "ដើម្បី",
    "អាច", "ត្រូវ", "មាន", "គ្មាន", "លោក", "នាង", "ព្រះ", "ចុះ", "ហេតុ",
)


class VoxCPM2Engine:
    """UI/Schema-only stub for future VoxCPM 2 voice cloning & genre design (Coming Soon)."""

    model_id = "openbmb/VoxCPM2"
    status = "Coming Soon"

    @staticmethod
    def is_available() -> bool:
        return False

    def synthesize(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "VoxCPM 2 (openbmb/VoxCPM2) voice cloning & genre voice library is marked Coming Soon "
            "and is not executed in this build. Edge-TTS is the active engine."
        )


def probe_audio_duration(audio_path: str | Path) -> float:
    """Measure audio file duration accurately via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        return 0.0
    try:
        return max(0.0, float((res.stdout or "0").strip()))
    except ValueError:
        return 0.0


def format_edge_tts_rate(speed_pct: int, max_pct: int = 35) -> str:
    """Format speed percentage into Edge-TTS rate string (e.g. '+15%', '-10%').

    Manual UI control clamps to -25..+35; the auto-fit pass may request higher
    rates (up to ``max_pct``) so long Khmer lines fit their video slots instead
    of being chopped off mid-sentence by the mixer.
    """
    clamped = max(-25, min(int(max_pct), int(speed_pct)))
    return f"{clamped:+d}%"


def resolve_segment_voice(seg: Segment, settings: AppSettings) -> str:
    """Pick the Edge-TTS voice for a segment from the global voice mode.

    - ``auto``: use the segment's detected gender (male/female voice per segment)
    - ``male`` / ``female``: force that single voice for every segment
    """
    male_voice = settings.male_voice or KHMER_VOICES["M"]
    female_voice = settings.female_voice or KHMER_VOICES["F"]
    mode = getattr(settings, "edge_voice_mode", "auto")
    if mode == "male":
        return male_voice
    if mode == "female":
        return female_voice
    return female_voice if seg.gender == "F" else male_voice


# Auto-fit caps: above this rate speech gets too chipmunky, but a complete
# sentence at +90% is still better than a hard mid-word cut in the final mix.
AUTO_FIT_MAX_PCT = 90
AUTO_FIT_MARGIN_PCT = 5
AUTO_FIT_ATTEMPTS = 2


def _fit_rate_pct(current_pct: int, tts_dur: float, slot: float) -> int:
    """Estimate the absolute Edge-TTS rate % needed to fit ``tts_dur`` into ``slot``."""
    ratio = max(1.0, float(tts_dur) / max(0.1, float(slot)))
    implied = (1.0 + float(current_pct) / 100.0) * ratio
    needed = int(round((implied - 1.0) * 100.0)) + AUTO_FIT_MARGIN_PCT
    return min(max(int(current_pct) + 5, needed), AUTO_FIT_MAX_PCT)


async def _synthesize_with_autofit(
    text: str,
    voice: str,
    seg: Segment,
    out_path: Path,
    progress_cb: Optional[Callable[[str, float], None]] = None,
    progress_frac: float = 0.0,
    on_retry: Optional[Callable[[int, int, Exception], None]] = None,
) -> float:
    """Synthesize a segment, then re-synthesize faster when it overflows its slot.

    Returns the final audio duration. Overflow beyond the slot is what makes the
    mixer hard-cut a clip mid-sentence, so fitting the speech rate is what keeps
    sentences complete.
    """
    dur = await _synthesize_edge_tts_file(text, voice, seg.speed_pct, out_path, on_retry=on_retry)
    used_pct = int(seg.speed_pct)

    slot = seg.slot_duration
    attempts = 0
    while slot > 0.3 and dur > slot * 1.02 and attempts < AUTO_FIT_ATTEMPTS:
        attempts += 1
        new_pct = _fit_rate_pct(used_pct, dur, slot)
        if new_pct <= used_pct + 2:
            break  # already at the cap
        if progress_cb:
            progress_cb(
                f"Auto-fit segment #{seg.id}: speech {dur:.2f}s > slot {slot:.2f}s, retrying at {new_pct:+d}%...",
                progress_frac,
            )
        dur2 = await _synthesize_edge_tts_file(
            text,
            voice,
            new_pct,
            out_path,
            on_retry=on_retry,
            max_pct=AUTO_FIT_MAX_PCT,
        )
        if dur2 <= dur:
            used_pct = new_pct
            dur = dur2
        if dur <= slot * 1.02:
            break

    seg.auto_speed_pct = used_pct if attempts else 0
    return dur


async def _edge_tts_save_with_retries(
    text: str,
    voice: str,
    rate_str: str,
    dest: Path,
    attempts: int = EDGE_TTS_ATTEMPTS,
    on_retry: Optional[Callable[[int, int, Exception], None]] = None,
) -> None:
    """Synthesize ``text`` to ``dest``, retrying transient empty-audio responses."""
    last_err: Optional[Exception] = None
    total = max(1, attempts)
    for attempt in range(total):
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.unlink(missing_ok=True)
            comm = edge_tts.Communicate(text=text, voice=voice, rate=rate_str)
            await comm.save(str(dest))
            if dest.is_file() and dest.stat().st_size > 0:
                return
            raise RuntimeError("Edge-TTS produced an empty audio file.")
        except Exception as exc:
            last_err = exc
            if attempt < total - 1:
                if on_retry is not None:
                    on_retry(attempt + 1, total, exc)
                delay = min(EDGE_TTS_MAX_DELAY, EDGE_TTS_BASE_DELAY * (2**attempt))
                await asyncio.sleep(delay + random.uniform(0.0, 0.4))
    raise RuntimeError(f"Edge-TTS failed after {total} attempts: {last_err}") from last_err


def _split_text_for_fallback(text: str) -> Optional[tuple[str, str]]:
    """Split an utterance in two at a safe boundary near the middle.

    Khmer normally has no spaces between words, so splitting only at spaces or
    punctuation rarely applies. We therefore also accept a base consonant or
    independent vowel as a start-of-syllable boundary (never a coeng subscript).
    """
    normalized = " ".join(text.split())
    if len(normalized) < 12:
        return None

    middle = len(normalized) // 2
    candidates: list[int] = []
    for index in range(1, len(normalized)):
        ch = normalized[index]
        prev = normalized[index - 1]
        if ch.isspace() or ch in "។!?,;:…—-":
            candidates.append(index + 1)
        elif 0x1780 <= ord(ch) <= 0x17B3 and prev != "\u17d2":
            candidates.append(index)
        elif ch.isalpha() and prev.isspace():
            candidates.append(index)

    candidates = [pos for pos in candidates if 4 <= pos <= len(normalized) - 4]
    if not candidates:
        return None

    word_starts = [
        pos
        for pos in candidates
        if any(normalized.startswith(word, pos) for word in KHMER_COMMON_WORD_STARTS)
    ]
    best_pos = min(word_starts or candidates, key=lambda pos: abs(pos - middle))
    left, right = normalized[:best_pos].strip(), normalized[best_pos:].strip()
    if len(left) < 4 or len(right) < 4:
        return None
    return left, right


async def _synthesize_edge_tts_file(
    text: str,
    voice: str,
    speed_pct: int,
    out_path: Path,
    retries: int = EDGE_TTS_ATTEMPTS,
    on_retry: Optional[Callable[[int, int, Exception], None]] = None,
    max_pct: int = 35,
) -> float:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rate_str = format_edge_tts_rate(speed_pct, max_pct=max_pct)
    tmp_path = out_path.with_suffix(".mp3.tmp")

    try:
        await _edge_tts_save_with_retries(
            text, voice, rate_str, tmp_path, attempts=retries, on_retry=on_retry
        )
    except Exception as primary_error:
        # Last resort: synthesize the two halves separately and join the MP3 streams.
        parts = _split_text_for_fallback(text)
        if not parts:
            raise RuntimeError(
                f"Edge-TTS failed after {retries} attempts: {primary_error}"
            ) from primary_error
        part_paths: list[Path] = []
        try:
            for index, part in enumerate(parts):
                part_path = tmp_path.with_name(f"{tmp_path.name}.part{index}")
                part_paths.append(part_path)
                await _edge_tts_save_with_retries(
                    part,
                    voice,
                    rate_str,
                    part_path,
                    attempts=max(4, retries // 2),
                    on_retry=on_retry,
                )
            tmp_path.write_bytes(b"".join(p.read_bytes() for p in part_paths))
        except Exception as split_error:
            raise RuntimeError(
                f"Edge-TTS failed after {retries} attempts, and the split retry also failed: "
                f"{split_error}"
            ) from split_error
        finally:
            for part_path in part_paths:
                part_path.unlink(missing_ok=True)

    tmp_path.replace(out_path)
    return probe_audio_duration(out_path)


async def synthesize_single_segment_async(
    project: ProjectState,
    seg: Segment,
    settings: AppSettings,
    force: bool = True,
) -> Path:
    """Synthesize or load cached Khmer MP3 for a single segment."""
    text = (seg.khmer_text or "").strip()
    if not text:
        raise ValueError(f"Segment #{seg.id} has empty Khmer text.")

    voice = resolve_segment_voice(seg, settings)
    seg.voice = voice
    out_path = project.project_dir / f"seg_{seg.id:04d}.mp3"
    sig = seg.compute_tts_signature()

    cached_ok = (
        not force
        and out_path.is_file()
        and seg.tts_signature == sig
        and out_path.stat().st_size > 0
    )
    # Pre-auto-fit cache: an overflowing cached clip without a recorded auto-fit
    # rate predates the fitting pass - re-synthesize it once so it fits.
    if cached_ok and seg.has_duration_overflow and not seg.auto_speed_pct:
        cached_ok = False

    if cached_ok:
        if seg.tts_duration <= 0.0:
            seg.tts_duration = probe_audio_duration(out_path)
        seg.tts_audio_path = str(out_path)
        return out_path

    dur = await _synthesize_with_autofit(text, voice, seg, out_path)
    seg.tts_audio_path = str(out_path)
    seg.tts_duration = round(dur, 3)
    seg.tts_signature = sig
    save_project(project)
    return out_path


def synthesize_single_segment(
    project: ProjectState,
    seg: Segment,
    settings: AppSettings,
    force: bool = True,
) -> Path:
    """Synchronous wrapper for single-segment synthesis (safe to call from worker threads)."""
    return asyncio.run(synthesize_single_segment_async(project, seg, settings, force=force))


async def synthesize_project_segments_async(
    project: ProjectState,
    settings: AppSettings,
    force: bool = False,
    concurrency: int = 4,
    progress_cb: ProgressCallback = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[int, int]:
    """Synthesize all segments with asyncio.Semaphore(4) and disk cache reuse."""
    targets = [seg for seg in project.segments if (seg.khmer_text or "").strip()]
    if not targets:
        raise ValueError("No Khmer text found on segments. Run 'Translate' first.")

    sem = asyncio.Semaphore(max(1, int(concurrency)))
    total = len(targets)
    done_count = 0
    synthesized = 0
    skipped_cached = 0
    lock = asyncio.Lock()

    async def _worker(seg: Segment) -> None:
        nonlocal done_count, synthesized, skipped_cached
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("TTS synthesis cancelled by user.")

        voice = resolve_segment_voice(seg, settings)
        seg.voice = voice
        out_path = project.project_dir / f"seg_{seg.id:04d}.mp3"
        sig = seg.compute_tts_signature()

        cached_ok = (
            not force
            and out_path.is_file()
            and seg.tts_signature == sig
            and out_path.stat().st_size > 0
        )
        # Pre-auto-fit cache: overflowing cached clips get re-synthesized once.
        if cached_ok and seg.has_duration_overflow and not seg.auto_speed_pct:
            cached_ok = False

        if cached_ok:
            if seg.tts_duration <= 0.0:
                seg.tts_duration = probe_audio_duration(out_path)
            seg.tts_audio_path = str(out_path)
            async with lock:
                done_count += 1
                skipped_cached += 1
                if progress_cb:
                    progress_cb(
                        f"Dubbing Khmer TTS ({done_count}/{total}, {skipped_cached} cached)...",
                        done_count / total,
                    )
            return

        async with sem:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("TTS synthesis cancelled by user.")

            def _retry_notice(attempt: int, attempts_total: int, exc: Exception) -> None:
                if progress_cb:
                    progress_cb(
                        f"Retrying TTS for segment #{seg.id} "
                        f"(attempt {attempt}/{attempts_total}): {type(exc).__name__}",
                        done_count / total if total else 0.0,
                    )

            dur = await _synthesize_with_autofit(
                seg.khmer_text.strip(),
                voice,
                seg,
                out_path,
                progress_cb=progress_cb,
                progress_frac=done_count / total if total else 0.0,
                on_retry=_retry_notice,
            )
            seg.tts_audio_path = str(out_path)
            seg.tts_duration = round(dur, 3)
            seg.tts_signature = sig

        async with lock:
            done_count += 1
            synthesized += 1
            if done_count % 10 == 0 or done_count == total:
                save_project(project)
            if progress_cb:
                progress_cb(
                    f"Dubbing Khmer TTS ({done_count}/{total})...",
                    done_count / total,
                )

    results = await asyncio.gather(*(_worker(seg) for seg in targets), return_exceptions=True)

    failures = [
        (seg, result) for seg, result in zip(targets, results) if isinstance(result, BaseException)
    ]
    for _, result in failures:
        if isinstance(result, InterruptedError):
            save_project(project)
            raise result

    save_project(project)

    if failures:
        failed_ids = ", ".join(f"#{seg.id}" for seg, _ in failures)
        if progress_cb:
            progress_cb(
                f"Khmer TTS finished: {synthesized} synthesized, {skipped_cached} cached, "
                f"{len(failures)} failed ({failed_ids}).",
                1.0,
            )
        raise RuntimeError(
            f"Khmer TTS finished, but {len(failures)} of {total} segment(s) failed: {failed_ids}. "
            "Successful segments are cached, so running 'Dub All (TTS)' again retries only the failures. "
            f"First error: {failures[0][1]}"
        )

    if progress_cb:
        progress_cb(
            f"Khmer TTS complete: {synthesized} synthesized, {skipped_cached} cached.",
            1.0,
        )
    return synthesized, skipped_cached


def synthesize_project_segments(
    project: ProjectState,
    settings: AppSettings,
    force: bool = False,
    concurrency: int = 4,
    progress_cb: ProgressCallback = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[int, int]:
    """Run concurrent Edge-TTS synthesis from synchronous/worker-thread context."""
    return asyncio.run(
        synthesize_project_segments_async(
            project,
            settings,
            force=force,
            concurrency=concurrency,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
    )
