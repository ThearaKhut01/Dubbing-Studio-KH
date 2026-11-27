"""Multi-video batch dubbing queue manager with resume support and fault isolation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import threading
import traceback
from typing import Callable, Optional
import uuid

from config import (
    AppSettings,
    EXPORTS_BATCH_DIR,
    SUPPORTED_VIDEO_EXTS,
    WORKSPACE_DIR,
    create_project,
    load_project,
    save_project,
)
from core.audio_separator import probe_media_info, separate_vocals_and_sfx
from core.gender_detector import detect_genders_and_extract_refs
from core.mixer_exporter import export_project_mp4, export_project_srt
from core.synthesizer import synthesize_project_segments
from core.transcriber import transcribe_project_audio
from core.translator import translate_project_segments

BATCH_STATE_PATH = WORKSPACE_DIR / "batch_queue.json"


@dataclass
class BatchPreset:
    """Shared preset applied across all videos in the batch queue."""

    source_language: str = "auto"
    translation_provider: str = "gemini"
    sfx_volume_db: float = -2.0
    ducking_db: float = -10.0
    burn_subtitles: bool = False
    output_dir: str = str(EXPORTS_BATCH_DIR)

    @classmethod
    def from_settings(cls, settings: AppSettings) -> "BatchPreset":
        return cls(
            source_language=settings.source_language,
            translation_provider=settings.translation_provider,
            sfx_volume_db=settings.sfx_volume_db,
            ducking_db=settings.ducking_db,
            burn_subtitles=settings.burn_subtitles,
            output_dir=settings.batch_output_dir or str(EXPORTS_BATCH_DIR),
        )


@dataclass
class BatchItem:
    """Single queued video job inside the multi-video batch runner."""

    item_id: str
    video_path: str
    filename: str
    duration: float = 0.0
    status: str = "Queued"
    progress: float = 0.0
    stage_detail: str = "Waiting in queue"
    error: str = ""
    project_id: str = ""
    output_mp4_path: str = ""
    output_srt_path: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "BatchItem":
        return cls(
            item_id=str(data.get("item_id", uuid.uuid4().hex[:8])),
            video_path=str(data.get("video_path", "")),
            filename=str(data.get("filename", "")),
            duration=float(data.get("duration", 0.0)),
            status=str(data.get("status", "Queued")),
            progress=float(data.get("progress", 0.0)),
            stage_detail=str(data.get("stage_detail", "")),
            error=str(data.get("error", "")),
            project_id=str(data.get("project_id", "")),
            output_mp4_path=str(data.get("output_mp4_path", "")),
            output_srt_path=str(data.get("output_srt_path", "")),
        )


class BatchRunner:
    """Sequential background queue with per-file progress, resume, and error isolation."""

    def __init__(self) -> None:
        self.items: list[BatchItem] = []
        self.is_running: bool = False
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self.load_queue()

    def load_queue(self) -> None:
        if not BATCH_STATE_PATH.is_file():
            return
        try:
            raw = json.loads(BATCH_STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                self.items = [BatchItem.from_dict(x) for x in raw if isinstance(x, dict)]
                # Reset stale mid-flight statuses on restart
                for item in self.items:
                    if item.status in ("Separating SFX", "Transcribing", "Translating", "Dubbing", "Exporting"):
                        item.status = "Queued"
                        item.stage_detail = "Ready to resume"
        except Exception:
            self.items = []

    def save_queue(self) -> None:
        WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = BATCH_STATE_PATH.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps([i.to_dict() for i in self.items], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp, BATCH_STATE_PATH)

    def add_files(self, file_paths: list[str | Path]) -> int:
        added = 0
        existing = {str(Path(it.video_path).resolve()) for it in self.items}
        for fp in file_paths:
            p = Path(fp).resolve()
            if not p.is_file() or p.suffix.lower() not in SUPPORTED_VIDEO_EXTS:
                continue
            if str(p) in existing:
                continue
            dur = 0.0
            try:
                dur = float(probe_media_info(p)["duration"])
            except Exception:
                dur = 0.0
            self.items.append(
                BatchItem(
                    item_id=uuid.uuid4().hex[:8],
                    video_path=str(p),
                    filename=p.name,
                    duration=dur,
                    status="Queued",
                    progress=0.0,
                    stage_detail="Queued",
                )
            )
            existing.add(str(p))
            added += 1
        if added > 0:
            self.save_queue()
        return added

    def add_folder(self, folder_path: str | Path) -> int:
        folder = Path(folder_path)
        if not folder.is_dir():
            return 0
        files = sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_VIDEO_EXTS
        )
        return self.add_files(files)

    def remove_item(self, item_id: str) -> None:
        with self._lock:
            self.items = [it for it in self.items if it.item_id != item_id or it.status not in ("Queued", "Completed", "Failed", "Cancelled")]
            self.save_queue()

    def clear_finished(self) -> None:
        with self._lock:
            self.items = [it for it in self.items if it.status not in ("Completed", "Failed", "Cancelled")]
            self.save_queue()

    def retry_failed(self) -> None:
        with self._lock:
            for it in self.items:
                if it.status in ("Failed", "Cancelled"):
                    it.status = "Queued"
                    it.error = ""
                    it.stage_detail = "Queued for retry"
            self.save_queue()

    def cancel(self) -> None:
        self._cancel_event.set()

    def start(
        self,
        base_settings: AppSettings,
        preset: BatchPreset,
        on_update: Optional[Callable[[], None]] = None,
    ) -> bool:
        if self.is_running:
            return False

        queued = [it for it in self.items if it.status == "Queued"]
        if not queued:
            return False

        self._cancel_event.clear()
        self.is_running = True

        def _notify() -> None:
            self.save_queue()
            if on_update:
                try:
                    on_update()
                except Exception:
                    pass

        def _run_loop() -> None:
            try:
                out_dir = Path(preset.output_dir or str(EXPORTS_BATCH_DIR))
                out_dir.mkdir(parents=True, exist_ok=True)

                # Clone settings with batch preset overrides without mutating global UI settings unexpectedly
                run_settings = AppSettings.from_dict(base_settings.to_dict())
                run_settings.source_language = preset.source_language
                run_settings.translation_provider = preset.translation_provider
                run_settings.sfx_volume_db = preset.sfx_volume_db
                run_settings.ducking_db = preset.ducking_db
                run_settings.burn_subtitles = preset.burn_subtitles

                for item in self.items:
                    if self._cancel_event.is_set():
                        break
                    if item.status != "Queued":
                        continue

                    try:
                        self._process_single_item(item, run_settings, preset, out_dir, _notify)
                    except InterruptedError:
                        item.status = "Cancelled"
                        item.stage_detail = "Cancelled by user"
                        _notify()
                        break
                    except Exception as exc:
                        # Fault isolation: record error and continue to next queued video
                        item.status = "Failed"
                        item.error = f"{exc}\n{traceback.format_exc(limit=3)}"
                        item.stage_detail = f"Failed: {exc}"
                        _notify()
                        continue
            finally:
                self.is_running = False
                _notify()

        self._worker_thread = threading.Thread(target=_run_loop, name="BatchRunnerThread", daemon=True)
        self._worker_thread.start()
        return True

    def _process_single_item(
        self,
        item: BatchItem,
        settings: AppSettings,
        preset: BatchPreset,
        out_dir: Path,
        notify: Callable[[], None],
    ) -> None:
        # Load existing project if resuming, otherwise create new workspace project
        project = None
        if item.project_id:
            proj_dir = WORKSPACE_DIR / item.project_id
            if (proj_dir / "project.json").is_file():
                project = load_project(proj_dir)

        if project is None:
            project = create_project(item.video_path, settings, duration=item.duration)
            item.project_id = project.project_id

        project.source_language = preset.source_language
        project.sfx_volume_db = preset.sfx_volume_db
        project.ducking_db = preset.ducking_db
        project.burn_subtitles = preset.burn_subtitles
        save_project(project)

        def _stage_cb(status_label: str, base_p: float, span_p: float):
            def _inner(msg: str, frac: float) -> None:
                item.status = status_label
                item.stage_detail = msg
                item.progress = round(min(0.99, base_p + frac * span_p), 3)
                notify()
            return _inner

        # 1. Separate SFX (skip if already separated for resume)
        has_stems = (
            bool(project.vocals_path)
            and Path(project.vocals_path).is_file()
            and bool(project.no_vocals_path)
            and Path(project.no_vocals_path).is_file()
        )
        if not has_stems:
            item.status = "Separating SFX"
            item.progress = 0.02
            notify()
            separate_vocals_and_sfx(
                project,
                settings,
                progress_cb=_stage_cb("Separating SFX", 0.02, 0.23),
                cancel_event=self._cancel_event,
            )

        if project.duration > 0 and item.duration <= 0:
            item.duration = project.duration

        # 2. Transcribe + Gender Detection (skip if segments already populated)
        if not project.segments:
            item.status = "Transcribing"
            item.progress = 0.25
            notify()
            transcribe_project_audio(
                project,
                settings,
                progress_cb=_stage_cb("Transcribing", 0.25, 0.17),
                cancel_event=self._cancel_event,
            )
            detect_genders_and_extract_refs(
                project,
                settings,
                progress_cb=_stage_cb("Transcribing", 0.42, 0.05),
                cancel_event=self._cancel_event,
            )

        # 3. Translate (resumes incrementally from project.json)
        item.status = "Translating"
        item.progress = 0.48
        notify()
        translate_project_segments(
            project,
            settings,
            force=False,
            progress_cb=_stage_cb("Translating", 0.48, 0.20),
            cancel_event=self._cancel_event,
        )

        # 4. Synthesize Khmer TTS (uses disk cache)
        item.status = "Dubbing"
        item.progress = 0.68
        notify()
        synthesize_project_segments(
            project,
            settings,
            force=False,
            concurrency=4,
            progress_cb=_stage_cb("Dubbing", 0.68, 0.17),
            cancel_event=self._cancel_event,
        )

        # 5. Export SRT + MP4 to batch output dir
        item.status = "Exporting"
        item.progress = 0.85
        notify()
        stem = Path(item.filename).stem
        srt_out = out_dir / f"{stem}_kh.srt"
        mp4_out = out_dir / f"{stem}_kh_dubbed.mp4"
        export_project_srt(project, srt_out, use_khmer=True)
        export_project_mp4(
            project,
            out_mp4_path=mp4_out,
            burn_subtitles=preset.burn_subtitles,
            progress_cb=_stage_cb("Exporting", 0.85, 0.14),
            cancel_event=self._cancel_event,
        )

        item.output_srt_path = str(srt_out)
        item.output_mp4_path = str(mp4_out)
        item.status = "Completed"
        item.progress = 1.0
        item.error = ""
        item.stage_detail = f"Saved {mp4_out.name}"
        notify()
