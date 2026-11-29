"""Dubbing Studio KH - CapCut-Style Dark-Mode NLE & Batch Khmer Dubbing Studio."""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
import asyncio
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Optional
import uuid

from fastapi import HTTPException
from fastapi.responses import FileResponse
from nicegui import app, events, run, ui

from config import (
    AppSettings,
    BASE_DIR,
    CUSTOM_API_PRESETS,
    EXPORTS_BATCH_DIR,
    EXPORTS_DIR,
    GEMINI_MODEL_CHOICES,
    KHMER_VOICES,
    ORIGINAL_VOICE_MODE_OPTIONS,
    ProjectState,
    SOURCE_LANGUAGE_OPTIONS,
    SUPPORTED_VIDEO_EXTS,
    VOICE_LABELS,
    VOICE_MODE_OPTIONS,
    VOXCPM2_GENRE_PRESETS,
    WORKSPACE_DIR,
    create_project,
    delete_workspace_project,
    ensure_base_dirs,
    format_timestamp_short,
    list_workspace_projects,
    load_project,
    load_settings,
    parse_timestamp_str,
    save_project,
    save_settings,
)
from core.gemini_pool import get_pool
from core.subtitle_studio import FONT_CHOICES, SubtitleStyleManager, studio_dict_for_project
from core.video_edit import (
    ACODEC_BY_CONTAINER,
    ASPECT_PRESETS,
    FPS_CHOICES,
    QUALITY_PRESETS,
    RESOLUTION_PRESETS,
    VCODEC_CHOICES,
)
from core.audio_separator import (
    compute_waveform_peaks,
    probe_media_info,
    separate_vocals_and_sfx,
)
from core.batch_runner import BatchPreset, BatchRunner
from core.gender_detector import detect_genders_and_extract_refs
from core.mixer_exporter import (
    build_dubbed_mix_wav,
    export_project_mp4,
    export_project_srt,
)
from core.model_manager import (
    delete_demucs_model,
    delete_nllb_model,
    delete_whisper_model,
    detect_hardware,
    download_demucs_model,
    download_nllb_model,
    download_whisper_model,
    get_other_models_status,
    get_whisper_models_status,
)
from core.synthesizer import (
    synthesize_project_segments,
    synthesize_single_segment,
)
from core.transcriber import (
    parse_srt_file,
    transcribe_project_audio,
)
from core.translator import (
    list_gemini_models,
    test_custom_api_connection,
    test_gemini_connection,
    translate_project_segments,
)

PAGE_SIZE = 50
ensure_base_dirs()

# Serve static font assets and media files
app.add_static_files("/assets", str(BASE_DIR / "assets"))


@app.get("/api/video/{project_id}")
def serve_project_video(project_id: str) -> FileResponse:
    proj_dir = WORKSPACE_DIR / project_id
    if not (proj_dir / "project.json").is_file():
        raise HTTPException(status_code=404, detail="Project not found")
    proj = load_project(proj_dir)
    vpath = Path(proj.video_path)
    if not vpath.is_file():
        raise HTTPException(status_code=404, detail="Video file not found")
    return FileResponse(path=str(vpath), filename=vpath.name)


@app.get("/api/audio/{project_id}/{filename}")
def serve_project_audio(project_id: str, filename: str) -> FileResponse:
    safe_name = Path(filename).name
    fpath = WORKSPACE_DIR / project_id / safe_name
    if not fpath.is_file():
        raise HTTPException(status_code=404, detail="Audio file not found")
    return FileResponse(path=str(fpath), filename=safe_name)


def _pick_native_files(multiple: bool = False, folder: bool = False) -> list[str]:
    """Open native OS file/folder dialog from an IO thread when tkinter is available."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            if folder:
                chosen = filedialog.askdirectory(title="Select Video Folder")
                return [chosen] if chosen else []
            filetypes = [
                ("Video Files", "*.mp4 *.mkv *.mov *.avi *.webm"),
                ("All Files", "*.*"),
            ]
            if multiple:
                files = filedialog.askopenfilenames(title="Select Videos for Batch Queue", filetypes=filetypes)
                return list(files) if files else []
            file = filedialog.askopenfilename(title="Select Video File", filetypes=filetypes)
            return [file] if file else []
        finally:
            root.destroy()
    except Exception:
        return []


def _pick_native_srt() -> str:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            return filedialog.askopenfilename(
                title="Import SRT Subtitle File",
                filetypes=[("Subtitle Files", "*.srt"), ("All Files", "*.*")],
            )
        finally:
            root.destroy()
    except Exception:
        return ""


@dataclass
class TaskStatus:
    """Thread-safe shared status polled by NiceGUI ui.timer."""

    running: bool = False
    label: str = "Ready"
    progress: float = 0.0
    error: str = ""
    dirty: bool = False
    refresh_timeline: bool = False
    refresh_script: bool = False
    refresh_models: bool = False


class StudioController:
    """Per-session studio state and background pipeline orchestration."""

    def __init__(self) -> None:
        self.settings: AppSettings = load_settings()
        self.project: Optional[ProjectState] = None
        self.batch_runner = BatchRunner()
        self.task = TaskStatus()
        self.cancel_event = threading.Event()

        # Editor UI State
        self.selected_seg_id: Optional[int] = None
        self.current_page: int = 1
        self.search_query: str = ""
        self.playhead_sec: float = 0.0
        self.timeline_zoom_px_per_sec: float = 40.0
        self.audio_preview_mode: str = "original"  # "original" | "dubbed"
        self.vocals_peaks: list[float] = []
        self.sfx_peaks: list[float] = []

        # Modals & UI callbacks populated when page builds
        self.render_callbacks: dict[str, Callable[[], None]] = {}

        # In-app console log (shown below the timeline)
        self.console_lines: deque[tuple[int, str]] = deque(maxlen=500)
        self.console_seq: int = 0
        self.console_sent_seq: int = 0
        self._console_progress_mark: float = -1.0

        # Subtitle/Video Studio state
        self.studio_editing: bool = False
        self.undo_stack: list[list[dict]] = []
        self.redo_stack: list[list[dict]] = []

    # ------------------------------------------------------------------
    # Studio undo/redo (segment timing/text snapshots)
    # ------------------------------------------------------------------
    def push_undo(self) -> None:
        if not self.project:
            return
        self.undo_stack.append(
            [{"id": s.id, "start": s.start, "end": s.end, "khmer_text": s.khmer_text} for s in self.project.segments]
        )
        if len(self.undo_stack) > 60:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def undo(self) -> bool:
        if not self.undo_stack or not self.project:
            return False
        self.redo_stack.append(
            [{"id": s.id, "start": s.start, "end": s.end, "khmer_text": s.khmer_text} for s in self.project.segments]
        )
        self._restore_segments(self.undo_stack.pop())
        return True

    def redo(self) -> bool:
        if not self.redo_stack or not self.project:
            return False
        self.undo_stack.append(
            [{"id": s.id, "start": s.start, "end": s.end, "khmer_text": s.khmer_text} for s in self.project.segments]
        )
        self._restore_segments(self.redo_stack.pop())
        return True

    def _restore_segments(self, snapshot: list[dict]) -> None:
        if not self.project:
            return
        by_id = {s.id: s for s in self.project.segments}
        for entry in snapshot:
            seg = by_id.get(int(entry["id"]))
            if seg:
                seg.start = float(entry["start"])
                seg.end = float(entry["end"])
                seg.khmer_text = str(entry["khmer_text"])
        save_project(self.project)
        self.selected_seg_id = self.project.segments[0].id if self.project.segments else None
        cb = self.render_callbacks.get("render_all")
        if cb:
            cb()

    def log_console(self, message: str, level: str = "info") -> None:
        """Append a timestamped line to the in-app console buffer."""
        msg = " ".join(str(message).split())
        if not msg:
            return
        icons = {"info": "•", "success": "✔", "warning": "⚠", "error": "✖"}
        stamp = time.strftime("%H:%M:%S")
        self.console_seq += 1
        self.console_lines.append((self.console_seq, f"[{stamp}] {icons.get(level, '•')} {msg}"))

    def load_or_create_recent(self) -> None:
        """Load most recent workspace project if one exists (never downloads models)."""
        if not WORKSPACE_DIR.is_dir():
            return
        candidates = list_workspace_projects()
        if candidates:
            try:
                self.open_project_dir(candidates[0])
            except Exception:
                pass

    def open_project_dir(self, proj_dir: str | Path) -> None:
        self.project = load_project(proj_dir)
        self.selected_seg_id = self.project.segments[0].id if self.project.segments else None
        self.current_page = 1
        self.playhead_sec = 0.0
        self._refresh_waveform_peaks()

    def close_project(self) -> None:
        """Unload the current project from the editor (files on disk are untouched)."""
        self.project = None
        self.selected_seg_id = None
        self.current_page = 1
        self.playhead_sec = 0.0
        self.vocals_peaks = []
        self.sfx_peaks = []

    def _refresh_waveform_peaks(self) -> None:
        self.vocals_peaks = []
        self.sfx_peaks = []
        if not self.project:
            return
        if self.project.vocals_path and Path(self.project.vocals_path).is_file():
            self.vocals_peaks, dur = compute_waveform_peaks(self.project.vocals_path)
            if self.project.duration <= 0 and dur > 0:
                self.project.duration = dur
        if self.project.no_vocals_path and Path(self.project.no_vocals_path).is_file():
            self.sfx_peaks, _ = compute_waveform_peaks(self.project.no_vocals_path)

    def import_video(self, video_path: str | Path) -> ProjectState:
        p = Path(video_path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Video file not found: {p}")
        dur = 0.0
        try:
            dur = float(probe_media_info(p)["duration"])
        except Exception:
            pass
        self.project = create_project(p, self.settings, duration=dur)
        self.selected_seg_id = None
        self.current_page = 1
        self.playhead_sec = 0.0
        self.vocals_peaks = []
        self.sfx_peaks = []
        return self.project

    def selected_segment(self):
        if not self.project or self.selected_seg_id is None:
            return None
        return self.project.get_segment(self.selected_seg_id)

    def filtered_segments(self):
        if not self.project:
            return []
        q = self.search_query.strip().lower()
        if not q:
            return self.project.segments
        return [
            s
            for s in self.project.segments
            if q in s.source_text.lower() or q in s.khmer_text.lower() or str(s.id) == q
        ]

    def total_pages(self) -> int:
        total = len(self.filtered_segments())
        return max(1, math.ceil(total / PAGE_SIZE))

    def active_subtitle_at(self, t: float) -> str:
        if not self.project:
            return ""
        for seg in self.project.segments:
            if seg.start <= t <= seg.end:
                return seg.khmer_text or seg.source_text
        return ""

    def run_background(
        self,
        name: str,
        fn: Callable[[Callable[[str, float], None]], Any],
        on_done: Optional[Callable[[], None]] = None,
    ) -> bool:
        if self.task.running:
            ui.notify("Another pipeline job is already running. Wait or click Cancel.", type="warning")
            return False

        self.cancel_event.clear()
        self.task.running = True
        self.task.label = f"Starting {name}..."
        self.task.progress = 0.01
        self.task.error = ""
        self.task.dirty = True
        self._console_progress_mark = -1.0
        self.log_console(f"{name} started", "info")

        def _progress(msg: str, frac: float) -> None:
            self.task.label = msg
            self.task.progress = max(0.0, min(1.0, float(frac)))
            self.task.dirty = True
            # Log progress at ~10% steps so the console stays readable.
            if self._console_progress_mark < 0 or abs(self.task.progress - self._console_progress_mark) >= 0.1:
                self._console_progress_mark = self.task.progress
                self.log_console(msg, "info")

        def _worker() -> None:
            try:
                fn(_progress)
                self.task.progress = 1.0
                if not self.task.label:
                    self.task.label = f"{name} complete."
                self.log_console(f"{name} complete.", "success")
                if on_done:
                    on_done()
            except InterruptedError as exc:
                self.task.label = str(exc) or f"{name} cancelled."
                self.task.error = ""
                self.log_console(f"{name} cancelled: {exc}", "warning")
            except Exception as exc:
                self.task.error = str(exc)
                self.task.label = f"Error: {exc}"
                self.log_console(f"{name} failed: {exc}", "error")
            finally:
                self.task.running = False
                self.task.dirty = True

        threading.Thread(target=_worker, name=f"Worker-{name}", daemon=True).start()
        return True


HEAD_HTML = r"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Khmer:wght@400;600;700&display=swap" rel="stylesheet">
<script src="https://unpkg.com/wavesurfer.js@7/dist/wavesurfer.min.js"></script>
<style>
  @font-face {
    font-family: 'NotoSansKhmerLocal';
    src: url('/assets/fonts/NotoSansKhmer-Bold.ttf') format('truetype');
    font-weight: 700;
    font-style: normal;
  }
  :root {
    --bg-root: #0D0D0D;
    --bg-panel: #161618;
    --bg-card: #1D1D21;
    --border-subtle: #2A2A30;
    --accent: #00E5FF;
  }
  body, .nicegui-content, .q-page {
    background-color: #0D0D0D !important;
    color: #E5E7EB !important;
    font-family: 'Inter', 'Noto Sans Khmer', 'NotoSansKhmerLocal', sans-serif !important;
    margin: 0;
    padding: 0 !important;
    width: 100%;
    max-width: 100vw;
    overflow-x: hidden;
    box-sizing: border-box;
  }
  .nle-video-wrap {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    background: #000;
  }
  .nle-video-wrap video {
    width: 100%;
    height: 100%;
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    display: block;
    background: #000;
  }
  .khmer-font {
    font-family: 'Noto Sans Khmer', 'NotoSansKhmerLocal', 'Khmer UI', sans-serif !important;
  }
  .nle-panel {
    background: #161618;
    border: 1px solid #2A2A30;
    border-radius: 8px;
  }
  .nle-scroll::-webkit-scrollbar {
    width: 7px;
    height: 7px;
  }
  .nle-scroll::-webkit-scrollbar-track {
    background: #111113;
  }
  .nle-scroll::-webkit-scrollbar-thumb {
    background: #33333A;
    border-radius: 4px;
  }
  .nle-scroll::-webkit-scrollbar-thumb:hover {
    background: #00E5FF;
  }
  #nle-timeline-wrap {
    position: relative;
    padding-left: 150px;
  }
  #nle-gutter {
    position: absolute;
    left: 0;
    top: 0;
    bottom: 0;
    width: 148px;
    background: #131316;
    border: 1px solid #2A2A30;
    border-radius: 6px;
    overflow: hidden;
    z-index: 5;
    user-select: none;
  }
  .tl-gutter-cell {
    border-bottom: 1px solid #232329;
    padding: 2px 10px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    box-sizing: border-box;
  }
  .tl-gutter-title { font-size: 11px; font-weight: 700; color: #E5E7EB; line-height: 15px; }
  .tl-gutter-sub { font-size: 10px; color: #6B7280; line-height: 13px; }
  #nle-timeline-viewport {
    position: relative;
    width: 100%;
    max-width: 100%;
    min-width: 0;
    overflow-x: auto;
    overflow-y: hidden;
    background: #0C0C0F;
    border: 1px solid #2A2A30;
    border-radius: 6px;
    user-select: none;
    cursor: default;
  }
  #nle-timeline-inner { position: relative; height: 196px; min-width: 100%; }
  #nle-ruler {
    position: relative;
    height: 26px;
    background: linear-gradient(180deg, #191920, #141419);
    border-bottom: 1px solid #2E2E36;
    cursor: pointer;
    overflow: hidden;
  }
  .tl-tick-major {
    position: absolute;
    top: 0;
    bottom: 0;
    border-left: 1px solid #3E3E4A;
    padding-left: 5px;
    font: 10px/26px ui-monospace, monospace;
    color: #B9BDC7;
    pointer-events: none;
  }
  .tl-tick-minor {
    position: absolute;
    top: 19px;
    height: 7px;
    border-left: 1px solid #2A2A33;
    pointer-events: none;
  }
  #nle-playhead {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 2px;
    background: #FF3B30;
    z-index: 40;
    pointer-events: none;
    box-shadow: 0 0 8px rgba(255, 59, 48, 0.75);
  }
  #nle-playhead::before {
    content: '';
    position: absolute;
    top: 0;
    left: -5px;
    border-left: 6px solid transparent;
    border-right: 6px solid transparent;
    border-top: 8px solid #FF3B30;
  }
  #nle-time-chip {
    position: absolute;
    top: 3px;
    transform: translateX(-50%);
    background: #FF3B30;
    color: #fff;
    font: 10px/14px ui-monospace, monospace;
    padding: 1px 5px;
    border-radius: 3px;
    z-index: 45;
    pointer-events: none;
    white-space: nowrap;
    box-shadow: 0 1px 4px rgba(0,0,0,0.5);
  }
  #nle-dub-track {
    position: relative;
    height: 58px;
    border-bottom: 1px solid #232329;
    background: repeating-linear-gradient(180deg, #15151A, #15151A 28px, #131318 28px, #131318 58px);
  }
  #ws-vocals { position: relative; height: 54px; border-bottom: 1px solid #232329; background: #0F1116; }
  #ws-sfx { position: relative; height: 54px; background: #101018; }
  .tl-clip {
    position: absolute;
    top: 5px;
    height: 48px;
    border-radius: 6px;
    padding: 4px 7px;
    font-size: 11px;
    line-height: 16px;
    overflow: hidden;
    white-space: nowrap;
    text-overflow: ellipsis;
    cursor: grab;
    border: 1px solid rgba(255,255,255,0.28);
    box-sizing: border-box;
    color: #F3F4F6;
    box-shadow: 0 2px 6px rgba(0,0,0,0.45), inset 0 1px 0 rgba(255,255,255,0.10);
    transition: box-shadow 0.1s ease, filter 0.1s ease;
  }
  .tl-clip:hover { filter: brightness(1.18); }
  .tl-clip.selected {
    border: 2px solid #FFFFFF;
    box-shadow: 0 0 0 1px #00E5FF, 0 0 14px rgba(0, 229, 255, 0.55);
    z-index: 20;
  }
  .tl-clip .tl-chip {
    display: inline-block;
    font: 9px/14px ui-monospace, monospace;
    background: rgba(255,255,255,0.24);
    border-radius: 3px;
    padding: 0 4px;
    margin-right: 5px;
    vertical-align: middle;
  }
  .tl-clip .tl-ovf {
    background: rgba(239, 68, 68, 0.9);
    color: #fff;
    margin-left: 4px;
  }
  .tl-resize-handle {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 8px;
    cursor: ew-resize;
    background: rgba(255,255,255,0.18);
  }
  .tl-resize-handle:hover { background: rgba(0,229,255,0.45); }
  .tl-resize-handle.left { left: 0; border-radius: 4px 0 0 4px; }
  .tl-resize-handle.right { right: 0; border-radius: 0 4px 4px 0; }
  /* ---- Subtitle & Video Studio preview overlays ---- */
  .studio-mask {
    position: absolute;
    box-sizing: border-box;
    pointer-events: auto;
  }
  .studio-mask.editable {
    border: 2px dashed rgba(0, 229, 255, 0.75);
    cursor: move;
  }
  .studio-mask.editable.selected {
    border: 2px solid #FFD400;
    box-shadow: 0 0 10px rgba(255, 212, 0, 0.5);
  }
  .studio-mask-label {
    position: absolute;
    top: 2px;
    left: 4px;
    font: 10px ui-monospace, monospace;
    color: #00E5FF;
    background: rgba(0, 0, 0, 0.55);
    padding: 1px 4px;
    border-radius: 3px;
    pointer-events: none;
    white-space: nowrap;
  }
  .studio-mask-handle {
    position: absolute;
    width: 10px;
    height: 10px;
    background: #00E5FF;
    border: 1px solid #FFFFFF;
    border-radius: 2px;
    z-index: 5;
  }
  .studio-mask-handle.nw { left: -5px; top: -5px; cursor: nwse-resize; }
  .studio-mask-handle.ne { right: -5px; top: -5px; cursor: nesw-resize; }
  .studio-mask-handle.sw { left: -5px; bottom: -5px; cursor: nesw-resize; }
  .studio-mask-handle.se { right: -5px; bottom: -5px; cursor: nwse-resize; }
  .studio-mosaic-canvas {
    width: 100%;
    height: 100%;
    image-rendering: pixelated;
    display: block;
  }
</style>
<script>
window.DubStudioNLE = {
  wsVocals: null,
  wsSfx: null,
  pxPerSec: 40,
  duration: 60,
  clips: [],
  selectedId: null,
  playhead: 0,
  renderedRange: [0, 0],

  _fmt(t) {
    const m = Math.floor(t / 60);
    const s = Math.floor(t % 60);
    const d = Math.floor((t % 1) * 10);
    return String(m).padStart(2, '0') + ':' + String(s).padStart(2, '0') + '.' + d;
  },

  initWavesurfers(vocalsUrl, vocalsPeaks, sfxUrl, sfxPeaks, duration) {
    this.duration = Math.max(10, duration || 60);
    if (this.wsVocals) { try { this.wsVocals.destroy(); } catch(e){} this.wsVocals = null; }
    if (this.wsSfx) { try { this.wsSfx.destroy(); } catch(e){} this.wsSfx = null; }
    if (typeof WaveSurfer === 'undefined') return;

    const vEl = document.getElementById('ws-vocals');
    const sEl = document.getElementById('ws-sfx');
    if (vEl && vocalsPeaks && vocalsPeaks.length > 0) {
      this.wsVocals = WaveSurfer.create({
        container: vEl,
        height: 48,
        waveColor: '#00E5FF',
        progressColor: '#0891B2',
        cursorWidth: 0,
        interact: false,
        normalize: true,
        peaks: [vocalsPeaks],
        duration: this.duration,
      });
    }
    if (sEl && sfxPeaks && sfxPeaks.length > 0) {
      this.wsSfx = WaveSurfer.create({
        container: sEl,
        height: 48,
        waveColor: '#8B5CF6',
        progressColor: '#6D28D9',
        cursorWidth: 0,
        interact: false,
        normalize: true,
        peaks: [sfxPeaks],
        duration: this.duration,
      });
    }
    this._zoomWaves();
    this._updateGutter();
  },

  setTimelineData(clips, duration, pxPerSec, selectedId) {
    this.clips = clips || [];
    this.duration = Math.max(10, duration || 60);
    this.pxPerSec = Math.max(8, pxPerSec || 40);
    this.selectedId = selectedId;

    const totalW = Math.max(900, Math.ceil(this.duration * this.pxPerSec));
    const inner = document.getElementById('nle-timeline-inner');
    if (inner) inner.style.width = totalW + 'px';

    this._zoomWaves();
    this._updateGutter();
    this.renderRuler(totalW);
    this.renderVisibleClips(true);
    this.updatePlayhead(this.playhead);
  },

  _zoomWaves() {
    // Keep the waveform tracks in sync with the ruler/clip zoom level.
    [this.wsVocals, this.wsSfx].forEach(ws => {
      if (ws && typeof ws.zoom === 'function') {
        try { ws.zoom(this.pxPerSec); } catch(e) {}
      }
    });
  },

  _updateGutter() {
    const el = document.getElementById('nle-gutter-dub-sub');
    if (el) el.textContent = this.clips.length + ' clips • ' + this.duration.toFixed(1) + 's';
    const zoomEl = document.getElementById('nle-gutter-zoom');
    if (zoomEl) zoomEl.textContent = 'Zoom: ' + Math.round(this.pxPerSec) + ' px/s';
  },

  renderRuler(totalW) {
    const ruler = document.getElementById('nle-ruler');
    if (!ruler) return;
    let step = 1;
    if (this.pxPerSec < 6) step = 60;
    else if (this.pxPerSec < 15) step = 30;
    else if (this.pxPerSec < 28) step = 10;
    else if (this.pxPerSec < 55) step = 5;
    else if (this.pxPerSec < 110) step = 2;
    else step = 1;
    const minorStep = step / 5;

    const vp = document.getElementById('nle-timeline-viewport');
    const scrollLeft = vp ? vp.scrollLeft : 0;
    const viewW = vp ? vp.clientWidth : 1200;
    const startT = Math.max(0, Math.floor((scrollLeft - 200) / this.pxPerSec / step) * step);
    const endT = Math.min(this.duration, Math.ceil((scrollLeft + viewW + 200) / this.pxPerSec / step) * step);

    let html = '';
    for (let t = startT; t <= endT; t += step) {
      const x = Math.round(t * this.pxPerSec);
      const mins = Math.floor(t / 60);
      const secs = Math.floor(t % 60);
      const lbl = String(mins).padStart(2, '0') + ':' + String(secs).padStart(2, '0');
      html += '<div class="tl-tick-major" style="left:' + x + 'px;">' + lbl + '</div>';
      if (t + minorStep <= endT) {
        for (let k = 1; k < 5; k++) {
          const mx = Math.round((t + k * minorStep) * this.pxPerSec);
          html += '<div class="tl-tick-minor" style="left:' + mx + 'px;"></div>';
        }
      }
    }
    ruler.innerHTML = html;
  },

  renderVisibleClips(force) {
    const track = document.getElementById('nle-dub-track');
    const vp = document.getElementById('nle-timeline-viewport');
    if (!track || !vp) return;

    const scrollLeft = vp.scrollLeft;
    const viewW = vp.clientWidth || 1200;
    const winStart = Math.max(0, (scrollLeft - 300) / this.pxPerSec);
    const winEnd = (scrollLeft + viewW + 300) / this.pxPerSec;

    if (!force && Math.abs(winStart - this.renderedRange[0]) < 2 && Math.abs(winEnd - this.renderedRange[1]) < 2) {
      return;
    }
    this.renderedRange = [winStart, winEnd];
    this.renderRuler(Math.ceil(this.duration * this.pxPerSec));

    const frag = document.createDocumentFragment();
    for (const c of this.clips) {
      if (c.end < winStart || c.start > winEnd) continue;
      const left = c.start * this.pxPerSec;
      const width = Math.max(20, (c.end - c.start) * this.pxPerSec);
      const isF = c.gender === 'F';
      const el = document.createElement('div');
      el.className = 'tl-clip khmer-font' + (c.id === this.selectedId ? ' selected' : '');
      let bg = isF
        ? 'linear-gradient(180deg, rgba(190,24,93,0.72), rgba(114,10,58,0.85))'
        : 'linear-gradient(180deg, rgba(8,145,178,0.62), rgba(6,86,128,0.82))';
      if (c.overflow) bg = 'linear-gradient(180deg, rgba(220,38,38,0.68), rgba(130,18,18,0.85))';
      el.style.left = left + 'px';
      el.style.width = width + 'px';
      el.style.background = bg;
      el.dataset.id = c.id;

      const chip = document.createElement('span');
      chip.className = 'tl-chip';
      chip.textContent = '#' + c.id + (isF ? ' \u2640' : ' \u2642');
      el.appendChild(chip);

      const label = document.createElement('span');
      label.style.pointerEvents = 'none';
      label.textContent = c.text || '';
      el.appendChild(label);

      if (c.overflow) {
        const ovf = document.createElement('span');
        ovf.className = 'tl-chip tl-ovf';
        ovf.textContent = '\u26A0 OVER';
        el.appendChild(ovf);
      }

      const hL = document.createElement('div');
      hL.className = 'tl-resize-handle left';
      const hR = document.createElement('div');
      hR.className = 'tl-resize-handle right';
      el.appendChild(hL);
      el.appendChild(hR);

      this.attachClipDrag(el, c, hL, hR);
      frag.appendChild(el);
    }
    track.innerHTML = '';
    track.appendChild(frag);
  },

  attachClipDrag(el, clip, hL, hR) {
    const startDrag = (mode, ev) => {
      ev.stopPropagation();
      const startX = ev.clientX;
      const origStart = clip.start;
      const origEnd = clip.end;
      const dur = origEnd - origStart;
      this.selectedId = clip.id;
      window.emitEvent('nle-select-clip', { id: clip.id, seek: origStart });

      const onMove = (me) => {
        const dt = (me.clientX - startX) / this.pxPerSec;
        if (mode === 'move') {
          clip.start = Math.max(0, origStart + dt);
          clip.end = clip.start + dur;
        } else if (mode === 'left') {
          clip.start = Math.max(0, Math.min(origEnd - 0.15, origStart + dt));
        } else if (mode === 'right') {
          clip.end = Math.max(origStart + 0.15, origEnd + dt);
        }
        el.style.left = (clip.start * this.pxPerSec) + 'px';
        el.style.width = Math.max(20, (clip.end - clip.start) * this.pxPerSec) + 'px';
      };

      const onUp = () => {
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
        window.emitEvent('nle-move-clip', { id: clip.id, start: Number(clip.start.toFixed(3)), end: Number(clip.end.toFixed(3)) });
      };
      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
    };

    el.addEventListener('pointerdown', (e) => startDrag('move', e));
    hL.addEventListener('pointerdown', (e) => startDrag('left', e));
    hR.addEventListener('pointerdown', (e) => startDrag('right', e));
  },

  updatePlayhead(t) {
    this.playhead = Math.max(0, t || 0);
    const ph = document.getElementById('nle-playhead');
    const chip = document.getElementById('nle-time-chip');
    const x = this.playhead * this.pxPerSec;
    if (ph) ph.style.left = x + 'px';
    if (chip) {
      chip.style.left = x + 'px';
      chip.textContent = this._fmt(this.playhead);
    }
    if (this.wsVocals && this.duration > 0) {
      try { this.wsVocals.seekTo(Math.min(1, this.playhead / this.duration)); } catch(e){}
    }
    if (this.wsSfx && this.duration > 0) {
      try { this.wsSfx.seekTo(Math.min(1, this.playhead / this.duration)); } catch(e){}
    }
  },

  seekVideo(t) {
    const vid = document.getElementById('nle-video');
    if (vid && !isNaN(t)) {
      vid.currentTime = Math.max(0, t);
    }
    const dub = document.getElementById('nle-dub-audio');
    if (dub && !isNaN(t)) {
      dub.currentTime = Math.max(0, t);
    }
    this.updatePlayhead(t);
  },

  bindTimelineEvents() {
    const vp = document.getElementById('nle-timeline-viewport');
    if (!vp || vp.dataset.bound) return;
    vp.dataset.bound = '1';
    vp.addEventListener('scroll', () => this.renderVisibleClips(false));
    window.addEventListener('resize', () => { this.renderVisibleClips(true); this._zoomWaves(); });
    const ruler = document.getElementById('nle-ruler');
    if (ruler) {
      let scrubbing = false;
      const seekFromEvent = (e) => {
        const rect = ruler.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const t = Math.max(0, x / this.pxPerSec);
        this.seekVideo(t);
        window.emitEvent('nle-seek', { time: t });
      };
      ruler.addEventListener('pointerdown', (e) => {
        scrubbing = true;
        seekFromEvent(e);
      });
      ruler.addEventListener('pointermove', (e) => { if (scrubbing) seekFromEvent(e); });
      window.addEventListener('pointerup', () => { scrubbing = false; });
    }
  }
};

// ===================== Subtitle & Video Studio engine =====================

// ===================== Keyboard shortcuts (Studio timeline) =====================
if (!window.__studioKeysBound) {
  window.__studioKeysBound = true;
  window.addEventListener('keydown', (e) => {
    const tag = (e.target && e.target.tagName) || '';
    if (tag === 'INPUT' || tag === 'TEXTAREA' || (e.target && e.target.isContentEditable)) return;
    let handled = true;
    if (e.code === 'Space') window.emitEvent('nle-key-toggle-play');
    else if (e.key === 'ArrowLeft') window.emitEvent('nle-key-seek', { delta: e.shiftKey ? -1 : -0.1 });
    else if (e.key === 'ArrowRight') window.emitEvent('nle-key-seek', { delta: e.shiftKey ? 1 : 0.1 });
    else if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === 'z') window.emitEvent('nle-undo');
    else if ((e.ctrlKey || e.metaKey) && (e.key.toLowerCase() === 'y' || (e.shiftKey && e.key.toLowerCase() === 'z'))) window.emitEvent('nle-redo');
    else if (e.key.toLowerCase() === 's') window.emitEvent('nle-split-clip');
    else if (e.key.toLowerCase() === 'm') window.emitEvent('nle-merge-selected');
    else handled = false;
    if (handled) { e.preventDefault(); e.stopPropagation(); }
  });
}
// ===================== Subtitle & Video Studio engine =====================
window.DubStudioStudio = {
  state: { studio: null, style: null, masks: [], transform: null, segments: [], editing: false },
  video: null,
  contentRect: { x: 0, y: 0, w: 0, h: 0 },
  raf: null,
  selectedMaskId: null,

  bind() {
    const v = document.getElementById('nle-video');
    if (!v || this.video === v) return;
    this.video = v;
    v.addEventListener('timeupdate', () => this.renderSubtitles());
    v.addEventListener('seeked', () => { this.renderSubtitles(); this.drawMosaicOnce(); });
    v.addEventListener('loadedmetadata', () => { this.renderMasks(); this.renderSubtitles(); });
    v.addEventListener('play', () => this._startRaf());
    v.addEventListener('pause', () => { this._stopRaf(); this.drawMosaicOnce(); });
    this._startRaf();
  },

  apply(state) {
    if (state.studio !== undefined) this.state.studio = state.studio;
    if (state.style !== undefined) this.state.style = state.style;
    if (state.masks !== undefined) this.state.masks = state.masks;
    if (state.transform !== undefined) this.state.transform = state.transform;
    if (state.segments !== undefined) this.state.segments = state.segments;
    if (state.editing !== undefined) this.state.editing = state.editing;
    this.bind();
    this.applyTransform();
    this.renderMasks();
    this.renderSubtitles();
    this.drawMosaicOnce();
  },

  _contentRect() {
    const v = this.video;
    const stage = v ? v.parentElement : null;
    if (!v || !stage) return this.contentRect;
    const sw = stage.clientWidth, sh = stage.clientHeight;
    const vw = v.videoWidth || 16, vh = v.videoHeight || 9;
    const scale = Math.min(sw / vw, sh / vh);
    const w = vw * scale, h = vh * scale;
    this.contentRect = { x: (sw - w) / 2, y: (sh - h) / 2, w: w, h: h };
    return this.contentRect;
  },

  applyTransform() {
    const t = this.state.transform || {};
    const v = this.video;
    const stage = v ? v.parentElement : null;
    if (!v || !stage) return;
    const parts = [];
    if (t.flip_h) parts.push('scaleX(-1)');
    if (t.flip_v) parts.push('scaleY(-1)');
    const rot = (t.quarter_turns || 0) * 90 + (t.rotate_deg || 0);
    if (rot) parts.push('rotate(' + rot + 'deg)');
    if ((t.zoom || 1) > 1.001) parts.push('scale(' + (t.zoom || 1) + ')');
    if (t.pos_x || t.pos_y) parts.push('translate(' + (t.pos_x || 0) + '%,' + (t.pos_y || 0) + '%)');
    v.style.transform = parts.join(' ') || 'none';
    const cx = (t.crop_x || 0) * 100, cy = (t.crop_y || 0) * 100;
    const cw = (t.crop_w === undefined ? 1 : t.crop_w) * 100, ch = (t.crop_h === undefined ? 1 : t.crop_h) * 100;
    v.style.clipPath = (cw < 99.9 || ch < 99.9 || cx > 0.01 || cy > 0.01)
      ? 'inset(' + cy + '% ' + Math.max(0, 100 - cx - cw) + '% ' + Math.max(0, 100 - cy - ch) + '% ' + cx + '%)'
      : 'none';
    stage.style.overflow = 'hidden';
  },

  _hexA(hex, op) {
    hex = (hex || '#000000').replace('#', '');
    if (hex.length !== 6) hex = '000000';
    const r = parseInt(hex.slice(0, 2), 16), g = parseInt(hex.slice(2, 4), 16), b = parseInt(hex.slice(4, 6), 16);
    return 'rgba(' + r + ',' + g + ',' + b + ',' + Math.max(0, Math.min(1, op === undefined ? 1 : op)) + ')';
  },

  wrap(text, style) {
    const manual = (text || '').split('\n').map(s => s.trim()).filter(Boolean);
    let lines = manual.slice();
    if (style.auto_wrap !== false && (style.max_chars_per_line || 42) > 4) {
      const wrapped = [];
      const mx = style.max_chars_per_line || 42;
      for (const para of manual) {
        const words = para.split(/\s+/).filter(Boolean);
        if (!words.length) continue;
        let line = words[0];
        for (let i = 1; i < words.length; i++) {
          if ((line + ' ' + words[i]).length <= mx) line += ' ' + words[i];
          else { wrapped.push(line); line = words[i]; }
        }
        wrapped.push(line);
      }
      lines = wrapped;
    }
    const ml = style.max_lines || 0;
    if (ml > 0 && lines.length > ml) {
      const tail = lines.slice(ml - 1).join(' ');
      lines = lines.slice(0, ml - 1).concat([tail]);
      const re = [];
      for (const para of lines) {
        const words = para.split(/\s+/).filter(Boolean);
        let line = '';
        for (const w of words) {
          const cand = line ? line + ' ' + w : w;
          if (cand.length <= Math.max(8, style.max_chars_per_line || 42) || !line) line = cand;
          else { re.push(line); line = w; }
        }
        if (line) re.push(line);
      }
      lines = re.slice(0, ml);
    }
    return lines;
  },

  renderSubtitles() {
    const layer = document.getElementById('nle-sub-layer');
    if (!layer) return;
    const rect = this._contentRect();
    layer.style.left = rect.x + 'px';
    layer.style.top = rect.y + 'px';
    layer.style.width = rect.w + 'px';
    layer.style.height = rect.h + 'px';

    const st = this.state;
    const style = st.style || null;
    const now = this.video ? this.video.currentTime : 0;
    let seg = (st.segments || []).find(s => now >= s.start && now <= s.end);
    let isPreview = false;
    if (!seg) {
      // Real-time editing preview: show the selected segment (or a demo line)
      // whenever the playhead is outside any segment, so style changes are
      // always visible on the monitor.
      seg = (st.segments || []).find(s => s.id === st.selected) || null;
      if (seg && seg.khmer) isPreview = true;
      if (!seg) {
        seg = { id: 0, start: 0, end: 0, khmer: 'អត្ថបទស្លីក្រូបថ្មីនឹងបង្ហាញនៅទីនេះ — Subtitle Preview' };
        isPreview = true;
      }
    }
    layer.innerHTML = '';
    if (!seg || !seg.khmer || !style || !style.name) return;

    const scale = Math.max(0.2, rect.h / 1080);
    const fs = Math.max(9, (style.font_size || 42) * scale);
    const box = document.createElement('div');
    box.style.position = 'absolute';
    box.style.fontFamily = "'" + (style.font_family || 'Noto Sans Khmer') + "', 'Noto Sans Khmer', sans-serif";
    box.style.fontSize = fs + 'px';
    box.style.fontWeight = style.bold ? '700' : '400';
    box.style.fontStyle = style.italic ? 'italic' : 'normal';
    box.style.textDecoration = style.underline ? 'underline' : 'none';
    box.style.color = this._hexA(style.text_color || '#FFFFFF', style.text_opacity === undefined ? 1 : style.text_opacity);
    const ol = style.outline_thickness || 0;
    if (ol > 0) box.style.webkitTextStroke = (ol * scale) + 'px ' + (style.outline_color || '#000000');
    const sh = style.shadow_strength || 0;
    if (sh > 0) box.style.textShadow = '0px ' + (sh * scale) + 'px ' + (sh * scale) + 'px ' + (style.shadow_color || '#000000');
    box.style.letterSpacing = ((style.char_spacing || 0) * scale) + 'px';
    box.style.lineHeight = style.line_spacing || 1.15;
    box.style.whiteSpace = 'pre-wrap';

    if ((style.border_style === 3 || (style.back_opacity || 0) > 0.05)) {
      box.style.background = this._hexA(style.back_color || '#000000', style.back_opacity || 0);
      box.style.padding = (0.18 * fs) + 'px ' + (0.42 * fs) + 'px';
      box.style.borderRadius = '6px';
    }

    const mh = (style.margin_h || 5) / 100 * rect.w;
    const mv = (style.margin_v || 5) / 100 * rect.h;
    box.style.left = mh + 'px';
    box.style.right = mh + 'px';
    box.style.textAlign = style.align_h || 'center';

    const lines = this.wrap(seg.khmer, style);
    const block = document.createElement('div');
    if (style.karaoke) {
      const words = lines.join('\n').split(/\s+/);
      const prog = isPreview
        ? 0.35  // static sample so the karaoke effect shows while paused
        : Math.max(0, Math.min(1, (now - seg.start) / Math.max(0.2, seg.end - seg.start)));
      const nOn = Math.round(prog * words.length);
      box.style.whiteSpace = 'pre-wrap';
      const hlColor = '#FFD400';
      words.forEach((w, i) => {
        const sp = document.createElement('span');
        sp.textContent = w;
        if (i < nOn) { sp.style.color = hlColor; sp.style.textShadow = '0 0 6px rgba(255,212,0,0.85)'; }
        block.appendChild(sp);
        if (i < words.length - 1) block.appendChild(document.createTextNode(' '));
      });
      box.style.color = box.style.color; // base color stays; highlight overrides
    } else {
      block.textContent = lines.join('\n');
    }
    box.appendChild(block);

    const pv = style.position_v || 'bottom';
    if (pv === 'top') box.style.top = mv + 'px';
    else if (pv === 'middle') { box.style.top = '50%'; box.style.transform = 'translateY(-50%)'; }
    else box.style.bottom = mv + 'px';

    layer.appendChild(box);
    if (isPreview) {
      const tag = document.createElement('div');
      tag.textContent = 'PREVIEW';
      tag.style.cssText = 'position:absolute;top:4px;right:6px;font:9px ui-monospace,monospace;color:#9CA3AF;background:rgba(0,0,0,0.55);padding:1px 5px;border-radius:3px;pointer-events:none;';
      layer.appendChild(tag);
    }
  },

  renderMasks() {
    const layer = document.getElementById('nle-mask-layer');
    if (!layer) return;
    const rect = this._contentRect();
    layer.style.left = rect.x + 'px';
    layer.style.top = rect.y + 'px';
    layer.style.width = rect.w + 'px';
    layer.style.height = rect.h + 'px';
    layer.style.pointerEvents = this.state.editing ? 'auto' : 'none';
    layer.innerHTML = '';
    const self = this;
    (this.state.masks || []).forEach((m) => {
      if (!m.enabled) return;
      const d = document.createElement('div');
      d.className = 'studio-mask' + (m.id === this.selectedMaskId ? ' selected' : '');
      d.style.left = (m.x * 100) + '%';
      d.style.top = (m.y * 100) + '%';
      d.style.width = (m.w * 100) + '%';
      d.style.height = (m.h * 100) + '%';
      d.style.borderRadius = (m.radius || 0) + 'px';
      d.dataset.maskId = m.id;

      if (m.kind === 'gaussian') {
        d.style.backdropFilter = 'blur(' + (m.strength || 12) + 'px)';
        d.style.webkitBackdropFilter = 'blur(' + (m.strength || 12) + 'px)';
      } else if (m.kind === 'solid') {
        d.style.background = this._hexA(m.color || '#000000', m.opacity === undefined ? 1 : m.opacity);
      } else if (m.kind === 'mosaic') {
        const cv = document.createElement('canvas');
        const block = Math.max(4, m.strength || 16);
        const pxW = Math.max(2, Math.round(rect.w * m.w / block));
        const pxH = Math.max(2, Math.round(rect.h * m.h / block));
        cv.width = pxW; cv.height = pxH;
        cv.className = 'studio-mosaic-canvas';
        cv.dataset.maskId = m.id;
        d.style.opacity = m.opacity === undefined ? 1 : m.opacity;
        d.appendChild(cv);
        this.drawMosaicOnce();
      }

      if (this.state.editing) {
        d.classList.add('editable');
        const lbl = document.createElement('span');
        lbl.className = 'studio-mask-label';
        lbl.textContent = m.label || m.kind;
        d.appendChild(lbl);
        ['nw', 'ne', 'sw', 'se'].forEach((corner) => {
          const h = document.createElement('div');
          h.className = 'studio-mask-handle ' + corner;
          h.dataset.corner = corner;
          this._bindMaskResize(h, m, corner, d);
          d.appendChild(h);
        });
        d.addEventListener('pointerdown', (e) => {
          if (e.target.classList.contains('studio-mask-handle')) return;
          this.selectedMaskId = m.id;
          this._bindMaskMove(e, m, d);
        });
      }
      layer.appendChild(d);
    });
  },

  _pushMask(m) {
    window.emitEvent('nle-mask-change', { mask: m });
  },

  _bindMaskMove(ev0, mask, el) {
    const self = this;
    const startX = ev0.clientX, startY = ev0.clientY;
    const ox = mask.x, oy = mask.y;
    const onMove = (e) => {
      const dx = (e.clientX - startX) / this.contentRect.w;
      const dy = (e.clientY - startY) / this.contentRect.h;
      mask.x = Math.max(0, Math.min(1 - mask.w, ox + dx));
      mask.y = Math.max(0, Math.min(1 - mask.h, oy + dy));
      self.renderMasks();
    };
    const onUp = () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      self._pushMask(mask);
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  },

  _bindMaskResize(handle, mask, corner, el) {
    handle.addEventListener('pointerdown', (e0) => {
      e0.stopPropagation();
      const self = this;
      const startX = e0.clientX, startY = e0.clientY;
      const o = { x: mask.x, y: mask.y, w: mask.w, h: mask.h };
      const onMove = (e) => {
        const dx = (e.clientX - startX) / this.contentRect.w;
        const dy = (e.clientY - startY) / this.contentRect.h;
        if (corner.includes('w')) { mask.x = Math.min(o.x + o.w - 0.05, Math.max(0, o.x + dx)); mask.w = o.w - (mask.x - o.x); }
        if (corner.includes('e')) { mask.w = Math.max(0.05, Math.min(1 - mask.x, o.w + dx)); }
        if (corner.includes('n')) { mask.y = Math.min(o.y + o.h - 0.05, Math.max(0, o.y + dy)); mask.h = o.h - (mask.y - o.y); }
        if (corner.includes('s')) { mask.h = Math.max(0.05, Math.min(1 - mask.y, o.h + dy)); }
        self.renderMasks();
      };
      const onUp = () => {
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
        self._pushMask(mask);
      };
      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
    });
  },

  _startRaf() {
    if (this.raf) return;
    const self = this;
    let last = 0;
    const loop = (ts) => {
      if (ts - last > 66) { last = ts; this.renderSubtitles(); this.drawMosaicOnce(); }
      this.raf = requestAnimationFrame(loop);
    };
    this.raf = requestAnimationFrame(loop);
    window.setTimeout(() => { if (this.video && this.video.paused) self._stopRaf(); }, 300);
  },

  _stopRaf() {
    if (this.raf) { cancelAnimationFrame(this.raf); this.raf = null; }
  },

  drawMosaicOnce() {
    const v = this.video;
    if (!v || !v.videoWidth) return;
    const rect = this._contentRect();
    document.querySelectorAll('.studio-mosaic-canvas').forEach((cv) => {
      const m = (this.state.masks || []).find(mm => mm.id === cv.dataset.maskId);
      if (!m) return;
      const block = Math.max(4, m.strength || 16);
      const sx = m.x * v.videoWidth, sy = m.y * v.videoHeight;
      const sw = m.w * v.videoWidth, sh = m.h * v.videoHeight;
      const ctx = cv.getContext('2d');
      ctx.imageSmoothingEnabled = false;
      try { ctx.drawImage(v, sx, sy, sw, sh, 0, 0, cv.width, cv.height); } catch (e) {}
    });
  }
};

</script>
"""


@ui.page("/", title="Dubbing Studio KH")
def main_page() -> None:
    ui.dark_mode(True)
    ui.add_head_html(HEAD_HTML)

    ctrl = StudioController()
    ctrl.load_or_create_recent()

    # ==========================================================================
    # Modals (Batch Queue, Models & Hardware, API Setup, Voice Library Soon, Import)
    # ==========================================================================

    # --- 1. Import Video Dialog ---
    import_dialog = ui.dialog()
    with import_dialog, ui.card().classes("bg-[#161618] border border-[#2A2A30] p-5").style("width: min(560px, 95vw); max-width: 95vw;"):
        ui.label("Import Video Project").classes("text-lg font-bold text-[#00E5FF]")
        ui.label("Open a local video file directly (zero upload copy delay) or upload a clip.").classes("text-xs text-gray-400 mb-2")

        path_input = ui.input(
            label="Local Video Path (.mp4, .mkv, .mov, .avi)",
            placeholder=r"C:\Videos\movie.mp4",
        ).classes("w-full").props("dark outlined dense")

        async def _browse_video():
            files = await run.io_bound(_pick_native_files, False, False)
            if files:
                path_input.value = files[0]

        async def _open_local_path():
            raw = (path_input.value or "").strip().strip('"')
            if not raw:
                ui.notify("Enter or browse a video file path.", type="warning")
                return
            try:
                ctrl.import_video(raw)
                import_dialog.close()
                refresh_all_views()
                ui.notify(f"Opened {ctrl.project.video_name}", type="positive")
            except Exception as exc:
                ui.notify(f"Failed to open video: {exc}", type="negative")

        with ui.row().classes("w-full items-center gap-2 mt-1"):
            ui.button("Browse Local File...", icon="folder_open", on_click=_browse_video).props("outline color=cyan dense")
            ui.button("Open Video", icon="movie", on_click=_open_local_path).props("color=cyan text-color=black dense")

        ui.separator().classes("my-3 bg-[#2A2A30]")

        async def _handle_video_upload(e: events.UploadEventArguments):
            up_dir = WORKSPACE_DIR / "_uploads"
            up_dir.mkdir(parents=True, exist_ok=True)
            dest = up_dir / Path(e.name).name
            dest.write_bytes(e.content.read())
            ctrl.import_video(dest)
            import_dialog.close()
            refresh_all_views()
            ui.notify(f"Uploaded & opened {dest.name}", type="positive")

        ui.upload(
            label="Or Drag & Drop Video Here",
            auto_upload=True,
            on_upload=_handle_video_upload,
        ).props("dark accept='.mp4,.mkv,.mov,.avi,.webm'").classes("w-full")

        # Recent Workspace Projects (open / delete / clear history)
        recent_container = ui.column().classes("w-full mt-3 gap-1")

        pending_delete: list[Path] = []
        confirm_dialog = ui.dialog()
        with confirm_dialog, ui.card().classes("bg-[#1D1D21] border border-[#2A2A30] p-5").style("width: min(460px, 92vw);"):
            ui.label("Delete Workspace Project(s)").classes("text-base font-bold text-red-400")
            confirm_lbl = ui.label("").classes("text-xs text-gray-200 mt-1")
            ui.label("This permanently removes the project folder(s) with all audio, subtitles and exports from disk. This cannot be undone.").classes(
                "text-[11px] text-gray-400 mt-1"
            )

            def _confirm_delete():
                targets = list(pending_delete)
                pending_delete.clear()
                confirm_dialog.close()
                current_id = ctrl.project.project_id if ctrl.project else None
                deleted, errors = 0, []
                for d in targets:
                    try:
                        delete_workspace_project(d)
                        deleted += 1
                    except Exception as exc:
                        errors.append(f"{d.name}: {exc}")
                if current_id and current_id in {d.name for d in targets}:
                    ctrl.close_project()
                    refresh_all_views()
                    ui.notify("Current project was deleted and closed.", type="warning")
                _render_recent()
                if errors:
                    ui.notify(f"Deleted {deleted} project(s). Errors: " + "; ".join(errors[:3]), type="warning")
                elif deleted:
                    ui.notify(f"Deleted {deleted} project(s) from workspace.", type="positive")

            with ui.row().classes("w-full justify-end gap-2 mt-4"):
                ui.button("Cancel", on_click=lambda: (pending_delete.clear(), confirm_dialog.close())).props("flat color=grey")
                ui.button("Delete Permanently", icon="delete_forever", on_click=_confirm_delete).props("color=negative")

        def _dir_size_bytes(pdir: Path) -> int:
            try:
                return sum(f.stat().st_size for f in pdir.rglob("*") if f.is_file())
            except Exception:
                return 0

        def _render_recent():
            recent_container.clear()
            with recent_container:
                projects = list_workspace_projects()[:6]
                if projects:
                    with ui.row().classes("w-full items-center justify-between mt-1"):
                        ui.label("Recent Workspace Projects").classes("text-xs font-semibold text-gray-400")

                        def _ask_clear_all():
                            all_dirs = list_workspace_projects()  # everything on disk, not just the 6 shown
                            if not all_dirs:
                                ui.notify("Workspace history is already empty.", type="info")
                                return
                            pending_delete.clear()
                            pending_delete.extend(all_dirs)
                            total_mb = sum(_dir_size_bytes(d) for d in all_dirs) / (1024 * 1024)
                            confirm_lbl.text = f"Delete ALL {len(all_dirs)} workspace project(s) (~{total_mb:.1f} MB)?"
                            confirm_dialog.open()

                        ui.button("Clear All", icon="delete_sweep", on_click=_ask_clear_all).props("flat dense color=red size=sm")
                for pdir in projects:
                    try:
                        pinfo = json.loads((pdir / "project.json").read_text(encoding="utf-8"))
                        vname = pinfo.get("video_name", pdir.name)
                        segs = len(pinfo.get("segments", []))
                        is_current = bool(ctrl.project and ctrl.project.project_id == pdir.name)
                        with ui.row().classes("w-full items-center justify-between bg-[#1D1D21] px-2 py-1 rounded border border-[#2A2A30]"):
                            ui.label(f"{vname} ({segs} lines){'  •  current' if is_current else ''}").classes(
                                "text-xs truncate max-w-[300px] " + ("text-[#00E5FF]" if is_current else "text-gray-200")
                            )

                            def _open_recent(d=pdir):
                                ctrl.open_project_dir(d)
                                import_dialog.close()
                                refresh_all_views()
                                ui.notify(f"Loaded workspace {d.name}", type="positive")

                            def _ask_delete(d=pdir, name=vname):
                                pending_delete.clear()
                                pending_delete.append(d)
                                confirm_lbl.text = f"Delete '{name}' ({_dir_size_bytes(d) / (1024 * 1024):.1f} MB)?"
                                confirm_dialog.open()

                            with ui.row().classes("items-center gap-0.5"):
                                ui.button("Open", on_click=_open_recent).props("flat dense color=cyan size=sm")
                                ui.button(icon="delete", on_click=_ask_delete).props("flat dense color=red size=sm")
                    except Exception:
                        pass

        with ui.row().classes("w-full justify-end mt-3"):
            ui.button("Close", on_click=import_dialog.close).props("flat color=grey")

    # --- 2. Batch Queue (Multi-Video) Modal ---
    batch_dialog = ui.dialog()
    with batch_dialog, ui.card().classes("bg-[#161618] border border-[#2A2A30] p-5").style("width: min(960px, 95vw); max-width: 95vw;"):
        with ui.row().classes("w-full items-center justify-between"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("queue_music", color="#00E5FF").classes("text-2xl")
                ui.label("Batch Queue (Multi-Video Dubbing)").classes("text-lg font-bold text-white")
            ui.button(icon="close", on_click=batch_dialog.close).props("flat round dense color=grey")

        # Multi-file / folder import controls
        with ui.row().classes("w-full items-center gap-2 mt-2"):
            batch_path_in = ui.input(
                label="Add Video File or Folder Path",
                placeholder=r"C:\Videos\Season1",
            ).classes("flex-1").props("dark outlined dense")

            async def _batch_pick_files():
                files = await run.io_bound(_pick_native_files, True, False)
                if files:
                    added = await run.io_bound(ctrl.batch_runner.add_files, files)
                    _render_batch_table()
                    ui.notify(f"Added {added} video(s) to queue.", type="positive")

            async def _batch_pick_folder():
                folders = await run.io_bound(_pick_native_files, False, True)
                if folders:
                    added = await run.io_bound(ctrl.batch_runner.add_folder, folders[0])
                    _render_batch_table()
                    ui.notify(f"Added {added} video(s) from folder.", type="positive")

            async def _batch_add_text_path():
                raw = (batch_path_in.value or "").strip().strip('"')
                if not raw:
                    return
                p = Path(raw)
                if p.is_dir():
                    added = await run.io_bound(ctrl.batch_runner.add_folder, p)
                elif p.is_file():
                    added = await run.io_bound(ctrl.batch_runner.add_files, [p])
                else:
                    ui.notify("Path does not exist.", type="negative")
                    return
                batch_path_in.value = ""
                _render_batch_table()
                ui.notify(f"Added {added} video(s) to queue.", type="positive")

            ui.button("Add", on_click=_batch_add_text_path).props("color=cyan text-color=black dense")
            ui.button("Select Files...", icon="video_library", on_click=_batch_pick_files).props("outline color=cyan dense")
            ui.button("Select Folder...", icon="folder", on_click=_batch_pick_folder).props("outline color=cyan dense")

        # Shared Batch Preset
        with ui.card().classes("w-full bg-[#1D1D21] border border-[#2A2A30] p-3 mt-2"):
            ui.label("Shared Batch Preset").classes("text-xs font-semibold text-[#00E5FF] mb-1")
            with ui.row().classes("w-full items-center gap-3 flex-wrap"):
                batch_lang = ui.select(
                    options=SOURCE_LANGUAGE_OPTIONS,
                    value=ctrl.settings.source_language,
                    label="Source Language",
                ).props("dark outlined dense").classes("w-44")
                batch_provider = ui.select(
                    options={
                        "gemini": "Google Gemini API",
                        "gemini_chat": "Gemini Chat (Browser Pool)",
                        "custom_openai": "Custom OpenAI API",
                        "nllb200": "Offline NLLB-200",
                    },
                    value=ctrl.settings.translation_provider,
                    label="Translation Engine",
                ).props("dark outlined dense").classes("w-52")
                batch_duck = ui.number(
                    label="Ducking (dB)",
                    value=ctrl.settings.ducking_db,
                    min=-24,
                    max=0,
                    step=1,
                ).props("dark outlined dense").classes("w-28")
                batch_burn = ui.switch("Burn-in Khmer Subs", value=ctrl.settings.burn_subtitles).props("color=cyan dense")
                batch_out_dir = ui.input(
                    label="Output Directory",
                    value=ctrl.settings.batch_output_dir or str(EXPORTS_BATCH_DIR),
                ).props("dark outlined dense").classes("flex-1 min-w-[200px]")

        batch_table_box = ui.column().classes("w-full max-h-[340px] overflow-y-auto nle-scroll gap-1.5 mt-3")

        def _status_badge_color(status: str) -> str:
            return {
                "Queued": "grey",
                "Separating SFX": "amber",
                "Transcribing": "cyan",
                "Translating": "blue",
                "Dubbing": "purple",
                "Exporting": "teal",
                "Completed": "positive",
                "Failed": "negative",
                "Cancelled": "orange",
            }.get(status, "grey")

        def _render_batch_table():
            batch_table_box.clear()
            with batch_table_box:
                if not ctrl.batch_runner.items:
                    ui.label("Queue is empty. Add multiple videos or a folder above.").classes("text-sm text-gray-500 py-6 text-center w-full")
                    return
                for item in ctrl.batch_runner.items:
                    with ui.row().classes("w-full items-center justify-between bg-[#1D1D21] border border-[#2A2A30] rounded px-3 py-2 gap-2"):
                        with ui.column().classes("gap-0 flex-1 min-w-[220px]"):
                            ui.label(item.filename).classes("text-sm font-medium text-white truncate")
                            ui.label(item.stage_detail or "").classes("text-[11px] text-gray-400 truncate")
                            if item.error:
                                ui.label(item.error.splitlines()[0]).classes("text-[11px] text-red-400 truncate")
                        ui.label(format_timestamp_short(item.duration)).classes("text-xs text-gray-400 w-16 text-right")
                        ui.badge(item.status, color=_status_badge_color(item.status)).classes("text-xs")
                        ui.label(f"{int(item.progress * 100)}%").classes("text-xs font-mono text-[#00E5FF] w-10 text-right")

                        with ui.row().classes("items-center gap-1"):
                            if item.project_id and (WORKSPACE_DIR / item.project_id / "project.json").is_file():
                                def _open_in_nle(pid=item.project_id):
                                    ctrl.open_project_dir(WORKSPACE_DIR / pid)
                                    batch_dialog.close()
                                    refresh_all_views()
                                    ui.notify(f"Opened {pid} in NLE Editor", type="positive")

                                ui.button("Open in NLE Editor", on_click=_open_in_nle).props("outline color=cyan dense size=sm")

                            def _del_item(iid=item.item_id):
                                ctrl.batch_runner.remove_item(iid)
                                _render_batch_table()

                            ui.button(icon="delete", on_click=_del_item).props("flat round dense color=grey size=sm")

        def _start_batch():
            ctrl.settings.batch_output_dir = batch_out_dir.value or str(EXPORTS_BATCH_DIR)
            save_settings(ctrl.settings)
            preset = BatchPreset(
                source_language=batch_lang.value or "auto",
                translation_provider=batch_provider.value or "gemini",
                sfx_volume_db=ctrl.settings.sfx_volume_db,
                ducking_db=float(batch_duck.value if batch_duck.value is not None else -10.0),
                burn_subtitles=bool(batch_burn.value),
                output_dir=ctrl.settings.batch_output_dir,
            )
            started = ctrl.batch_runner.start(ctrl.settings, preset)
            if not started:
                ui.notify("Nothing queued or batch already running.", type="warning")
            else:
                ui.notify("Batch dubbing queue started.", type="positive")

        with ui.row().classes("w-full items-center justify-between mt-3"):
            with ui.row().classes("gap-2"):
                ui.button("Retry Failed", icon="refresh", on_click=lambda: (ctrl.batch_runner.retry_failed(), _render_batch_table())).props("outline color=amber dense")
                ui.button("Clear Finished", icon="clear_all", on_click=lambda: (ctrl.batch_runner.clear_finished(), _render_batch_table())).props("outline color=grey dense")
            with ui.row().classes("gap-2"):
                ui.button("Cancel Queue", icon="stop", on_click=ctrl.batch_runner.cancel).props("outline color=negative dense")
                ui.button("Start Batch Queue", icon="play_arrow", on_click=_start_batch).props("color=cyan text-color=black dense")

    # --- 3. Models & Hardware Manager Modal ---
    models_dialog = ui.dialog()
    with models_dialog, ui.card().classes("bg-[#161618] border border-[#2A2A30] p-5").style("width: min(900px, 95vw); max-width: 95vw;"):
        with ui.row().classes("w-full items-center justify-between"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("memory", color="#00E5FF").classes("text-2xl")
                ui.label("Models & Hardware Manager").classes("text-lg font-bold text-white")
            ui.button(icon="close", on_click=models_dialog.close).props("flat round dense color=grey")

        ui.label("Weights are stored in ./models_cache/ and downloaded only on demand.").classes("text-xs text-gray-400 mb-2")
        models_body = ui.column().classes("w-full max-h-[65vh] overflow-y-auto nle-scroll gap-3")

        def _render_models_modal():
            models_body.clear()
            hw = detect_hardware()
            with models_body:
                # Hardware Selector Card
                with ui.card().classes("w-full bg-[#1D1D21] border border-[#2A2A30] p-3"):
                    with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                        with ui.column().classes("gap-0"):
                            ui.label("Compute Hardware").classes("text-sm font-semibold text-[#00E5FF]")
                            gpu_desc = f"NVIDIA CUDA: {hw.gpu_name} ({hw.vram_gb} GB VRAM)" if hw.cuda_available else f"No CUDA GPU detected • {hw.cpu_count} CPU Threads"
                            ui.label(gpu_desc).classes("text-xs text-gray-300")
                        with ui.row().classes("items-center gap-2"):
                            comp_sel = ui.select(
                                options={"auto": "Auto-Detect", "cuda": "GPU (CUDA)", "cpu": "CPU Mode"},
                                value=ctrl.settings.compute_mode,
                                label="Device",
                                on_change=lambda e: (setattr(ctrl.settings, "compute_mode", e.value), save_settings(ctrl.settings)),
                            ).props("dark outlined dense").classes("w-36")
                            cuda_type = ui.select(
                                options={"float16": "float16", "int8_float16": "int8_float16"},
                                value=ctrl.settings.cuda_compute_type,
                                label="CUDA Precision",
                                on_change=lambda e: (setattr(ctrl.settings, "cuda_compute_type", e.value), save_settings(ctrl.settings)),
                            ).props("dark outlined dense").classes("w-36")
                            cpu_type = ui.select(
                                options={"int8": "int8", "float32": "float32"},
                                value=ctrl.settings.cpu_compute_type,
                                label="CPU Precision",
                                on_change=lambda e: (setattr(ctrl.settings, "cpu_compute_type", e.value), save_settings(ctrl.settings)),
                            ).props("dark outlined dense").classes("w-32")

                # Whisper Models Table
                ui.label("faster-whisper Speech Recognition Models (./models_cache/whisper/)").classes("text-sm font-semibold text-white mt-1")
                for row in get_whisper_models_status(ctrl.settings.active_whisper_model):
                    mname = str(row["name"])
                    downloaded = bool(row["downloaded"])
                    is_active = bool(row["active"])
                    with ui.row().classes("w-full items-center justify-between bg-[#1D1D21] border border-[#2A2A30] rounded px-3 py-2 gap-2"):
                        with ui.column().classes("gap-0 flex-1"):
                            with ui.row().classes("items-center gap-2"):
                                ui.label(mname).classes("text-sm font-semibold text-white")
                                ui.label(str(row["approx_size"])).classes("text-xs text-gray-400")
                                if row["recommended"]:
                                    ui.badge("Recommended", color="cyan").classes("text-[10px] text-black")
                                if is_active:
                                    ui.badge("Active", color="positive").classes("text-[10px]")
                            ui.label(str(row["notes"])).classes("text-[11px] text-gray-400")

                        ui.badge(
                            f"Downloaded ({row['disk_mb']} MB)" if downloaded else "Not Downloaded",
                            color="positive" if downloaded else "grey",
                        )

                        with ui.row().classes("items-center gap-1"):
                            if not downloaded:
                                def _dl_whisper(n=mname):
                                    def _job(cb):
                                        download_whisper_model(n, progress_cb=cb)
                                        ctrl.settings.active_whisper_model = n
                                        save_settings(ctrl.settings)
                                        ctrl.task.refresh_models = True
                                    ctrl.run_background(f"Download Whisper {n}", _job)
                                ui.button("Download", icon="download", on_click=_dl_whisper).props("color=cyan text-color=black dense size=sm")
                            else:
                                if not is_active:
                                    def _set_active(n=mname):
                                        ctrl.settings.active_whisper_model = n
                                        save_settings(ctrl.settings)
                                        _render_models_modal()
                                        ui.notify(f"Active Whisper model set to {n}", type="positive")
                                    ui.button("Set Active", on_click=_set_active).props("outline color=cyan dense size=sm")

                                def _del_whisper(n=mname):
                                    delete_whisper_model(n)
                                    _render_models_modal()
                                    ui.notify(f"Deleted cached Whisper model {n}", type="info")
                                ui.button("Delete", icon="delete", on_click=_del_whisper).props("flat color=negative dense size=sm")

                # Other Models (Demucs, NLLB-200, VoxCPM 2)
                ui.label("Audio Separation, Offline Translation & Voice Cloning").classes("text-sm font-semibold text-white mt-2")
                for item in get_other_models_status():
                    key = str(item["key"])
                    downloaded = bool(item["downloaded"])
                    coming_soon = bool(item["coming_soon"])
                    with ui.row().classes("w-full items-center justify-between bg-[#1D1D21] border border-[#2A2A30] rounded px-3 py-2 gap-2"):
                        with ui.column().classes("gap-0 flex-1"):
                            with ui.row().classes("items-center gap-2"):
                                ui.label(str(item["name"])).classes("text-sm font-semibold text-white")
                                ui.label(str(item["approx_size"])).classes("text-xs text-gray-400")
                                if coming_soon:
                                    ui.badge("Coming Soon", color="grey").classes("text-[10px]")
                            ui.label(str(item["subtitle"])).classes("text-[11px] text-gray-400")

                        if key == "demucs":
                            ui.switch(
                                "Bypass Demucs",
                                value=ctrl.settings.bypass_demucs,
                                on_change=lambda e: (
                                    setattr(ctrl.settings, "bypass_demucs", bool(e.value)),
                                    save_settings(ctrl.settings),
                                    _sync_bypass_warning(),
                                ),
                            ).props("color=amber dense").tooltip(
                                "OFF (recommended): Demucs removes the original voice so dubs are professional. "
                                "ON: mixes lose all background music/SFX."
                            )

                        if coming_soon:
                            ui.button("Coming Soon").props("outline disable dense size=sm color=grey")
                        else:
                            ui.badge(
                                f"Downloaded ({item['disk_mb']} MB)" if downloaded else "Not Downloaded",
                                color="positive" if downloaded else "grey",
                            )
                            if not downloaded:
                                def _dl_other(k=key):
                                    def _job(cb):
                                        if k == "demucs":
                                            download_demucs_model(progress_cb=cb)
                                        elif k == "nllb200":
                                            download_nllb_model(progress_cb=cb)
                                        ctrl.task.refresh_models = True
                                    ctrl.run_background(f"Download {k}", _job)
                                ui.button("Download", icon="download", on_click=_dl_other).props("color=cyan text-color=black dense size=sm")
                            else:
                                def _del_other(k=key):
                                    if k == "demucs":
                                        delete_demucs_model()
                                    elif k == "nllb200":
                                        delete_nllb_model()
                                    _render_models_modal()
                                    ui.notify(f"Deleted cached {k} weights", type="info")
                                ui.button("Delete", icon="delete", on_click=_del_other).props("flat color=negative dense size=sm")

    # --- 4. API & Engine Setup Modal ---
    api_dialog = ui.dialog()
    with api_dialog, ui.card().classes("bg-[#161618] border border-[#2A2A30] p-5").style("width: min(660px, 95vw); max-width: 95vw;"):
        with ui.row().classes("w-full items-center justify-between"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("hub", color="#00E5FF").classes("text-2xl")
                ui.label("API & Translation Engine Setup").classes("text-lg font-bold text-white")
            ui.button(icon="close", on_click=api_dialog.close).props("flat round dense color=grey")

        provider_sel = ui.select(
            options={
                "gemini": "Google Gemini API (Free Tier / Pro)",
                "gemini_chat": "Gemini Chat Website (Account Pool / No API key)",
                "custom_openai": "Custom OpenAI-Compatible API",
                "nllb200": "Offline Local (NLLB-200)",
            },
            value=ctrl.settings.translation_provider,
            label="Active Translation Provider",
        ).props("dark outlined dense").classes("w-full mt-2")

        with ui.card().classes("w-full bg-[#1D1D21] border border-[#2A2A30] p-3 mt-2"):
            ui.label("Google Gemini API (google-genai)").classes("text-sm font-semibold text-[#00E5FF]")
            gem_key = ui.input(
                label="Gemini API Key",
                password=True,
                password_toggle_button=True,
                value=ctrl.settings.gemini_api_key,
            ).props("dark outlined dense").classes("w-full")
            with ui.row().classes("w-full gap-2"):
                gem_options = list(GEMINI_MODEL_CHOICES)
                if ctrl.settings.gemini_model and ctrl.settings.gemini_model not in gem_options:
                    gem_options.append(ctrl.settings.gemini_model)
                gem_model = ui.select(
                    options=gem_options,
                    value=ctrl.settings.gemini_model if ctrl.settings.gemini_model in gem_options else "gemini-3.5-flash",
                    label="Gemini Model",
                ).props("dark outlined dense").classes("flex-1")
                gem_custom = ui.input(
                    label="Custom Model Override (optional)",
                    value=ctrl.settings.gemini_custom_model,
                    placeholder="e.g. gemini-3.6-flash",
                ).props("dark outlined dense").classes("flex-1")

            gem_status = ui.label("").classes("text-xs text-gray-300")

            async def _refresh_gemini_models():
                gem_status.text = "Fetching live Gemini models..."
                ok, models, msg = await run.io_bound(list_gemini_models, gem_key.value or "")
                gem_status.text = msg
                gem_status.classes(replace="text-xs text-green-400" if ok else "text-xs text-red-400")
                if ok and models:
                    gem_model.options = models
                    if gem_model.value not in models:
                        gem_model.value = "gemini-3.5-flash" if "gemini-3.5-flash" in models else models[0]
                    gem_model.update()

            async def _test_gemini():
                _save_api_fields()
                gem_status.text = "Testing Gemini API..."
                ok, msg = await run.io_bound(test_gemini_connection, ctrl.settings)
                gem_status.text = msg
                gem_status.classes(replace="text-xs text-green-400" if ok else "text-xs text-red-400")

            with ui.row().classes("w-full gap-2"):
                ui.button("Test Gemini Connection", icon="bolt", on_click=_test_gemini).props("outline color=cyan dense size=sm")
                ui.button("Refresh Models", icon="refresh", on_click=_refresh_gemini_models).props("outline color=grey dense size=sm")

        with ui.card().classes("w-full bg-[#1D1D21] border border-[#2A2A30] p-3 mt-2"):
            ui.label("Custom OpenAI-Compatible API (openai SDK)").classes("text-sm font-semibold text-[#00E5FF]")
            with ui.row().classes("w-full gap-1.5 flex-wrap my-1"):
                cust_url = ui.input(label="Base URL", value=ctrl.settings.custom_base_url).props("dark outlined dense").classes("w-full")
                cust_key = ui.input(
                    label="API Key",
                    password=True,
                    password_toggle_button=True,
                    value=ctrl.settings.custom_api_key,
                ).props("dark outlined dense").classes("w-full")
                cust_model = ui.input(label="Model Name", value=ctrl.settings.custom_model).props("dark outlined dense").classes("w-full")

            with ui.row().classes("w-full gap-1.5 flex-wrap mb-1"):
                for pkey, pinfo in CUSTOM_API_PRESETS.items():
                    def _apply_preset(k=pkey, info=pinfo):
                        ctrl.settings.custom_preset = k
                        if info["base_url"]:
                            cust_url.value = info["base_url"]
                        if info["model"]:
                            cust_model.value = info["model"]
                    ui.button(pinfo["label"], on_click=_apply_preset).props("outline color=cyan dense size=xs")

            cust_status = ui.label("").classes("text-xs text-gray-300")

            async def _test_custom():
                _save_api_fields()
                cust_status.text = "Testing Custom API..."
                ok, msg = await run.io_bound(test_custom_api_connection, ctrl.settings)
                cust_status.text = msg
                cust_status.classes(replace="text-xs text-green-400" if ok else "text-xs text-red-400")

            ui.button("Test Custom API", icon="bolt", on_click=_test_custom).props("outline color=cyan dense size=sm")

        def _save_api_fields():
            ctrl.settings.translation_provider = provider_sel.value or "gemini"
            ctrl.settings.gemini_api_key = gem_key.value or ""
            ctrl.settings.gemini_model = gem_model.value or "gemini-3.5-flash"
            ctrl.settings.gemini_custom_model = gem_custom.value or ""
            ctrl.settings.custom_base_url = cust_url.value or ""
            ctrl.settings.custom_api_key = cust_key.value or ""
            ctrl.settings.custom_model = cust_model.value or ""
            save_settings(ctrl.settings)

        with ui.row().classes("w-full justify-end gap-2 mt-3"):
            ui.button("Cancel", on_click=api_dialog.close).props("flat color=grey")
            ui.button(
                "Save API Settings",
                icon="save",
                on_click=lambda: (_save_api_fields(), api_dialog.close(), ui.notify("API settings saved.", type="positive")),
            ).props("color=cyan text-color=black")

    # --- 5. Voice Library & Cloning (Coming Soon) Modal ---
    voice_dialog = ui.dialog()
    with voice_dialog, ui.card().classes("bg-[#161618] border border-[#2A2A30] p-5").style("width: min(780px, 95vw); max-width: 95vw;"):
        with ui.row().classes("w-full items-center justify-between"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("record_voice_over", color="#00E5FF").classes("text-2xl")
                ui.label("VoxCPM 2 Voice Cloning & Genre Library").classes("text-lg font-bold text-white")
                ui.badge("Coming Soon", color="amber").classes("text-black font-semibold")
            ui.button(icon="close", on_click=voice_dialog.close).props("flat round dense color=grey")

        ui.label(
            "Preview of the upcoming VoxCPM 2 (openbmb/VoxCPM2) studio workflow. Edge-TTS remains the active Khmer synthesis engine."
        ).classes("text-xs text-gray-400 mb-2")

        with ui.column().classes("w-full max-h-[65vh] overflow-y-auto nle-scroll gap-3"):
            # Dubbing Mode Selector UI
            with ui.card().classes("w-full bg-[#1D1D21] border border-[#2A2A30] p-3"):
                ui.label("Dubbing Mode Selector").classes("text-sm font-semibold text-[#00E5FF] mb-2")
                with ui.row().classes("w-full gap-2 flex-wrap"):
                    with ui.card().classes("bg-[#14262B] border border-[#00E5FF] p-2.5 flex-1 min-w-[200px]"):
                        with ui.row().classes("items-center justify-between"):
                            ui.label("Standard Neural (Edge-TTS)").classes("text-xs font-bold text-white")
                            ui.badge("Active", color="positive").classes("text-[10px]")
                        ui.label("Piseth (Male) & Sreymom (Female) km-KH neural voices.").classes("text-[11px] text-gray-300 mt-1")

                    for title, desc in (
                        ("Clone Video Speakers (VoxCPM 2)", "Zero-shot voice cloning from extracted speaker_ref_wav clips."),
                        ("Custom Narrator / Character Voice", "Consistent genre narrator timbre across 2+ hour recaps."),
                    ):
                        with ui.card().classes("bg-[#161618] border border-[#2A2A30] p-2.5 flex-1 min-w-[200px] opacity-70"):
                            with ui.row().classes("items-center justify-between"):
                                ui.label(title).classes("text-xs font-bold text-gray-300")
                                ui.badge("Coming Soon", color="grey").classes("text-[10px]")
                            ui.label(desc).classes("text-[11px] text-gray-500 mt-1")

            # Genre Voice Presets Grid
            ui.label("Genre Voice Presets (Coming Soon)").classes("text-sm font-semibold text-white")
            with ui.element("div").classes("w-full grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-2"):
                for preset in VOXCPM2_GENRE_PRESETS:
                    def _click_genre(p=preset):
                        ctrl.settings.voxcpm2_coming_soon["selected_genre_preset"] = p["id"]
                        save_settings(ctrl.settings)
                        ui.notify(f"{p['title']} selected in schema (VoxCPM 2 Coming Soon).", type="info")

                    with ui.card().classes("bg-[#1D1D21] border border-[#2A2A30] hover:border-[#00E5FF] cursor-pointer p-3").on("click", _click_genre):
                        with ui.row().classes("items-center justify-between w-full"):
                            ui.label(preset["title"]).classes("text-xs font-bold text-white")
                            ui.badge("Coming Soon", color="grey").classes("text-[9px]")
                        ui.label(preset["description"]).classes("text-[11px] text-gray-400 mt-1")
                        ui.label(preset["tag"]).classes("text-[10px] font-mono text-[#00E5FF] mt-1")

            # Custom Voice Sample Uploader UI (Disabled)
            with ui.card().classes("w-full bg-[#1D1D21] border border-dashed border-[#3A3A44] p-3 opacity-80"):
                with ui.row().classes("items-center justify-between"):
                    ui.label("Custom Voice Sample Uploader (5–15s .wav / .mp3)").classes("text-sm font-semibold text-gray-200")
                    ui.badge("Coming Soon", color="grey")
                with ui.row().classes("w-full gap-2 mt-2 items-center"):
                    ui.input(label="Voice Profile Name", placeholder="e.g. Khmer Recap Host").props("dark outlined dense disable").classes("flex-1")
                    ui.select(
                        options=["Movie", "Storytime", "News", "Custom"],
                        value="Movie",
                        label="Category",
                    ).props("dark outlined dense disable").classes("w-40")
                    ui.button("Upload Reference (Soon)", icon="upload_file").props("outline disable color=grey dense")

    # ==========================================================================
    # Gemini Chat Account Pool Manager
    # ==========================================================================
    async def _gp_confirm(title: str, message: str) -> bool:
        """Small awaitable confirmation dialog (returns True on Confirm)."""
        with ui.dialog() as d, ui.card().classes("bg-[#1D1D21] border border-[#2A2A30] p-5").style("width: min(420px, 92vw);"):
            ui.label(title).classes("text-base font-bold text-red-400")
            ui.label(message).classes("text-xs text-gray-200 mt-1")
            with ui.row().classes("w-full justify-end gap-2 mt-4"):
                ui.button("Cancel", on_click=lambda: d.submit(False)).props("flat color=grey")
                ui.button("Confirm", icon="delete_forever", on_click=lambda: d.submit(True)).props("color=negative")
        return bool(await d)

    async def _gp_prompt_text(title: str, value: str) -> Optional[str]:
        """Small awaitable text-input dialog (returns None on Cancel)."""
        with ui.dialog() as d, ui.card().classes("bg-[#1D1D21] border border-[#2A2A30] p-5").style("width: min(420px, 92vw);"):
            inp = ui.input(label=title, value=value).props("dark outlined dense").classes("w-full")
            with ui.row().classes("w-full justify-end gap-2 mt-4"):
                ui.button("Cancel", on_click=lambda: d.submit(None)).props("flat color=grey")
                ui.button("Save", on_click=lambda: d.submit(inp.value or None)).props("color=cyan text-color=black")
        return await d

    gemini_pool_dialog = ui.dialog()
    with gemini_pool_dialog, ui.card().classes("bg-[#161618] border border-[#2A2A30] p-5").style(
        "width: min(920px, 96vw); max-width: 96vw; max-height: 92vh;"
    ):
        with ui.row().classes("w-full items-center justify-between"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("manage_accounts", color="#00E5FF").classes("text-2xl")
                ui.label("Gemini Chat Account Pool").classes("text-lg font-bold text-white")
            with ui.row().classes("items-center gap-1"):
                ui.button("Refresh", icon="refresh", on_click=lambda: _render_gemini_pool()).props(
                    "flat dense color=cyan size=sm"
                )
                ui.button(icon="close", on_click=gemini_pool_dialog.close).props("flat round dense color=grey")

        ui.label(
            "Manage your own Google accounts for browser-based Gemini Chat translation (no Gemini API). "
            "Sign in manually inside each isolated browser profile. If Google shows a limit message, the "
            "affected job pauses with progress saved - accounts are never rotated past limits automatically."
        ).classes("text-[11px] text-gray-400 mt-1")

        pool_stats_row = ui.row().classes("w-full gap-2 flex-wrap mt-2")
        pool_accounts_box = ui.column().classes("w-full gap-1 mt-2")
        pool_new_row = ui.row().classes("w-full items-center gap-2 mt-1")
        pool_jobs_box = ui.column().classes("w-full gap-1 mt-2")
        pool_activity_box = ui.column().classes("w-full gap-1 mt-2")

        STATUS_BADGE_COLORS = {
            "AVAILABLE": ("positive", "text-black"),
            "CONNECTED": ("cyan-8", "text-black"),
            "DISCONNECTED": ("grey-7", "text-white"),
            "LOGIN_REQUIRED": ("amber-8", "text-black"),
            "SESSION_EXPIRED": ("orange-8", "text-black"),
            "NEEDS_ATTENTION": ("deep-orange-6", "text-white"),
            "LIMIT_REACHED": ("negative", "text-white"),
            "DISABLED": ("grey-9", "text-gray-400"),
        }

        def _pool_status_badge(status: str):
            color, text_color = STATUS_BADGE_COLORS.get(status, ("grey", "text-white"))
            return ui.badge(status, color=color).classes(f"text-[10px] {text_color} font-semibold")

        def _render_pool_stats() -> None:
            pool_stats_row.clear()
            with pool_stats_row:
                st = get_pool().stats()
                chips = [
                    ("Total Accounts", st["total"], "#26262B", "text-white"),
                    ("Connected", st["connected"], "#00838F", "text-white"),
                    ("Available", st["available"], "#00875A", "text-white"),
                    ("Need Attention", st["attention"], "#B45309", "text-white"),
                    ("Active Jobs", st["active_jobs"], "#1E5BB8", "text-white"),
                    ("Paused Jobs", st["paused_jobs"], "#C2410C", "text-white"),
                ]
                for label, value, color, tcolor in chips:
                    with ui.card().classes("p-2 min-w-[110px] flex-1").style(f"background: {color};"):
                        ui.label(str(value)).classes(f"text-xl font-bold {tcolor} text-center")
                        ui.label(label).classes(f"text-[10px] {tcolor} text-center opacity-80")

        def _render_pool_accounts() -> None:
            pool_accounts_box.clear()
            accounts = get_pool().store.list_accounts()
            with pool_accounts_box:
                ui.label(f"Accounts ({len(accounts)}/5)").classes("text-sm font-semibold text-[#00E5FF]")
                if not accounts:
                    ui.label("No accounts yet. Add your first Google account below.").classes(
                        "text-xs text-gray-500 py-2"
                    )
                for acc in accounts:
                    status = acc["status"]
                    with ui.row().classes(
                        "w-full items-center justify-between bg-[#1D1D21] border border-[#2A2A30] rounded px-2 py-1.5 gap-2 flex-wrap"
                    ):
                        with ui.row().classes("items-center gap-2 min-w-0 flex-1"):
                            _pool_status_badge(status)
                            ui.label(acc["label"]).classes("text-xs font-bold text-white truncate max-w-[150px]")
                            if acc["email"]:
                                ui.label(acc["email"]).classes("text-[11px] text-gray-400 truncate max-w-[180px]")
                            if acc["note"]:
                                ui.label(acc["note"]).classes("text-[10px] text-gray-500 truncate max-w-[220px]")
                        with ui.row().classes("items-center gap-0.5 flex-wrap"):

                            async def _pool_sign_in(aid=acc["id"]):
                                try:
                                    await run.io_bound(get_pool().sign_in, aid)
                                    ui.notify(
                                        "Browser window opened - sign in with this account's Google login, "
                                        "then press 'I Signed In'.",
                                        type="info", multi_line=True,
                                    )
                                except Exception as exc:
                                    ui.notify(f"Sign-in failed: {exc}", type="negative", multi_line=True)
                                _render_gemini_pool()

                            async def _pool_confirm_login(aid=acc["id"]):
                                try:
                                    status, detail = await run.io_bound(get_pool().confirm_sign_in, aid)
                                    ui.notify(
                                        f"{status}: {detail[:120]}",
                                        type="positive" if status == "CONNECTED" else "warning",
                                        multi_line=True,
                                    )
                                except Exception as exc:
                                    ui.notify(f"Check failed: {exc}", type="negative", multi_line=True)
                                _render_gemini_pool()

                            async def _pool_check(aid=acc["id"]):
                                try:
                                    status, detail = await run.io_bound(get_pool().check_account, aid)
                                    ui.notify(
                                        f"{status}: {detail[:120]}",
                                        type="positive" if status in ("CONNECTED", "AVAILABLE") else "warning",
                                        multi_line=True,
                                    )
                                except Exception as exc:
                                    ui.notify(f"Check failed: {exc}", type="negative", multi_line=True)
                                _render_gemini_pool()

                            async def _pool_open_chat(aid=acc["id"]):
                                try:
                                    await run.io_bound(get_pool()._session(aid).open_for_login)
                                    ui.notify("Gemini chat window opened for this account.", type="info")
                                except Exception as exc:
                                    ui.notify(f"Open failed: {exc}", type="negative", multi_line=True)

                            async def _pool_close_session(aid=acc["id"]):
                                await run.io_bound(get_pool().close_session, aid)
                                _render_gemini_pool()

                            async def _pool_rename(aid=acc["id"], old=acc["label"]):
                                new_label = await _gp_prompt_text(f"Rename account '{old}'", old)
                                if new_label and new_label.strip():
                                    get_pool().rename_account(aid, new_label.strip())
                                    _render_gemini_pool()

                            async def _pool_remove(aid=acc["id"], name=acc["label"]):
                                ok = await _gp_confirm(
                                    f"Remove '{name}'?",
                                    "Its isolated browser profile and saved login data will be deleted from disk.",
                                )
                                if not ok:
                                    return
                                get_pool().remove_account(aid)
                                ui.notify(f"Removed account '{name}'.", type="positive")
                                _render_gemini_pool()

                            if status == "LOGIN_REQUIRED":
                                ui.button("I Signed In", on_click=_pool_confirm_login).props(
                                    "flat dense size=xs color=positive"
                                )
                            if status == "LIMIT_REACHED":

                                def _pool_clear_limit(aid=acc["id"]):
                                    get_pool().clear_limit(aid)
                                    ui.notify("Account marked available again.", type="positive")
                                    _render_gemini_pool()

                                ui.button(icon="check_circle", on_click=_pool_clear_limit).props(
                                    "flat round dense size=xs color=positive"
                                ).tooltip("Acknowledge limit & mark available")
                            ui.button(icon="login", on_click=_pool_sign_in).props("flat round dense size=xs color=cyan").tooltip(
                                "Open browser for manual sign-in"
                            )
                            ui.button(icon="sync", on_click=_pool_check).props("flat round dense size=xs color=grey").tooltip(
                                "Check status against Gemini"
                            )
                            ui.button(icon="chat", on_click=_pool_open_chat).props("flat round dense size=xs color=grey").tooltip(
                                "Open Gemini chat window"
                            )
                            if status == "CONNECTED":
                                ui.button(icon="logout", on_click=_pool_close_session).props(
                                    "flat round dense size=xs color=grey"
                                ).tooltip("Close session (login stays saved)")

                            def _pool_toggle_enable(aid=acc["id"], was_enabled=acc["enabled"]):
                                get_pool().set_enabled(aid, not was_enabled)
                                _render_gemini_pool()

                            ui.button(
                                "Enable" if not acc["enabled"] else "Disable",
                                on_click=_pool_toggle_enable,
                            ).props("flat dense size=xs color=grey")
                            ui.button(icon="edit", on_click=_pool_rename).props("flat round dense size=xs color=grey").tooltip(
                                "Rename"
                            )
                            ui.button(icon="delete", on_click=_pool_remove).props("flat round dense size=xs color=red").tooltip(
                                "Remove account + profile"
                            )

        def _render_pool_add_row() -> None:
            pool_new_row.clear()
            with pool_new_row:
                new_lbl = ui.input(label="Account Name", placeholder="e.g. Account 1 (personal)").props(
                    "dark outlined dense"
                ).classes("flex-1 min-w-[200px]")

                def _pool_add():
                    try:
                        account = get_pool().add_account(new_lbl.value or "")
                        ui.notify(f"Added '{account['label']}'. Use the login button to sign in manually.", type="positive")
                    except ValueError as exc:
                        ui.notify(str(exc), type="warning")
                    _render_gemini_pool()

                async def _pool_check_all():
                    ui.notify("Checking all account sessions...", type="info")
                    results = await run.io_bound(get_pool().check_all_accounts)
                    bad = [r for r in results if r["status"] not in ("CONNECTED", "AVAILABLE")]
                    ui.notify(
                        f"Checked {len(results)} account(s); {len(bad)} need attention." if results else "No enabled accounts.",
                        type="warning" if bad else "positive", multi_line=True,
                    )
                    _render_gemini_pool()

                async def _pool_close_all():
                    await run.io_bound(get_pool().close_all_sessions)
                    ui.notify("All browser sessions closed (logins stay saved).", type="info")
                    _render_gemini_pool()

                ui.button("Add Account", icon="person_add", on_click=_pool_add).props("color=cyan text-color=black dense")
                ui.button("Check All", icon="fact_check", on_click=_pool_check_all).props("outline color=cyan dense")
                ui.button("Close All Sessions", icon="cancel_presentation", on_click=_pool_close_all).props(
                    "outline color=grey dense"
                )

        def _render_pool_jobs() -> None:
            pool_jobs_box.clear()
            jobs = get_pool().store.list_jobs(limit=12)
            with pool_jobs_box:
                ui.label("Translation Jobs").classes("text-sm font-semibold text-[#00E5FF]")
                if not jobs:
                    ui.label("No translation jobs yet. Select the 'Gemini Chat Website' provider, then run Translate.").classes(
                        "text-xs text-gray-500 py-2"
                    )
                for job in jobs:
                    done, total = job["done_batches"], job["total_batches"]
                    pct = int(100 * done / total) if total else 0
                    jcolor = {"active": "positive", "paused": "amber-8", "completed": "cyan-8", "error": "negative"}.get(
                        job["status"], "grey"
                    )
                    with ui.row().classes(
                        "w-full items-center justify-between bg-[#1D1D21] border border-[#2A2A30] rounded px-2 py-1.5 gap-2 flex-wrap"
                    ):
                        with ui.row().classes("items-center gap-2 min-w-0 flex-1"):
                            ui.badge(job["status"].upper(), color=jcolor).classes("text-[10px] text-black font-semibold")
                            ui.label(job["project_name"] or job["project_id"]).classes(
                                "text-xs text-gray-200 truncate max-w-[240px]"
                            )
                            ui.label(f"{done}/{total} batches ({pct}%)").classes("text-[11px] font-mono text-[#00E5FF]")
                            if job["account_label"]:
                                ui.label(f"via {job['account_label']}").classes("text-[11px] text-gray-400")
                            if job["detail"]:
                                ui.label(job["detail"]).classes("text-[10px] text-amber-400 truncate max-w-[220px]")
                        with ui.row().classes("items-center gap-1"):
                            accounts = get_pool().store.list_accounts()
                            if accounts:
                                acc_opts = {str(a["id"]): a["label"] for a in accounts}
                                reassign_sel = ui.select(
                                    options=acc_opts,
                                    value=str(job["account_id"]) if job["account_id"] else None,
                                    label="Assign",
                                ).props("dark outlined dense").classes("w-36")

                                def _pool_reassign(pid=job["project_id"], sel=reassign_sel):
                                    if not sel.value:
                                        ui.notify("Pick an account first.", type="warning")
                                        return
                                    get_pool().reassign_job(pid, int(sel.value))
                                    ui.notify("Job reassigned.", type="positive")
                                    _render_gemini_pool()

                                ui.button("Set", on_click=_pool_reassign).props("flat dense size=xs color=cyan")
                            if job["status"] == "paused":
                                def _pool_resume(pid=job["project_id"]):
                                    get_pool().resume_job(pid)
                                    ui.notify("Job resumed - run Translate again to continue.", type="positive")
                                    _render_gemini_pool()

                                ui.button("Resume", icon="play_arrow", on_click=_pool_resume).props(
                                    "flat dense size=xs color=positive"
                                )

        def _render_pool_activity() -> None:
            pool_activity_box.clear()
            events = get_pool().activity_log(limit=30)
            with pool_activity_box:
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("Activity Log").classes("text-sm font-semibold text-[#00E5FF]")

                    def _pool_copy_log():
                        lines = [
                            f"[{time.strftime('%m-%d %H:%M:%S', time.localtime(e['ts']))}] {e['event']}"
                            + (f" ({e['account_label']})" if e.get("account_label") else "")
                            + (f" - {e['detail']}" if e["detail"] else "")
                            for e in get_pool().activity_log(limit=200)
                        ]
                        ui.run_javascript(f"navigator.clipboard.writeText({json.dumps(chr(10).join(lines))})")
                        ui.notify(f"Copied {len(lines)} activity entries.", type="positive")

                    ui.button("Copy", icon="content_copy", on_click=_pool_copy_log).props("flat dense size=sm color=grey")
                with ui.element("div").classes(
                    "w-full max-h-[180px] overflow-y-auto nle-scroll bg-[#0B0B0D] border border-[#2A2A30] rounded px-2 py-1 font-mono"
                ):
                    if not events:
                        ui.label("(no activity yet)").classes("text-[10px] text-gray-500")
                    for e in events:
                        stamp = time.strftime("%m-%d %H:%M:%S", time.localtime(e["ts"]))
                        who = e.get("account_label") or "-"
                        line = f"[{stamp}] {e['event']} ({who})" + (f" - {e['detail']}" if e["detail"] else "")
                        ui.label(line).classes("text-[10px] text-gray-300 leading-tight break-all")

        def _render_gemini_pool() -> None:
            _render_pool_stats()
            _render_pool_accounts()
            _render_pool_add_row()
            _render_pool_jobs()
            _render_pool_activity()
    # ==========================================================================
    # Top Header & Studio Automation / Manual Pipeline Bar
    # ==========================================================================    # ==========================================================================
    # Top Header & Studio Automation / Manual Pipeline Bar
    # ==========================================================================
    with ui.header().classes("bg-[#161618] border-b border-[#2A2A30] px-4 py-2 flex-col gap-2"):
        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
            with ui.row().classes("items-center gap-3 min-w-0"):
                ui.icon("graphic_eq", color="#00E5FF").classes("text-2xl shrink-0")
                ui.label("Dubbing Studio KH").classes("text-base font-bold tracking-wide text-white shrink-0")
                project_badge = ui.badge("No Video Loaded", color="grey").classes("text-xs max-w-[240px] sm:max-w-[360px] truncate")

            with ui.row().classes("items-center gap-2 flex-wrap"):
                ui.button(
                    "Import Video",
                    icon="video_file",
                    on_click=lambda: (_render_recent(), import_dialog.open()),
                ).props("color=cyan text-color=black dense")

                ui.button(
                    "Batch Queue",
                    icon="queue_music",
                    on_click=lambda: (_render_batch_table(), batch_dialog.open()),
                ).props("outline color=cyan dense")

                lang_sel = ui.select(
                    options=SOURCE_LANGUAGE_OPTIONS,
                    value=ctrl.settings.source_language,
                    label="Source",
                    on_change=lambda e: (
                        setattr(ctrl.settings, "source_language", e.value),
                        save_settings(ctrl.settings),
                    ),
                ).props("dark outlined dense").classes("w-44")

                voice_mode_sel = ui.select(
                    options=VOICE_MODE_OPTIONS,
                    value=ctrl.settings.edge_voice_mode,
                    label="Edge-TTS Voice",
                    on_change=lambda e: (
                        setattr(ctrl.settings, "edge_voice_mode", e.value),
                        save_settings(ctrl.settings),
                        ui.notify(f"Edge-TTS voice mode: {VOICE_MODE_OPTIONS.get(e.value, e.value)}", type="info"),
                    ),
                ).props("dark outlined dense").classes("w-60")

                ui.button(
                    "Models & Hardware",
                    icon="memory",
                    on_click=lambda: (_render_models_modal(), models_dialog.open()),
                ).props("outline color=grey dense")

                ui.button(
                    "API Setup",
                    icon="hub",
                    on_click=api_dialog.open,
                ).props("outline color=grey dense")

                ui.button(
                    "Voice Library (Soon)",
                    icon="record_voice_over",
                    on_click=voice_dialog.open,
                ).props("outline color=amber dense")

                ui.button(
                    "Gemini Pool",
                    icon="manage_accounts",
                    on_click=lambda: (_render_gemini_pool(), gemini_pool_dialog.open()),
                ).props("outline color=cyan dense")

        # Pipeline Bar + Progress Status
        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
            with ui.row().classes("items-center gap-1.5 flex-wrap"):
                def _require_project() -> Optional[ProjectState]:
                    if not ctrl.project:
                        ui.notify("Import a video first.", type="warning")
                        return None
                    return ctrl.project

                def _action_auto_dub_all():
                    proj = _require_project()
                    if not proj:
                        return
                    proj.source_language = ctrl.settings.source_language

                    def _job(cb):
                        cb("Step 1/4: Separating vocals & SFX...", 0.05)
                        separate_vocals_and_sfx(
                            proj,
                            ctrl.settings,
                            progress_cb=lambda m, f: cb(m, 0.05 + f * 0.25),
                            cancel_event=ctrl.cancel_event,
                        )
                        cb("Step 2/4: Transcribing & detecting speakers...", 0.30)
                        transcribe_project_audio(
                            proj,
                            ctrl.settings,
                            progress_cb=lambda m, f: cb(m, 0.30 + f * 0.20),
                            cancel_event=ctrl.cancel_event,
                        )
                        detect_genders_and_extract_refs(
                            proj,
                            ctrl.settings,
                            progress_cb=lambda m, f: cb(m, 0.50 + f * 0.05),
                            cancel_event=ctrl.cancel_event,
                        )
                        cb("Step 3/4: Translating to Khmer...", 0.55)
                        translate_project_segments(
                            proj,
                            ctrl.settings,
                            force=False,
                            progress_cb=lambda m, f: cb(m, 0.55 + f * 0.22),
                            cancel_event=ctrl.cancel_event,
                        )
                        cb("Step 4/4: Synthesizing Khmer TTS...", 0.77)
                        synthesize_project_segments(
                            proj,
                            ctrl.settings,
                            force=False,
                            concurrency=4,
                            progress_cb=lambda m, f: cb(m, 0.77 + f * 0.21),
                            cancel_event=ctrl.cancel_event,
                        )
                        ctrl._refresh_waveform_peaks()
                        ctrl.selected_seg_id = proj.segments[0].id if proj.segments else None
                        ctrl.task.refresh_script = True
                        ctrl.task.refresh_timeline = True
                        cb("Auto-Dub All complete! Ready to review & export.", 1.0)

                    ctrl.run_background("Auto-Dub All", _job)

                def _action_separate_sfx():
                    proj = _require_project()
                    if not proj:
                        return

                    def _job(cb):
                        separate_vocals_and_sfx(proj, ctrl.settings, progress_cb=cb, cancel_event=ctrl.cancel_event)
                        ctrl._refresh_waveform_peaks()
                        ctrl.task.refresh_timeline = True

                    ctrl.run_background("Separate SFX", _job)

                def _action_transcribe():
                    proj = _require_project()
                    if not proj:
                        return
                    proj.source_language = ctrl.settings.source_language

                    def _job(cb):
                        transcribe_project_audio(
                            proj,
                            ctrl.settings,
                            progress_cb=lambda m, f: cb(m, f * 0.85),
                            cancel_event=ctrl.cancel_event,
                        )
                        detect_genders_and_extract_refs(
                            proj,
                            ctrl.settings,
                            progress_cb=lambda m, f: cb(m, 0.85 + f * 0.15),
                            cancel_event=ctrl.cancel_event,
                        )
                        ctrl.selected_seg_id = proj.segments[0].id if proj.segments else None
                        ctrl.task.refresh_script = True
                        ctrl.task.refresh_timeline = True

                    ctrl.run_background("Transcribe & Gender", _job)

                async def _action_import_srt():
                    proj = _require_project()
                    if not proj:
                        return
                    srt_file = await run.io_bound(_pick_native_srt)
                    if not srt_file:
                        return
                    segs = parse_srt_file(srt_file, default_voice=ctrl.settings.male_voice)
                    if not segs:
                        ui.notify("No valid cues found in SRT.", type="warning")
                        return
                    proj.segments = segs
                    save_project(proj)
                    ctrl.selected_seg_id = segs[0].id
                    refresh_all_views()
                    ui.notify(f"Imported {len(segs)} subtitle cues from SRT.", type="positive")

                def _action_translate():
                    proj = _require_project()
                    if not proj:
                        return

                    def _job(cb):
                        translate_project_segments(proj, ctrl.settings, force=False, progress_cb=cb, cancel_event=ctrl.cancel_event)
                        ctrl.task.refresh_script = True
                        ctrl.task.refresh_timeline = True

                    ctrl.run_background("Translate to Khmer", _job)

                def _action_dub_all():
                    proj = _require_project()
                    if not proj:
                        return

                    def _job(cb):
                        synthesize_project_segments(proj, ctrl.settings, force=False, concurrency=4, progress_cb=cb, cancel_event=ctrl.cancel_event)
                        ctrl.task.refresh_script = True
                        ctrl.task.refresh_timeline = True

                    ctrl.run_background("Dub All Khmer TTS", _job)

                def _action_export_srt():
                    proj = _require_project()
                    if not proj or not proj.segments:
                        ui.notify("No segments to export.", type="warning")
                        return
                    out = export_project_srt(proj, use_khmer=True)
                    ui.notify(f"Exported SRT: {out}", type="positive")

                def _action_export_mp4():
                    proj = _require_project()
                    if not proj:
                        return

                    def _job(cb):
                        out = export_project_mp4(proj, progress_cb=cb, cancel_event=ctrl.cancel_event)
                        cb(f"Exported MP4: {out}", 1.0)

                    ctrl.run_background("Export MP4", _job)

                ui.button("Auto-Dub All (1-Click)", icon="auto_awesome", on_click=_action_auto_dub_all).props("color=cyan text-color=black dense")
                ui.button("Cancel", icon="stop", on_click=ctrl.cancel_event.set).props("outline color=negative dense")
                ui.separator().props("vertical").classes("mx-1 bg-[#2A2A30]")
                ui.button("1. Separate SFX", on_click=_action_separate_sfx).props("outline color=grey dense size=sm")
                ui.button("2. Transcribe", on_click=_action_transcribe).props("outline color=grey dense size=sm")
                ui.button("+ Import SRT", on_click=_action_import_srt).props("flat color=cyan dense size=sm")
                ui.button("3. Translate", on_click=_action_translate).props("outline color=grey dense size=sm")
                ui.button("4. Dub All (TTS)", on_click=_action_dub_all).props("outline color=grey dense size=sm")
                ui.button("5. Export SRT", on_click=_action_export_srt).props("outline color=teal dense size=sm")
                ui.button("6. Export MP4", on_click=_action_export_mp4).props("color=positive dense size=sm")

            with ui.row().classes("items-center gap-2 min-w-[260px]"):
                status_label = ui.label("Ready").classes("text-xs text-gray-300 truncate max-w-[240px]")
                status_bar = ui.linear_progress(value=0.0, show_value=False).props("color=cyan rounded").classes("w-28")

    # ==========================================================================
    # Main CapCut-Style 4-Pane Dark NLE Workspace
    # ==========================================================================
    with ui.column().classes("w-full max-w-full min-w-0 px-3 py-2 gap-2"):
        with ui.element("div").classes(
            "w-full min-w-0 grid grid-cols-1 lg:grid-cols-12 gap-2 lg:h-[53vh] lg:min-h-[380px]"
        ):

            # ------------------------------------------------------------------
            # PANE 1 (Top-Left): Paginated Script Bin
            # ------------------------------------------------------------------
            with ui.column().classes(
                "col-span-1 lg:col-span-4 nle-panel p-2.5 h-[360px] lg:h-full min-w-0 min-h-0 flex flex-col flex-nowrap gap-2 overflow-hidden"
            ):
                # Left tool rail (CapCut-style): switch tools without dialogs
                with ui.tabs().props("dense no-caps inline active-bg-color=transparent indicator-color=cyan").classes(
                    "w-full min-h-0 border-b border-[#2A2A30]"
                ) as left_tool_tabs:
                    tool_script = ui.tab("Script", icon="article")
                    tool_subs = ui.tab("Subs", icon="subtitles")
                    tool_mask = ui.tab("Mask", icon="blur_on")
                    tool_xf = ui.tab("Xform", icon="crop_rotate")
                    tool_exp = ui.tab("Export", icon="movie")

                with ui.tab_panels(left_tool_tabs, value=tool_script).classes(
                    "w-full flex-1 min-h-0 bg-transparent"
                ):
                    with ui.tab_panel(tool_script).classes("p-0 flex flex-col flex-nowrap flex-1 min-h-0 overflow-hidden"):
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label("Script Bin").classes("text-sm font-bold text-[#00E5FF]")
                            with ui.row().classes("items-center gap-1"):
                                def _add_new_line():
                                    if not ctrl.project:
                                        ui.notify("Import a video first.", type="warning")
                                        return
                                    new_id = ctrl.project.next_segment_id()
                                    t0 = round(ctrl.playhead_sec, 2)
                                    from config import Segment
                                    seg = Segment(
                                        id=new_id,
                                        start=t0,
                                        end=round(t0 + 2.5, 2),
                                        source_text="",
                                        khmer_text="សួស្តី",
                                        gender="M",
                                        voice=ctrl.settings.male_voice,
                                    )
                                    ctrl.project.segments.append(seg)
                                    ctrl.project.segments.sort(key=lambda s: (s.start, s.id))
                                    save_project(ctrl.project)
                                    ctrl.selected_seg_id = seg.id
                                    render_script_bin()
                                    render_inspector()
                                    sync_timeline_js()

                                ui.button("+ Add Line", on_click=_add_new_line).props("outline color=cyan dense size=sm")

                        with ui.row().classes("w-full items-center gap-1.5"):
                            search_in = ui.input(
                                placeholder="Search source / Khmer...",
                                on_change=lambda e: (
                                    setattr(ctrl, "search_query", e.value or ""),
                                    setattr(ctrl, "current_page", 1),
                                    render_script_bin(),
                                ),
                            ).props("dark outlined dense clearable").classes("flex-1")

                            jump_in = ui.input(placeholder="MM:SS").props("dark outlined dense").classes("w-20")

                            def _jump_time():
                                try:
                                    target = parse_timestamp_str(jump_in.value or "0")
                                except ValueError:
                                    ui.notify("Invalid timecode (use MM:SS or HH:MM:SS).", type="warning")
                                    return
                                ctrl.playhead_sec = target
                                ui.run_javascript(f"window.DubStudioNLE.seekVideo({target});")
                                if ctrl.project:
                                    filtered = ctrl.filtered_segments()
                                    for idx, seg in enumerate(filtered):
                                        if seg.end >= target:
                                            ctrl.current_page = (idx // PAGE_SIZE) + 1
                                            ctrl.selected_seg_id = seg.id
                                            break
                                    render_script_bin()
                                    render_inspector()

                            ui.button("Go", on_click=_jump_time).props("outline color=grey dense size=sm")

                        script_list_box = ui.column().classes("w-full flex-1 overflow-y-auto nle-scroll gap-1.5 pr-1")

                        with ui.row().classes("w-full items-center justify-between pt-1 border-t border-[#2A2A30]"):
                            page_info_lbl = ui.label("Page 1 / 1 (0 lines)").classes("text-xs text-gray-400")
                            with ui.row().classes("items-center gap-1"):
                                ui.button(
                                    icon="chevron_left",
                                    on_click=lambda: (
                                        setattr(ctrl, "current_page", max(1, ctrl.current_page - 1)),
                                        render_script_bin(),
                                    ),
                                ).props("flat dense color=cyan size=sm")
                                ui.button(
                                    icon="chevron_right",
                                    on_click=lambda: (
                                        setattr(ctrl, "current_page", min(ctrl.total_pages(), ctrl.current_page + 1)),
                                        render_script_bin(),
                                    ),
                                ).props("flat dense color=cyan size=sm")
                    with ui.tab_panel(tool_mask).classes("p-1"):
                        studio_mask_box = ui.column().classes("w-full gap-1")
                    with ui.tab_panel(tool_subs).classes("p-1"):
                        studio_subs_box = ui.column().classes("w-full gap-2")
                    with ui.tab_panel(tool_xf).classes("p-1"):
                        studio_xf_box = ui.column().classes("w-full gap-2")
                    with ui.tab_panel(tool_exp).classes("p-1"):
                        studio_exp_box = ui.column().classes("w-full gap-2")

            # PANE 2 (Top-Center): Live Video Monitor
            # ------------------------------------------------------------------
            with ui.column().classes(
                "col-span-1 lg:col-span-4 nle-panel p-2.5 h-[340px] lg:h-full min-w-0 min-h-0 flex flex-col flex-nowrap justify-between gap-2 overflow-hidden"
            ):
                with ui.row().classes("w-full items-center justify-between shrink-0"):
                    ui.label("Video Monitor").classes("text-sm font-bold text-[#00E5FF]")
                    monitor_time_lbl = ui.label("00:00.00 / 00:00.00").classes("text-xs font-mono text-gray-300")

                video_stage = ui.element("div").classes(
                    "relative w-full flex-1 min-h-0 bg-black rounded overflow-hidden border border-[#2A2A30]"
                )
                with video_stage:
                    video_html = ui.html(
                        '<div class="text-xs text-gray-500">Import a video to preview</div>'
                    ).classes("nle-video-wrap flex-1 min-h-0")

                    subtitle_overlay = ui.label("").classes(
                        "khmer-font absolute bottom-3 left-3 right-3 text-center text-sm font-bold "
                        "text-white bg-black/70 px-3 py-1.5 rounded pointer-events-none"
                    )
                    subtitle_overlay.visible = False

                with ui.row().classes("w-full items-center justify-between gap-2"):
                    with ui.row().classes("items-center gap-1"):
                        ui.button(
                            icon="replay_5",
                            on_click=lambda: ui.run_javascript(
                                "const v=document.getElementById('nle-video'); if(v) window.DubStudioNLE.seekVideo(Math.max(0, v.currentTime-5));"
                            ),
                        ).props("flat dense color=grey")
                        ui.button(
                            icon="play_arrow",
                            on_click=lambda: ui.run_javascript(
                                "const v=document.getElementById('nle-video'); if(v){ if(v.paused){v.play();}else{v.pause();} }"
                            ),
                        ).props("color=cyan text-color=black dense")
                        ui.button(
                            icon="forward_5",
                            on_click=lambda: ui.run_javascript(
                                "const v=document.getElementById('nle-video'); if(v) window.DubStudioNLE.seekVideo(v.currentTime+5);"
                            ),
                        ).props("flat dense color=grey")

                    async def _toggle_preview_audio(e):
                        ctrl.audio_preview_mode = e.value
                        if e.value == "dubbed" and ctrl.project:
                            mix_wav = ctrl.project.project_dir / "dubbed_mix.wav"
                            if not mix_wav.is_file():
                                ui.notify("Building Khmer mix preview...", type="info")
                                await run.io_bound(build_dubbed_mix_wav, ctrl.project)
                            render_video_monitor()

                    ui.toggle(
                        {"original": "Original", "dubbed": "Khmer Mix"},
                        value=ctrl.audio_preview_mode,
                        on_change=_toggle_preview_audio,
                    ).props("dense no-caps color=cyan toggle-color=cyan")

            # ------------------------------------------------------------------
            # PANE 3 (Top-Right): Clip & Audio Mixer Inspector
            # ------------------------------------------------------------------
            with ui.column().classes(
                "col-span-1 lg:col-span-4 nle-panel p-2.5 h-auto lg:h-full min-w-0 min-h-0 flex flex-col flex-nowrap gap-2 overflow-y-auto nle-scroll"
            ):
                ui.label("Clip & Audio Mixer Inspector").classes("text-sm font-bold text-[#00E5FF]")
                inspector_box = ui.column().classes("w-full gap-2")

                ui.separator().classes("bg-[#2A2A30] my-1")
                ui.label("Global Audio Mixer & Export").classes("text-xs font-bold text-gray-300")
                with ui.column().classes("w-full bg-[#1D1D21] border border-[#2A2A30] rounded p-2.5 gap-2"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("SFX Volume (dB)").classes("text-xs text-gray-300")
                        sfx_db_lbl = ui.label(f"{ctrl.settings.sfx_volume_db:+.1f} dB").classes("text-xs font-mono text-[#00E5FF]")
                    sfx_slider = ui.slider(min=-24, max=6, step=0.5, value=ctrl.settings.sfx_volume_db).props("color=cyan dense")

                    def _on_sfx_change(e):
                        val = float(e.args if not isinstance(e.args, (list, tuple)) else e.args[0])
                        sfx_db_lbl.text = f"{val:+.1f} dB"
                        ctrl.settings.sfx_volume_db = val
                        save_settings(ctrl.settings)
                        if ctrl.project:
                            ctrl.project.sfx_volume_db = val
                            save_project(ctrl.project)

                    sfx_slider.on("update:model-value", _on_sfx_change)

                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("Speech Ducking (dB)").classes("text-xs text-gray-300")
                        duck_db_lbl = ui.label(f"{ctrl.settings.ducking_db:+.1f} dB").classes("text-xs font-mono text-[#00E5FF]")
                    duck_slider = ui.slider(min=-24, max=0, step=1.0, value=ctrl.settings.ducking_db).props("color=cyan dense")

                    def _on_duck_change(e):
                        val = float(e.args if not isinstance(e.args, (list, tuple)) else e.args[0])
                        duck_db_lbl.text = f"{val:+.1f} dB"
                        ctrl.settings.ducking_db = val
                        save_settings(ctrl.settings)
                        if ctrl.project:
                            ctrl.project.ducking_db = val
                            save_project(ctrl.project)

                    duck_slider.on("update:model-value", _on_duck_change)

                    burn_switch = ui.switch("Burn-in Khmer Subtitles on MP4 Export", value=ctrl.settings.burn_subtitles).props("color=cyan dense")

                    def _on_burn_change(e):
                        val = bool(e.args if not isinstance(e.args, (list, tuple)) else e.args[0])
                        ctrl.settings.burn_subtitles = val
                        save_settings(ctrl.settings)
                        if ctrl.project:
                            ctrl.project.burn_subtitles = val
                            save_project(ctrl.project)

                    burn_switch.on("update:model-value", _on_burn_change)

                    with ui.row().classes("w-full items-center justify-between gap-2"):
                        ui.label("Original Voice").classes("text-xs text-gray-300")
                        orig_voice_hint = ui.label("").classes("text-[10px] text-gray-500")

                    def _on_orig_voice_change(e):
                        mode = e.value or "remove"
                        ctrl.settings.original_voice_mode = mode
                        save_settings(ctrl.settings)
                        if ctrl.project:
                            ctrl.project.original_voice_mode = mode
                            save_project(ctrl.project)
                        orig_voice_hint.text = (
                            "Original vocals mixed back, ducked under the dub."
                            if mode == "keep_ducked"
                            else "Professional dub: original voice fully removed."
                        )
                        if mode == "keep_ducked" and ctrl.settings.bypass_demucs:
                            ui.notify(
                                "Bypass Demucs is ON - there is no isolated vocals stem, so the original voice "
                                "cannot be kept. Turn off 'Bypass Demucs' and run Separation first.",
                                type="warning", multi_line=True,
                            )

                    original_voice_sel = ui.select(
                        options=ORIGINAL_VOICE_MODE_OPTIONS,
                        value=ctrl.settings.original_voice_mode,
                        on_change=_on_orig_voice_change,
                    ).props("dark outlined dense").classes("flex-1")

                    bypass_warn_lbl = ui.label(
                        "⚠ Bypass Demucs is ON: separation is skipped, so mixes have NO background music/SFX "
                        "(fully silent background) and the original voice cannot be removed from the dub. "
                        "Turn it off in 'Models & Hardware' and run Separation."
                    ).classes("text-[10px] text-amber-400 leading-snug")
                    bypass_warn_lbl.visible = ctrl.settings.bypass_demucs

                    def _sync_bypass_warning() -> None:
                        bypass_warn_lbl.visible = bool(ctrl.settings.bypass_demucs)

        # ----------------------------------------------------------------------
        # Vertical splitter: drag to resize the workspace grid height
        ui.html(
            """
            <div id="nle-vsplit" title="Drag to resize workspace height">
              <div class="nle-vsplit-grip"></div>
            </div>
            <style>
              #nle-vsplit {
                height: 12px;
                margin: 0 0 2px 0;
                display: flex;
                align-items: center;
                justify-content: center;
                cursor: row-resize;
                user-select: none;
                touch-action: none;
              }
              #nle-vsplit:hover .nle-vsplit-grip,
              #nle-vsplit.dragging .nle-vsplit-grip {
                background: #00E5FF;
                box-shadow: 0 0 8px rgba(0, 229, 255, 0.55);
              }
              .nle-vsplit-grip {
                width: 140px;
                height: 4px;
                border-radius: 2px;
                background: #3A3A44;
                transition: background 0.15s ease, box-shadow 0.15s ease;
              }
            </style>
                        """
        )
        ui.add_body_html(
            """
            <script>
            (function(){
              var tries = 0;
              var timer = setInterval(function(){
                tries += 1;
                var bar = document.getElementById('nle-vsplit');
                var grid = bar && bar.parentElement ? bar.parentElement.previousElementSibling : null;
                if ((!bar || !grid) && tries < 80) return;
                clearInterval(timer);
                if (!bar || !grid || bar.dataset.vsBound) return;
                bar.dataset.vsBound = '1';
                function clamp(px){
                  var maxH = Math.max(380, window.innerHeight * 0.82);
                  return Math.max(300, Math.min(maxH, px));
                }
                function apply(px){ grid.style.height = clamp(px) + 'px'; }
                var saved = parseFloat(localStorage.getItem('nleGridH') || '');
                if (saved && !isNaN(saved)) apply(saved);
                var dragging = false, y0 = 0, h0 = 0;
                bar.addEventListener('mousedown', function(e){
                  dragging = true; y0 = e.clientY;
                  h0 = grid.getBoundingClientRect().height;
                  bar.classList.add('dragging');
                  document.body.style.userSelect = 'none';
                  document.body.style.cursor = 'row-resize';
                  e.preventDefault();
                });
                window.addEventListener('mousemove', function(e){
                  if (!dragging) return;
                  apply(h0 + (e.clientY - y0));
                });
                window.addEventListener('mouseup', function(){
                  if (!dragging) return;
                  dragging = false;
                  bar.classList.remove('dragging');
                  document.body.style.userSelect = '';
                  document.body.style.cursor = '';
                  try { localStorage.setItem('nleGridH', String(Math.round(grid.getBoundingClientRect().height))); } catch(err) {}
                });
              }, 250);
            })();
            </script>
            """
        )

        # PANE 4 (Bottom Full-Width): Multi-Track Magnetic Timeline
        # ----------------------------------------------------------------------
        with ui.column().classes("w-full min-w-0 nle-panel p-2.5 gap-1.5 overflow-hidden"):
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                with ui.row().classes("items-center gap-3 min-w-0 flex-wrap"):
                    ui.label("Multi-Track Magnetic Timeline").classes("text-sm font-bold text-[#00E5FF]")
                    tl_legend = ui.label("Drag clips to move • drag edges to trim • click ruler to seek").classes("text-xs text-gray-400")
                with ui.row().classes("items-center gap-2"):
                    ui.label("Zoom").classes("text-xs text-gray-400")
                    zoom_slider = ui.slider(min=10, max=120, step=5, value=40).props("color=cyan dense").classes("w-36")

                    def _on_zoom_change(e):
                        raw = e.args if not isinstance(e.args, (list, tuple)) else e.args[0]
                        ctrl.timeline_zoom_px_per_sec = float(raw)
                        sync_timeline_js()

                    zoom_slider.on("update:model-value", _on_zoom_change)

            timeline_html = ui.html(
                """
                <div id="nle-timeline-wrap">
                  <div id="nle-gutter">
                    <div class="tl-gutter-cell" style="height:26px; align-items:flex-start;">
                      <span class="tl-gutter-title" style="color:#00E5FF;">TIMELINE</span>
                    </div>
                    <div class="tl-gutter-cell" style="height:58px;">
                      <span class="tl-gutter-title">&#127908; Khmer Dub</span>
                      <span class="tl-gutter-sub" id="nle-gutter-dub-sub">0 clips</span>
                      <span class="tl-gutter-sub" id="nle-gutter-zoom">Zoom: 40 px/s</span>
                    </div>
                    <div class="tl-gutter-cell" style="height:54px;">
                      <span class="tl-gutter-title" style="color:#8B5CF6;">&#127908; Original Vocals</span>
                      <span class="tl-gutter-sub">Separated voice stem</span>
                    </div>
                    <div class="tl-gutter-cell" style="height:54px;">
                      <span class="tl-gutter-title" style="color:#22C55E;">&#127925; Music &amp; SFX</span>
                      <span class="tl-gutter-sub">Background (no voice)</span>
                    </div>
                  </div>
                  <div id="nle-timeline-viewport" class="nle-scroll" style="height:200px; width:100%;">
                    <div id="nle-timeline-inner" style="position:relative; height:196px; min-width:100%;">
                      <div id="nle-playhead" style="left:0px;"></div>
                      <div id="nle-time-chip" style="left:0px;">00:00.0</div>
                      <div id="nle-ruler"></div>
                      <div id="nle-dub-track"></div>
                      <div id="ws-vocals"></div>
                      <div id="ws-sfx"></div>
                    </div>
                  </div>
                </div>
                <audio id="nle-clip-preview" style="display:none;"></audio>
                """
            ).classes("w-full min-w-0")

            # Console log (below the timeline)
            with ui.column().classes("w-full gap-1 mt-1"):
                with ui.row().classes("w-full items-center justify-between"):
                    with ui.row().classes("items-center gap-1.5"):
                        ui.icon("terminal").classes("text-[#00E5FF]").style("font-size:14px")
                        ui.label("Console Log").classes("text-xs font-bold text-gray-300")
                        console_count_lbl = ui.label("0 lines").classes("text-[10px] font-mono text-gray-500")
                    with ui.row().classes("items-center gap-1"):
                        ui.button("Copy", icon="content_copy", on_click=lambda: _copy_console()).props(
                            "flat dense size=sm color=grey"
                        )
                        ui.button("Clear", icon="clear_all", on_click=lambda: _clear_console()).props(
                            "flat dense size=sm color=grey"
                        )
                console_log = ui.log(max_lines=500).classes(
                    "w-full h-28 text-[11px] leading-tight font-mono bg-[#0B0B0D] text-gray-300 "
                    "border border-[#2A2A30] rounded px-2 py-1"
                )

            def _push_new_console_lines() -> None:
                if ctrl.console_sent_seq == ctrl.console_seq:
                    return
                for seq, line in ctrl.console_lines:
                    if seq > ctrl.console_sent_seq:
                        console_log.push(line)
                ctrl.console_sent_seq = ctrl.console_seq
                n = len(ctrl.console_lines)
                console_count_lbl.text = f"{n} line" if n == 1 else f"{n} lines"

            def _copy_console() -> None:
                lines = [line for _, line in ctrl.console_lines]
                if not lines:
                    ui.notify("Console log is empty.", type="info")
                    return
                js = f"""(() => {{
                    const text = {json.dumps(chr(10).join(lines))};
                    if (navigator.clipboard && window.isSecureContext) {{
                        navigator.clipboard.writeText(text);
                    }} else {{
                        const ta = document.createElement('textarea');
                        ta.value = text;
                        ta.style.position = 'fixed';
                        ta.style.opacity = '0';
                        document.body.appendChild(ta);
                        ta.select();
                        document.execCommand('copy');
                        ta.remove();
                    }}
                }})()"""
                ui.run_javascript(js)
                ui.notify(f"Copied {len(lines)} console line(s) to clipboard.", type="positive")

            def _clear_console() -> None:
                ctrl.console_lines.clear()
                ctrl.console_sent_seq = ctrl.console_seq
                console_log.clear()
                console_count_lbl.text = "0 lines"

            if not ctrl.console_lines:
                ctrl.log_console("Console ready — pipeline messages appear here.")
            _push_new_console_lines()

    # ==========================================================================
    # Rendering & Synchronization Helpers
    # ==========================================================================

    # ==========================================================================
    # Subtitle & Video Studio tools (hosted in the LEFT panel tool tabs)
    # ==========================================================================

    def _st_save() -> None:
        if ctrl.project:
            save_project(ctrl.project)
        push_studio_state()

    def _set_style(key: str, val) -> None:
        if not ctrl.project:
            return
        mgr = SubtitleStyleManager(ctrl.project.studio)
        s = mgr.active()
        setattr(s, key, val)
        mgr.update(s)
        _st_save()

    def _preset_options() -> dict:
        return {s.id: s.name for s in SubtitleStyleManager(ctrl.project.studio).all()}

    def _on_left_tool_tab(e):
        """Mask editing is live only while the Mask tool tab is selected."""
        tab_id = e.args if not isinstance(e.args, (list, tuple)) else e.args[0]
        ctrl.studio_editing = tab_id == "Mask"
        if tab_id == "Subs":
            _sync_style_controls()
        if tab_id == "Mask":
            _render_masks_ui()
        if tab_id == "Xform":
            _sync_transform_controls()
        if tab_id == "Export":
            _sync_export_controls()
            _update_export_estimate()
        push_studio_state()

    # ---------------- Subtitles tab ----------------
    with studio_subs_box:
        preset_sel = ui.select(options=_preset_options(), label="Style Preset", with_input=True).props(
            "dark outlined dense"
        ).classes("w-full")
        preset_name = ui.input(label="Preset Name").props("dark outlined dense").classes("w-full")
        with ui.row().classes("w-full gap-1 flex-wrap"):
            def _st_duplicate():
                if not ctrl.project:
                    return
                mgr = SubtitleStyleManager(ctrl.project.studio)
                dup = mgr.duplicate(mgr.active().id)
                if dup:
                    mgr.set_active(dup.id)
                    preset_sel.options = _preset_options()
                    preset_sel.value = dup.id
                    _sync_style_controls()
                    push_studio_state()
                    ui.notify(f"Duplicated as '{dup.name}'.", type="positive")

            def _st_rename():
                if not ctrl.project or not preset_name.value.strip():
                    return
                mgr = SubtitleStyleManager(ctrl.project.studio)
                mgr.rename(mgr.active().id, preset_name.value.strip())
                preset_sel.options = _preset_options()
                ui.notify("Preset renamed.", type="positive")

            def _st_delete():
                if not ctrl.project:
                    return
                mgr = SubtitleStyleManager(ctrl.project.studio)
                if mgr.delete(mgr.active().id):
                    ui.notify("Preset deleted.", type="positive")
                else:
                    ui.notify("Built-in presets cannot be deleted.", type="warning")
                preset_sel.options = _preset_options()
                _sync_style_controls()
                push_studio_state()

            def _st_apply_preset(e):
                SubtitleStyleManager(ctrl.project.studio).set_active(e.value or "")
                preset_name.value = mgr_active_name() if False else (SubtitleStyleManager(ctrl.project.studio).active().name)
                _sync_style_controls()
                push_studio_state()

            ui.button("Duplicate", icon="content_copy", on_click=_st_duplicate).props("outline color=cyan dense size=sm")
            ui.button("Rename", icon="edit", on_click=_st_rename).props("outline color=grey dense size=sm")
            ui.button("Delete", icon="delete", on_click=_st_delete).props("outline color=red dense size=sm")

        preset_sel.on_value_change(lambda e: _st_apply_preset(e))

        def mgr_active_name():
            return SubtitleStyleManager(ctrl.project.studio).active().name

        font_sel = ui.select(options=FONT_CHOICES, label="Font Family", with_input=True).props("dark outlined dense").classes("w-full")
        size_num = ui.number(label="Font Size (px @1080p)", min=8, max=220, step=1).props("dark outlined dense").classes("w-full")
        with ui.row().classes("w-full gap-2 flex-wrap"):
            bold_sw = ui.switch("B", value=False).props("dense color=cyan").tooltip("Bold")
            italic_sw = ui.switch("I", value=False).props("dense color=cyan").tooltip("Italic")
            underline_sw = ui.switch("U", value=False).props("dense color=cyan").tooltip("Underline")
            karaoke_sw = ui.switch("Karaoke", value=False).props("dense color=amber").tooltip("Progressive word highlight")
        text_color = ui.color_input(label="Text Color", value="#FFFFFF").props("dark outlined dense").classes("w-full")
        text_op = ui.slider(min=0.1, max=1.0, step=0.05, value=1.0).props("color=cyan dense").classes("w-full")
        outline_color = ui.color_input(label="Outline Color", value="#000000").props("dark outlined dense").classes("w-full")
        outline_th = ui.slider(min=0.0, max=10.0, step=0.5, value=2.0).props("color=cyan dense").classes("w-full")
        shadow_col = ui.color_input(label="Shadow Color", value="#000000").props("dark outlined dense").classes("w-full")
        shadow_st = ui.slider(min=0.0, max=10.0, step=0.5, value=1.5).props("color=cyan dense").classes("w-full")
        back_color = ui.color_input(label="Box Color", value="#000000").props("dark outlined dense").classes("w-full")
        back_op = ui.slider(min=0.0, max=1.0, step=0.05, value=0.0).props("color=cyan dense").classes("w-full")
        border_sel = ui.select({1: "Outline + Shadow", 3: "Opaque Box"}, label="Border Style").props("dark outlined dense").classes("w-full")
        with ui.row().classes("w-full gap-2"):
            char_sp = ui.number(label="Char Spacing", min=0, max=30, step=0.5).props("dark outlined dense").classes("flex-1")
            line_sp = ui.number(label="Line Spacing", min=0.8, max=3.0, step=0.05).props("dark outlined dense").classes("flex-1")
        with ui.row().classes("w-full gap-2"):
            align_sel = ui.select({"left": "Left", "center": "Center", "right": "Right"}, label="Align H").props("dark outlined dense").classes("flex-1")
            pos_sel = ui.select({"bottom": "Bottom", "middle": "Middle", "top": "Top"}, label="Pos V").props("dark outlined dense").classes("flex-1")
        ui.label("Margin V (%)").classes("text-[10px] text-gray-400")
        margin_v = ui.slider(min=0.0, max=30.0, step=1.0, value=5.0).props("color=cyan dense").classes("w-full")
        ui.label("Margin H (%)").classes("text-[10px] text-gray-400")
        margin_h = ui.slider(min=0.0, max=30.0, step=1.0, value=5.0).props("color=cyan dense").classes("w-full")
        with ui.row().classes("w-full gap-2"):
            max_lines_sel = ui.select({0: "Unlimited", 1: "1 line", 2: "2 lines", 3: "3 lines"}, label="Max Lines").props("dark outlined dense").classes("flex-1")
            max_chars = ui.number(label="Max Chars/Line", min=8, max=120, step=1).props("dark outlined dense").classes("flex-1")
        autowrap_sw = ui.switch("Auto Wrap", value=True).props("dense color=cyan")
        ui.label("Edits apply to the preview instantly and are burned into exports.").classes(
            "text-[10px] text-gray-400"
        )

    # ---------------- Mask & Blur tab ----------------
    with studio_mask_box:
        ui.label(
            "Hide original embedded subtitles: drag boxes in the preview (this tab active), resize with corner handles."
        ).classes("text-[10px] text-gray-400")

        mask_box = ui.column().classes("w-full gap-1")

        def _render_masks_ui() -> None:
            mask_box.clear()
            if not ctrl.project:
                return
            with mask_box:
                with ui.row().classes("w-full justify-end"):
                    def _st_add_mask():
                        from core.video_edit import MaskRegion
                        m = MaskRegion(
                            id=uuid.uuid4().hex[:8], label=f"Mask {len(ctrl.project.masks) + 1}",
                            kind="gaussian", x=0.15, y=0.80, w=0.70, h=0.14, strength=14,
                        )
                        ctrl.push_undo()
                        ctrl.project.masks.append(m.to_dict())
                        save_project(ctrl.project)
                        _render_masks_ui()
                        push_studio_state()
                        ui.notify("Mask added - drag it in the preview.", type="positive")

                    ui.button("Add Mask", icon="add_box", on_click=_st_add_mask).props(
                        "color=cyan text-color=black dense"
                    )
                if not ctrl.project.masks:
                    ui.label("No masks yet. Add one and drag it over the original subtitle.").classes(
                        "text-xs text-gray-500 py-2"
                    )
                for m in ctrl.project.masks:
                    mid = m["id"]
                    with ui.card().classes("w-full bg-[#1D1D21] border border-[#2A2A30] p-2 gap-1"):
                        m_label = ui.input(label="Label", value=m.get("label", "")).props("dark outlined dense").classes("w-full")
                        m_kind = ui.select(
                            {"gaussian": "Gaussian Blur", "mosaic": "Mosaic", "solid": "Solid Color"},
                            value=m.get("kind", "gaussian"), label="Type",
                        ).props("dark outlined dense").classes("w-full")
                        m_en = ui.switch("Enabled", value=m.get("enabled", True)).props("color=positive dense")
                        ui.label("Strength (blur px / mosaic block)").classes("text-[10px] text-gray-400")
                        m_str = ui.slider(min=2, max=60, step=1, value=m.get("strength", 12)).props("color=cyan dense").classes("w-full")
                        with ui.row().classes("w-full gap-1"):
                            m_start = ui.number(label="Start s", value=m.get("start", -1), step=0.1).props("dark outlined dense").classes("flex-1")
                            m_end = ui.number(label="End s", value=m.get("end", -1), step=0.1).props("dark outlined dense").classes("flex-1")

                        def _mask_upd(key, val, mid=mid):
                            for mm in ctrl.project.masks:
                                if mm["id"] == mid:
                                    mm[key] = val
                            save_project(ctrl.project)
                            push_studio_state()

                        m_label.on_value_change(lambda e, mid=mid: _mask_upd("label", e.value))
                        m_kind.on_value_change(lambda e, mid=mid: _mask_upd("kind", e.value))
                        m_en.on_value_change(lambda e, mid=mid: _mask_upd("enabled", bool(e.value)))
                        m_str.on_value_change(lambda e, mid=mid: _mask_upd("strength", float(e.value)))
                        m_start.on_value_change(lambda e, mid=mid: _mask_upd("start", float(e.value)))
                        m_end.on_value_change(lambda e, mid=mid: _mask_upd("end", float(e.value)))

                        def _st_del_mask(mid=mid):
                            ctrl.push_undo()
                            ctrl.project.masks = [mm for mm in ctrl.project.masks if mm["id"] != mid]
                            save_project(ctrl.project)
                            _render_masks_ui()
                            push_studio_state()

                        ui.button("Remove", icon="delete", on_click=_st_del_mask).props("flat dense color=red size=sm")

        _render_masks_ui()

    # ---------------- Transform tab ----------------
    with studio_xf_box:
        with ui.row().classes("w-full gap-2 flex-wrap"):
            flip_h_sw = ui.switch("Flip H").props("dense color=cyan")
            flip_v_sw = ui.switch("Flip V").props("dense color=cyan")

            def _st_rot(delta):
                tf = ctrl.project.transform if ctrl.project else {}
                tf["quarter_turns"] = ((tf.get("quarter_turns", 0)) + delta) % 4
                _st_save()

            ui.button("90° CW", on_click=lambda: _st_rot(1)).props("outline color=cyan dense size=sm")
            ui.button("90° CCW", on_click=lambda: _st_rot(-1)).props("outline color=cyan dense size=sm")
            ui.button("180°", on_click=lambda: _st_rot(2)).props("outline color=cyan dense size=sm")
        rot_num = ui.number(label="Custom Angle (°)", min=-180, max=180, step=1).props("dark outlined dense").classes("w-full")
        ui.label("Crop (relative to frame)").classes("text-[10px] text-gray-400")
        crop_x = ui.slider(min=0.0, max=0.9, step=0.01, value=0.0).props("color=cyan dense").classes("w-full")
        ui.label("Crop X").classes("text-[10px] text-gray-400")
        crop_y = ui.slider(min=0.0, max=0.9, step=0.01, value=0.0).props("color=cyan dense").classes("w-full")
        ui.label("Crop Y").classes("text-[10px] text-gray-400")
        crop_w = ui.slider(min=0.1, max=1.0, step=0.01, value=1.0).props("color=cyan dense").classes("w-full")
        ui.label("Crop Width").classes("text-[10px] text-gray-400")
        crop_h = ui.slider(min=0.1, max=1.0, step=0.01, value=1.0).props("color=cyan dense").classes("w-full")
        ui.label("Crop Height").classes("text-[10px] text-gray-400")
        zoom_sl = ui.slider(min=1.0, max=3.0, step=0.05, value=1.0).props("color=cyan dense").classes("w-full")
        ui.label("Zoom (1 = fit)").classes("text-[10px] text-gray-400")
        posx_sl = ui.slider(min=-50, max=50, step=1, value=0).props("color=cyan dense").classes("w-full")
        ui.label("Pan X %").classes("text-[10px] text-gray-400")
        posy_sl = ui.slider(min=-50, max=50, step=1, value=0).props("color=cyan dense").classes("w-full")
        ui.label("Pan Y %").classes("text-[10px] text-gray-400")

        def _st_reset_transform():
            if not ctrl.project:
                return
            ctrl.project.transform = {
                "flip_h": False, "flip_v": False, "quarter_turns": 0, "rotate_deg": 0.0,
                "crop_x": 0.0, "crop_y": 0.0, "crop_w": 1.0, "crop_h": 1.0,
                "zoom": 1.0, "pos_x": 0.0, "pos_y": 0.0, "aspect": "original",
            }
            save_project(ctrl.project)
            _sync_transform_controls()
            push_studio_state()
            ui.notify("Transform reset.", type="positive")

        ui.button("Reset Transform", icon="restart_alt", on_click=_st_reset_transform).props(
            "outline color=grey dense size=sm"
        )

    # ---------------- Export tab ----------------
    with studio_exp_box:
        res_sel = ui.select(
            {**{k: k.replace("x", " × ") if k != "original" else "Original Resolution" for k in RESOLUTION_PRESETS}, "custom": "Custom"},
            label="Resolution",
        ).props("dark outlined dense").classes("w-full")
        with ui.row().classes("w-full gap-1"):
            custom_w = ui.number(label="W", min=16, max=7680, step=2).props("dark outlined dense").classes("flex-1")
            custom_h = ui.number(label="H", min=16, max=4320, step=2).props("dark outlined dense").classes("flex-1")
        aspect_sel = ui.select(
            {**{k: k if k != "original" else "Original Aspect" for k in ASPECT_PRESETS}, "custom": "Custom (W/H)"},
            label="Aspect Ratio",
        ).props("dark outlined dense").classes("w-full")
        container_sel = ui.select({"mp4": "MP4", "mkv": "MKV", "mov": "MOV", "webm": "WebM"}, label="Format").props("dark outlined dense").classes("w-full")
        vcodec_sel = ui.select(options={}, label="Video Codec").props("dark outlined dense").classes("w-full")
        acodec_sel = ui.select(options={}, label="Audio Codec").props("dark outlined dense").classes("w-full")
        fps_sel = ui.select({0: "Original FPS", 24: "24", 25: "25", 30: "30", 50: "50", 60: "60"}, label="FPS").props("dark outlined dense").classes("w-full")
        quality_sel = ui.select({q: q for q in QUALITY_PRESETS}, label="Quality Preset").props("dark outlined dense").classes("w-full")
        with ui.row().classes("w-full gap-1"):
            vbr = ui.number(label="V kbps (0=auto)", min=0, max=100000, step=100).props("dark outlined dense").classes("flex-1")
            abr = ui.number(label="A kbps", min=32, max=512, step=32).props("dark outlined dense").classes("flex-1")
        hw_sw = ui.switch("Hardware Accel (NVENC)", value=False).props("dense color=cyan")
        audio_mode_sel = ui.select(
            {"dubbed_mix": "Dub + Music", "dub_only": "Dub Voice Only", "original": "Original Audio"},
            label="Audio Track",
        ).props("dark outlined dense").classes("w-full")
        exp_burn = ui.switch("Burn-in Khmer Subtitles").props("dense color=cyan")
        exp_srt = ui.switch("Export SRT too").props("dense color=cyan")
        est_lbl = ui.label("Estimated size: -").classes("text-xs font-mono text-amber-400")

        def _st_export_now():
            if not ctrl.project:
                ui.notify("Import a video first.", type="warning")
                return
            proj = ctrl.project
            ctrl.run_background(
                "Studio Export",
                lambda cb: export_project_mp4(proj, progress_cb=cb, cancel_event=ctrl.cancel_event),
                on_done=lambda: ui.notify("Studio export finished.", type="positive"),
            )

        ui.button("Export Now", icon="movie", on_click=_st_export_now).props("color=positive dense size=sm")
        ui.label("Renders all studio edits (masks, transform, subtitle style).").classes("text-[10px] text-gray-400")

    # ---------------- Studio wiring (controls <-> project <-> preview) ----------------
    _style_ctrl_refs = {
        "font_family": font_sel, "font_size": size_num, "bold": bold_sw, "italic": italic_sw,
        "underline": underline_sw, "karaoke": karaoke_sw, "text_color": text_color,
        "text_opacity": text_op, "outline_color": outline_color, "outline_thickness": outline_th,
        "shadow_color": shadow_col, "shadow_strength": shadow_st, "back_color": back_color,
        "back_opacity": back_op, "border_style": border_sel, "char_spacing": char_sp,
        "line_spacing": line_sp, "align_h": align_sel, "position_v": pos_sel,
        "margin_v": margin_v, "margin_h": margin_h, "max_lines": max_lines_sel,
        "max_chars_per_line": max_chars, "auto_wrap": autowrap_sw,
    }

    def _tf_set(key: str, val) -> None:
        if not ctrl.project:
            return
        ctrl.project.transform[key] = val
        save_project(ctrl.project)
        push_studio_state()

    def _sync_style_controls() -> None:
        if not ctrl.project:
            return
        mgr = SubtitleStyleManager(ctrl.project.studio)
        active = mgr.active()
        for key, ctrl_ref in _style_ctrl_refs.items():
            try:
                ctrl_ref.value = getattr(active, key)
            except Exception:
                pass

    def _sync_transform_controls() -> None:
        tf = ctrl.project.transform if ctrl.project else {}
        flip_h_sw.value = bool(tf.get("flip_h", False))
        flip_v_sw.value = bool(tf.get("flip_v", False))
        rot_num.value = float(tf.get("rotate_deg", 0.0))
        crop_x.value = float(tf.get("crop_x", 0.0))
        crop_y.value = float(tf.get("crop_y", 0.0))
        crop_w.value = float(tf.get("crop_w", 1.0))
        crop_h.value = float(tf.get("crop_h", 1.0))
        zoom_sl.value = float(tf.get("zoom", 1.0))
        posx_sl.value = float(tf.get("pos_x", 0.0))
        posy_sl.value = float(tf.get("pos_y", 0.0))

    def _sync_export_controls() -> None:
        ec = ctrl.project.export_cfg if ctrl.project else {}
        res_sel.value = ec.get("resolution", "original")
        custom_w.value = int(ec.get("custom_w", 1920))
        custom_h.value = int(ec.get("custom_h", 1080))
        aspect_sel.value = ec.get("aspect", "original")
        container_sel.value = ec.get("container", "mp4")
        vcodec_sel.options = {k: k for k in VCODEC_CHOICES if ec.get("container", "mp4") in VCODEC_CHOICES[k]}
        vcodec_sel.value = ec.get("vcodec", "libx264")
        acodec_sel.options = {k: k for k in ACODEC_BY_CONTAINER.get(ec.get("container", "mp4"), ["copy"])}
        acodec_sel.value = ec.get("acodec", "copy")
        fps_sel.value = int(ec.get("fps", 0))
        quality_sel.value = ec.get("quality", "medium")
        vbr.value = int(ec.get("v_bitrate_kbps", 0))
        abr.value = int(ec.get("a_bitrate_kbps", 192))
        hw_sw.value = bool(ec.get("hw_accel", False))
        audio_mode_sel.value = ec.get("audio_mode", "dubbed_mix")
        if ctrl.project:
            exp_burn.value = ctrl.project.burn_subtitles
            exp_srt.value = bool(ec.get("export_srt", True))

    def _update_export_estimate() -> None:
        if not ctrl.project:
            return
        from core.video_edit import ExportSettings as _ES
        ec = _ES.from_dict(ctrl.project.export_cfg)
        base_w, base_h = 1920, 1080
        try:
            media = probe_media_info(ctrl.project.video_path)
            base_w = int(media.get("width") or 1920)
            base_h = int(media.get("height") or 1080)
        except Exception:
            pass
        mb = ec.estimate_size_mb(float(ctrl.project.duration or 0), base_w, base_h)
        w, h = ec.resolved_resolution(base_w, base_h)
        est_lbl.text = f"Est: {mb:.0f} MB • {w}×{h} • {ec.effective_vcodec()}"

    def _set_export(key: str, val) -> None:
        if not ctrl.project:
            return
        ctrl.project.export_cfg[key] = val
        if key == "container":
            vcodec_sel.options = {k: k for k in VCODEC_CHOICES if val in VCODEC_CHOICES[k]}
            if ctrl.project.export_cfg.get("vcodec") not in vcodec_sel.options:
                ctrl.project.export_cfg["vcodec"] = "libx264"
                vcodec_sel.value = "libx264"
            opts = ACODEC_BY_CONTAINER.get(val, ["copy"])
            acodec_sel.options = {k: k for k in opts}
            if ctrl.project.export_cfg.get("acodec") not in opts:
                ctrl.project.export_cfg["acodec"] = opts[0]
                acodec_sel.value = opts[0]
        if key == "resolution":
            custom_w.visible = custom_h.visible = val == "custom"
        save_project(ctrl.project)
        _update_export_estimate()

    def _st_bind_all() -> None:
        preset_sel.on_value_change(lambda e: (
            SubtitleStyleManager(ctrl.project.studio).set_active(e.value or ""),
            setattr(preset_name, "value", SubtitleStyleManager(ctrl.project.studio).active().name),
            _sync_style_controls(),
            push_studio_state(),
        ))
        for key, ctrl_ref in _style_ctrl_refs.items():
            kind = type(ctrl_ref).__name__
            if kind == "Slider":
                ctrl_ref.on_value_change(lambda e, k=key: _set_style(k, float(e.value)))
            elif kind == "Number":
                ctrl_ref.on_value_change(lambda e, k=key: _set_style(k, int(e.value) if e.value is not None else None))
            elif kind == "Switch":
                ctrl_ref.on_value_change(lambda e, k=key: _set_style(k, bool(e.value)))
            else:  # select / color_input
                ctrl_ref.on_value_change(lambda e, k=key: _set_style(k, e.value))
        flip_h_sw.on_value_change(lambda e: _tf_set("flip_h", bool(e.value)))
        flip_v_sw.on_value_change(lambda e: _tf_set("flip_v", bool(e.value)))
        rot_num.on_value_change(lambda e: _tf_set("rotate_deg", float(e.value or 0)))
        crop_x.on_value_change(lambda e: _tf_set("crop_x", float(e.value)))
        crop_y.on_value_change(lambda e: _tf_set("crop_y", float(e.value)))
        crop_w.on_value_change(lambda e: _tf_set("crop_w", float(e.value)))
        crop_h.on_value_change(lambda e: _tf_set("crop_h", float(e.value)))
        zoom_sl.on_value_change(lambda e: _tf_set("zoom", float(e.value)))
        posx_sl.on_value_change(lambda e: _tf_set("pos_x", float(e.value)))
        posy_sl.on_value_change(lambda e: _tf_set("pos_y", float(e.value)))
        res_sel.on_value_change(lambda e: _set_export("resolution", e.value))
        custom_w.on_value_change(lambda e: _set_export("custom_w", int(e.value or 1920)))
        custom_h.on_value_change(lambda e: _set_export("custom_h", int(e.value or 1080)))
        aspect_sel.on_value_change(lambda e: _set_export("aspect", e.value))
        container_sel.on_value_change(lambda e: _set_export("container", e.value))
        vcodec_sel.on_value_change(lambda e: _set_export("vcodec", e.value))
        acodec_sel.on_value_change(lambda e: _set_export("acodec", e.value))
        fps_sel.on_value_change(lambda e: _set_export("fps", int(e.value or 0)))
        quality_sel.on_value_change(lambda e: _set_export("quality", e.value))
        vbr.on_value_change(lambda e: _set_export("v_bitrate_kbps", int(e.value or 0)))
        abr.on_value_change(lambda e: _set_export("a_bitrate_kbps", int(e.value or 192)))
        hw_sw.on_value_change(lambda e: _set_export("hw_accel", bool(e.value)))
        audio_mode_sel.on_value_change(lambda e: _set_export("audio_mode", e.value))
        exp_burn.on_value_change(
            lambda e: (
                setattr(ctrl.project, "burn_subtitles", bool(e.value)) if ctrl.project else None,
                save_project(ctrl.project) if ctrl.project else None,
            )
        )
        exp_srt.on_value_change(lambda e: _set_export("export_srt", bool(e.value)))
        left_tool_tabs.on("update:model-value", _on_left_tool_tab)

    _st_bind_all()

    def render_script_bin() -> None:
        script_list_box.clear()
        filtered = ctrl.filtered_segments()
        total_pages = ctrl.total_pages()
        ctrl.current_page = max(1, min(total_pages, ctrl.current_page))
        start_i = (ctrl.current_page - 1) * PAGE_SIZE
        page_items = filtered[start_i : start_i + PAGE_SIZE]
        page_info_lbl.text = f"Page {ctrl.current_page} / {total_pages} ({len(filtered)} lines)"

        with script_list_box:
            if not ctrl.project:
                ui.label("Import a video or open a recent project.").classes("text-xs text-gray-500 py-8 text-center w-full")
                return
            if not page_items:
                ui.label("No segments match filter. Run Transcribe or + Import SRT.").classes("text-xs text-gray-500 py-8 text-center w-full")
                return

            for seg in page_items:
                selected = seg.id == ctrl.selected_seg_id
                border_cls = "border-[#00E5FF]" if selected else "border-[#2A2A30]"

                def _select_seg(s=seg):
                    ctrl.selected_seg_id = s.id
                    ctrl.playhead_sec = s.start
                    ui.run_javascript(f"window.DubStudioNLE.seekVideo({s.start});")
                    render_script_bin()
                    render_inspector()
                    sync_timeline_js()

                with ui.card().classes(
                    f"w-full bg-[#1D1D21] border {border_cls} p-2 cursor-pointer gap-1"
                ).on("click", _select_seg):
                    with ui.row().classes("w-full items-center justify-between"):
                        with ui.row().classes("items-center gap-1.5"):
                            ui.badge(f"#{seg.id}", color="dark").classes("text-[10px] font-mono")
                            ui.label(
                                f"{format_timestamp_short(seg.start)} → {format_timestamp_short(seg.end)}"
                            ).classes("text-[11px] font-mono text-gray-400")

                            def _toggle_gender(s=seg):
                                s.gender = "F" if s.gender == "M" else "M"
                                s.voice = ctrl.settings.female_voice if s.gender == "F" else ctrl.settings.male_voice
                                save_project(ctrl.project)
                                render_script_bin()
                                render_inspector()
                                sync_timeline_js()

                            g_color = "pink" if seg.gender == "F" else "blue"
                            ui.badge(seg.gender, color=g_color).classes("text-[10px] cursor-pointer").on("click.stop", _toggle_gender)

                            if seg.has_duration_overflow:
                                over = seg.tts_duration - seg.slot_duration
                                ui.badge(f"Overflow +{over:.1f}s", color="negative").classes("text-[10px]")

                        def _delete_seg(sid=seg.id):
                            ctrl.project.segments = [x for x in ctrl.project.segments if x.id != sid]
                            save_project(ctrl.project)
                            if ctrl.selected_seg_id == sid:
                                ctrl.selected_seg_id = ctrl.project.segments[0].id if ctrl.project.segments else None
                            render_script_bin()
                            render_inspector()
                            sync_timeline_js()

                        ui.button(icon="delete", on_click=_delete_seg).props("flat round dense color=grey size=xs").on("click.stop", lambda: None)

                    if seg.source_text:
                        ui.label(seg.source_text).classes("text-xs text-gray-300 leading-snug")
                    ui.label(seg.khmer_text or "(untranslated)").classes(
                        "khmer-font text-xs text-[#00E5FF] leading-snug" if seg.khmer_text else "text-xs text-gray-500 italic"
                    )

    def render_inspector() -> None:
        inspector_box.clear()
        seg = ctrl.selected_segment()
        with inspector_box:
            if not ctrl.project or not seg:
                ui.label("Select a segment in the Script Bin or Timeline to inspect/edit.").classes("text-xs text-gray-500 py-4")
                return

            with ui.card().classes("w-full bg-[#1D1D21] border border-[#2A2A30] p-2.5 gap-2"):
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label(f"Segment #{seg.id}").classes("text-xs font-bold text-white")
                    tts_info = f"Slot: {seg.slot_duration:.2f}s | TTS: {seg.tts_duration:.2f}s" if seg.tts_duration > 0 else f"Slot: {seg.slot_duration:.2f}s"
                    ui.label(tts_info).classes("text-[11px] font-mono text-amber-400" if seg.has_duration_overflow else "text-[11px] font-mono text-gray-400")

                kh_area = ui.textarea(label="Khmer Dub Text", value=seg.khmer_text).props("dark outlined dense rows=2").classes("w-full khmer-font")
                with ui.row().classes("w-full gap-2"):
                    start_num = ui.number(label="Start (s)", value=round(seg.start, 2), step=0.1, min=0).props("dark outlined dense").classes("flex-1")
                    end_num = ui.number(label="End (s)", value=round(seg.end, 2), step=0.1, min=0.1).props("dark outlined dense").classes("flex-1")

                voice_sel = ui.select(
                    options=VOICE_LABELS,
                    value=seg.voice if seg.voice in VOICE_LABELS else KHMER_VOICES["M"],
                    label="Khmer Voice",
                ).props("dark outlined dense").classes("w-full")

                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("Speech Speed").classes("text-xs text-gray-300")
                    spd_lbl = ui.label(f"{seg.speed_pct:+d}%").classes("text-xs font-mono text-[#00E5FF]")
                spd_slider = ui.slider(min=-25, max=35, step=5, value=seg.speed_pct).props("color=cyan dense")
                spd_slider.on(
                    "update:model-value",
                    lambda e: setattr(
                        spd_lbl,
                        "text",
                        f"{int(e.args if not isinstance(e.args, (list, tuple)) else e.args[0]):+d}%",
                    ),
                )

                def _apply_seg_edits():
                    ctrl.push_undo()
                    seg.khmer_text = (kh_area.value or "").strip()
                    seg.start = max(0.0, float(start_num.value or 0.0))
                    seg.end = max(seg.start + 0.1, float(end_num.value or (seg.start + 1.0)))
                    seg.voice = voice_sel.value or KHMER_VOICES["M"]
                    seg.gender = "F" if seg.voice == KHMER_VOICES["F"] else "M"
                    seg.speed_pct = int(spd_slider.value or 0)
                    save_project(ctrl.project)

                async def _regen_and_preview():
                    _apply_seg_edits()
                    if not seg.khmer_text:
                        ui.notify("Enter Khmer text before regenerating.", type="warning")
                        return
                    try:
                        out_mp3 = await run.io_bound(synthesize_single_segment, ctrl.project, seg, ctrl.settings, True)
                        render_script_bin()
                        render_inspector()
                        sync_timeline_js()
                        audio_url = f"/api/audio/{ctrl.project.project_id}/{out_mp3.name}?v={int(time.time() * 1000)}"
                        ui.run_javascript(
                            f"const a=document.getElementById('nle-clip-preview'); if(a){{ a.src='{audio_url}'; a.play(); }}"
                        )
                        ui.notify(f"Regenerated #{seg.id} ({seg.tts_duration:.2f}s)", type="positive")
                    except Exception as exc:
                        ui.notify(f"TTS preview failed: {exc}", type="negative")

                with ui.row().classes("w-full gap-2"):
                    ui.button("Apply", on_click=lambda: (_apply_seg_edits(), render_script_bin(), sync_timeline_js())).props("outline color=grey dense size=sm")
                    ui.button("Regenerate & Preview Clip", icon="play_circle", on_click=_regen_and_preview).props("color=cyan text-color=black dense size=sm").classes("flex-1")

                # Collapsed/disabled VoxCPM 2 section
                with ui.expansion("VoxCPM 2 Cloning & Emotion Tag (Coming Soon)", icon="auto_fix_high").classes("w-full bg-[#161618] border border-[#2A2A30] rounded text-xs"):
                    with ui.column().classes("p-2 gap-1.5 opacity-60"):
                        ui.switch("Clone Video Speaker (voxcpm2)", value=seg.voxcpm_clone_speaker).props("disable dense")
                        ui.input(label="Emotion / Style Tag", value=seg.voxcpm_emotion_tag, placeholder="[dramatic, whisper]").props("dark outlined dense disable")
                        ui.select(
                            options=[p["title"] for p in VOXCPM2_GENRE_PRESETS],
                            value=VOXCPM2_GENRE_PRESETS[0]["title"],
                            label="Narrator Preset (Coming Soon)",
                        ).props("dark outlined dense disable")

    def render_video_monitor() -> None:
        if not ctrl.project:
            video_html.content = '<div class="text-xs text-gray-500">Import a video to preview</div>'
            subtitle_overlay.visible = False
            project_badge.text = "No Video Loaded"
            return

        project_badge.text = f"{ctrl.project.video_name} ({len(ctrl.project.segments)} lines)"
        v_url = f"/api/video/{ctrl.project.project_id}?v={int(ctrl.project.created_at)}"
        dub_audio_tag = ""
        muted_attr = ""
        if ctrl.audio_preview_mode == "dubbed" and (ctrl.project.project_dir / "dubbed_mix.wav").is_file():
            d_url = f"/api/audio/{ctrl.project.project_id}/dubbed_mix.wav?v={int(time.time())}"
            dub_audio_tag = f'<audio id="nle-dub-audio" src="{d_url}" preload="auto"></audio>'
            muted_attr = "muted"

        video_html.content = f"""
        <div id="nle-video-stage" style="position:relative; width:100%; height:100%; min-height:220px; background:#000; overflow:hidden; border-radius:6px; display:flex; align-items:center; justify-content:center;">
          <video id="nle-video" src="{v_url}" {muted_attr} playsinline style="max-width:100%; max-height:100%; width:auto; height:auto; display:block;" oncontextmenu="return false;"></video>
          <div id="nle-mask-layer" style="position:absolute; left:0; top:0; width:100%; height:100%; pointer-events:{'auto' if ctrl.studio_editing else 'none'}; z-index:30;"></div>
          <div id="nle-sub-layer" style="position:absolute; left:0; top:0; width:100%; height:100%; pointer-events:none; z-index:35;"></div>
          <div id="nle-vctrl" style="position:absolute; left:0; right:0; bottom:0; z-index:50; padding:4px 10px 6px 10px; background:linear-gradient(180deg, rgba(0,0,0,0) 0%, rgba(0,0,0,0.72) 45%); pointer-events:auto;">
            <div id="nle-seek-track" style="position:relative; height:5px; border-radius:3px; background:rgba(255,255,255,0.25); cursor:pointer; margin-bottom:4px;">
              <div id="nle-seek-fill" style="position:absolute; left:0; top:0; bottom:0; width:0%; background:#00E5FF; border-radius:3px;"></div>
            </div>
            <div style="display:flex; align-items:center; gap:8px;">
              <button id="nle-vc-play" style="background:transparent; border:none; color:#fff; cursor:pointer; display:flex; align-items:center; padding:0;">
                <i class="material-icons" style="font-size:20px;">play_arrow</i>
              </button>
              <span id="nle-vc-time" style="font:10px ui-monospace,monospace; color:#E5E7EB;">00:00.0 / 00:00.0</span>
              <span style="flex:1;"></span>
              <i id="nle-vc-vol-icon" class="material-icons" style="font-size:18px; color:#fff; cursor:pointer;">volume_up</i>
              <input id="nle-vc-vol" type="range" min="0" max="100" value="100" style="width:64px; accent-color:#00E5FF; cursor:pointer;">
              <i id="nle-vc-fs" class="material-icons" style="font-size:18px; color:#fff; cursor:pointer;">fullscreen</i>
            </div>
          </div>
        </div>
        {dub_audio_tag}
        """
        push_studio_state()
        ui.timer(
            0.15,
            lambda: ui.run_javascript(
                """
                const vid = document.getElementById('nle-video');
                const dub = document.getElementById('nle-dub-audio');
                if (vid && !vid.dataset.bound) {
                  vid.dataset.bound = '1';
                  if (window.DubStudioStudio) window.DubStudioStudio.bind();
                  // ---- custom monitor control bar ----
                  var stage = document.getElementById('nle-video-stage');
                  var fill = document.getElementById('nle-seek-fill');
                  var track = document.getElementById('nle-seek-track');
                  var vcPlay = document.getElementById('nle-vc-play');
                  var vcTime = document.getElementById('nle-vc-time');
                  var vcVol = document.getElementById('nle-vc-vol');
                  var vcVolIcon = document.getElementById('nle-vc-vol-icon');
                  var vcFs = document.getElementById('nle-vc-fs');
                  var dubEl = document.getElementById('nle-dub-audio');
                  function vcFmt(t){ var m=Math.floor(t/60), s=Math.floor(t%60), d=Math.floor((t%1)*10); return String(m).padStart(2,'0')+':'+String(s).padStart(2,'0')+'.'+d; }
                  function vcUpd(){
                    if (vid.duration) { fill.style.width = (vid.currentTime/vid.duration*100)+'%'; }
                    vcTime.textContent = vcFmt(vid.currentTime)+' / '+vcFmt(vid.duration||0);
                    var ic = vcPlay.querySelector('i'); if (ic) ic.textContent = vid.paused ? 'play_arrow' : 'pause';
                  }
                  vid.addEventListener('timeupdate', vcUpd);
                  vid.addEventListener('seeked', vcUpd);
                  vid.addEventListener('play', vcUpd);
                  vid.addEventListener('pause', vcUpd);
                  vid.addEventListener('contextmenu', function(e){ e.preventDefault(); });
                  vcUpd();
                  if (vcPlay) vcPlay.addEventListener('click', function(){ if (vid.paused) vid.play(); else vid.pause(); });
                  if (track) {
                    var seeking = false;
                    var seekTo = function(e){ if (!vid.duration) return; var r = track.getBoundingClientRect(); var f = Math.max(0, Math.min(1, (e.clientX - r.left)/r.width)); window.DubStudioNLE.seekVideo(f * vid.duration); };
                    track.addEventListener('pointerdown', function(e){ seeking = true; seekTo(e); });
                    window.addEventListener('pointermove', function(e){ if (seeking) seekTo(e); });
                    window.addEventListener('pointerup', function(){ seeking = false; });
                  }
                  if (vcVol) vcVol.addEventListener('input', function(){
                    var val = (parseFloat(vcVol.value) || 0) / 100;
                    vid.volume = val; vid.muted = val === 0;
                    if (dubEl) { dubEl.volume = val; dubEl.muted = val === 0; }
                    if (vcVolIcon) vcVolIcon.textContent = val === 0 ? 'volume_off' : 'volume_up';
                  });
                  if (vcVolIcon) vcVolIcon.addEventListener('click', function(){
                    var muted = vid.muted;
                    vid.muted = !muted; if (dubEl) dubEl.muted = !muted;
                    vcVolIcon.textContent = (!muted) ? 'volume_off' : 'volume_up';
                  });
                  if (vcFs && stage) vcFs.addEventListener('click', function(){
                    if (document.fullscreenElement) { document.exitFullscreen(); }
                    else if (stage.requestFullscreen) { stage.requestFullscreen(); }
                  });
                  vid.addEventListener('timeupdate', () => {
                    window.DubStudioNLE.updatePlayhead(vid.currentTime);
                    window.emitEvent('nle-timeupdate', { time: vid.currentTime, duration: vid.duration || 0 });
                  });
                  vid.addEventListener('play', () => { if (dub) { dub.currentTime = vid.currentTime; dub.play().catch(()=>{}); } });
                  vid.addEventListener('pause', () => { if (dub) dub.pause(); });
                  vid.addEventListener('seeked', () => { if (dub) dub.currentTime = vid.currentTime; });
                }
                """
            ),
            once=True,
        )

    def sync_timeline_js(reinit_wavesurfers: bool = False) -> None:
        if not ctrl.project:
            return
        dur = float(ctrl.project.duration or 60.0)
        if ctrl.project.segments:
            dur = max(dur, max(s.end for s in ctrl.project.segments) + 2.0)

        clips_payload = [
            {
                "id": s.id,
                "start": round(s.start, 3),
                "end": round(s.end, 3),
                "gender": s.gender,
                "text": (s.khmer_text or s.source_text)[:36],
                "overflow": s.has_duration_overflow,
            }
            for s in ctrl.project.segments
        ]

        js_calls = [
            "window.DubStudioNLE.bindTimelineEvents();",
            f"window.DubStudioNLE.setTimelineData({json.dumps(clips_payload)}, {dur}, {ctrl.timeline_zoom_px_per_sec}, {json.dumps(ctrl.selected_seg_id)});",
        ]
        if reinit_wavesurfers:
            v_url = f"/api/audio/{ctrl.project.project_id}/vocals.wav" if ctrl.vocals_peaks else ""
            s_url = f"/api/audio/{ctrl.project.project_id}/no_vocals.wav" if ctrl.sfx_peaks else ""
            js_calls.append(
                f"window.DubStudioNLE.initWavesurfers({json.dumps(v_url)}, {json.dumps(ctrl.vocals_peaks)}, {json.dumps(s_url)}, {json.dumps(ctrl.sfx_peaks)}, {dur});"
            )
        ui.run_javascript("\n".join(js_calls))

    def push_studio_state(editing: Optional[bool] = None) -> None:
        """Push subtitle/mask/transform state to the real-time preview overlays."""
        if not ctrl.project:
            return
        style = SubtitleStyleManager(ctrl.project.studio).active()
        payload = {
            "studio": ctrl.project.studio,
            "style": style.to_dict(),
            "masks": ctrl.project.masks,
            "transform": ctrl.project.transform,
            "segments": [
                {"id": s.id, "start": s.start, "end": s.end, "khmer": s.khmer_text}
                for s in ctrl.project.segments
            ],
            "selected": ctrl.selected_seg_id,
            "editing": ctrl.studio_editing if editing is None else editing,
        }
        ui.run_javascript(f"window.DubStudioStudio && window.DubStudioStudio.apply({json.dumps(payload)});")

    ctrl.render_callbacks["render_all"] = lambda: (
        render_script_bin(),
        render_inspector(),
        render_video_monitor(),
        sync_timeline_js(reinit_wavesurfers=True),
        push_studio_state(),
    )

    def refresh_all_views() -> None:
        if ctrl.project:
            sfx_slider.value = ctrl.project.sfx_volume_db
            sfx_db_lbl.text = f"{ctrl.project.sfx_volume_db:+.1f} dB"
            duck_slider.value = ctrl.project.ducking_db
            duck_db_lbl.text = f"{ctrl.project.ducking_db:+.1f} dB"
            burn_switch.value = ctrl.project.burn_subtitles
            if ctrl.project.original_voice_mode:
                original_voice_sel.value = ctrl.project.original_voice_mode
                orig_voice_hint.text = (
                    "Original vocals mixed back, ducked under the dub."
                    if ctrl.project.original_voice_mode == "keep_ducked"
                    else "Professional dub: original voice fully removed."
                )
        render_script_bin()
        render_video_monitor()
        render_inspector()
        push_studio_state()
        ui.timer(0.2, lambda: sync_timeline_js(reinit_wavesurfers=True), once=True)

    # Custom DOM -> Python timeline events
    ui.on(
        "nle-timeupdate",
        lambda e: (
            setattr(ctrl, "playhead_sec", float(e.args.get("time", 0.0))),
            setattr(
                monitor_time_lbl,
                "text",
                f"{format_timestamp_short(ctrl.playhead_sec)} / {format_timestamp_short(float(e.args.get('duration') or (ctrl.project.duration if ctrl.project else 0.0)))}",
            ),
            setattr(subtitle_overlay, "text", ctrl.active_subtitle_at(ctrl.playhead_sec)),
            setattr(
                subtitle_overlay,
                "visible",
                bool(subtitle_overlay.text) and not (ctrl.project and ctrl.project.studio.get("enabled", True)),
            ),
        ),
    )

    def _on_clip_selected_js(e):
        sid = e.args.get("id")
        if sid is None or not ctrl.project:
            return
        ctrl.selected_seg_id = int(sid)
        ctrl.playhead_sec = float(e.args.get("seek", 0.0))
        ui.run_javascript(f"window.DubStudioNLE.seekVideo({ctrl.playhead_sec});")
        render_script_bin()
        render_inspector()
        push_studio_state()

    def _on_clip_moved_js(e):
        if not ctrl.project:
            return
        sid = int(e.args.get("id"))
        seg = ctrl.project.get_segment(sid)
        if not seg:
            return
        ctrl.push_undo()
        seg.start = max(0.0, float(e.args.get("start", seg.start)))
        seg.end = max(seg.start + 0.1, float(e.args.get("end", seg.end)))
        save_project(ctrl.project)
        render_script_bin()
        render_inspector()

    ui.on("nle-select-clip", _on_clip_selected_js)
    ui.on("nle-move-clip", _on_clip_moved_js)

    # ---------------- Subtitle/Video Studio events ----------------
    def _on_mask_changed_js(e):
        """Client finished dragging/resizing a mask - persist it (no push back)."""
        if not ctrl.project:
            return
        detail = e.args.get("mask") if isinstance(e.args, dict) else (e.args[0] if isinstance(e.args, list) else None)
        if not detail or not detail.get("id"):
            return
        for i, m in enumerate(ctrl.project.masks):
            if m.get("id") == detail["id"]:
                ctrl.project.masks[i] = dict(detail)
                save_project(ctrl.project)
                return
        ctrl.project.masks.append(dict(detail))
        save_project(ctrl.project)

    def _on_studio_undo(e):
        if ctrl.undo():
            ui.notify("Undo", type="info")
        else:
            ui.notify("Nothing to undo.", type="info")

    def _on_studio_redo(e):
        if ctrl.redo():
            ui.notify("Redo", type="info")
        else:
            ui.notify("Nothing to redo.", type="info")

    def _on_studio_split(e):
        if not ctrl.project or ctrl.selected_seg_id is None:
            ui.notify("Select a clip first.", type="warning")
            return
        seg = ctrl.project.get_segment(ctrl.selected_seg_id)
        t = ctrl.playhead_sec
        if not seg or not (seg.start + 0.2 < t < seg.end - 0.2):
            ui.notify("Put the playhead inside the selected clip to split.", type="warning")
            return
        ctrl.push_undo()
        frac = (t - seg.start) / max(0.01, seg.end - seg.start)
        words = (seg.khmer_text or "").split()
        cut = max(1, min(len(words) - 1, int(round(len(words) * frac)))) if len(words) > 1 else len(words)
        t1, t2 = " ".join(words[:cut]), " ".join(words[cut:])
        from config import Segment as SegCls
        new_seg = SegCls(
            id=ctrl.project.next_segment_id(),
            start=t, end=seg.end,
            source_text=seg.source_text,
            khmer_text=t2 or seg.khmer_text,
            gender=seg.gender, voice=seg.voice, speed_pct=seg.speed_pct,
        )
        seg.end = t
        seg.khmer_text = t1 or seg.khmer_text
        seg.tts_audio_path = ""
        seg.tts_duration = 0.0
        seg.tts_signature = ""
        new_seg.tts_audio_path = ""
        new_seg.tts_duration = 0.0
        ctrl.project.segments.append(new_seg)
        ctrl.project.segments.sort(key=lambda s: (s.start, s.id))
        save_project(ctrl.project)
        ctrl.render_callbacks.get("render_all", lambda: None)()
        ui.notify(f"Clip #{seg.id} split at {t:.2f}s.", type="positive")

    def _on_studio_merge(e):
        if not ctrl.project or ctrl.selected_seg_id is None:
            ui.notify("Select a clip first.", type="warning")
            return
        seg = ctrl.project.get_segment(ctrl.selected_seg_id)
        if not seg:
            return
        nxt = min(
            (s for s in ctrl.project.segments if s.id != seg.id and s.start >= seg.end - 0.05),
            key=lambda s: s.start,
            default=None,
        )
        if not nxt:
            ui.notify("No adjacent clip after this one to merge.", type="warning")
            return
        ctrl.push_undo()
        seg.end = max(seg.end, nxt.end)
        seg.khmer_text = ((seg.khmer_text or "") + " " + (nxt.khmer_text or "")).strip()
        if not seg.source_text and nxt.source_text:
            seg.source_text = nxt.source_text
        ctrl.project.segments = [s for s in ctrl.project.segments if s.id != nxt.id]
        ctrl.selected_seg_id = seg.id
        save_project(ctrl.project)
        ctrl.render_callbacks.get("render_all", lambda: None)()
        ui.notify(f"Merged #{seg.id} + #{nxt.id}.", type="positive")

    def _on_key_toggle_play(e):
        ui.run_javascript(
            "const v=document.getElementById('nle-video'); if(v){ if(v.paused){v.play();}else{v.pause();} }"
        )

    def _on_key_seek(e):
        detail = e.args if isinstance(e.args, dict) else {}
        delta = float(detail.get("delta", 0.1))
        ui.run_javascript(
            f"const v=document.getElementById('nle-video'); if(v) window.DubStudioNLE.seekVideo(Math.max(0, v.currentTime + ({delta})));"
        )

    ui.on("nle-mask-change", _on_mask_changed_js)
    ui.on("nle-undo", _on_studio_undo)
    ui.on("nle-redo", _on_studio_redo)
    ui.on("nle-split-clip", _on_studio_split)
    ui.on("nle-merge-selected", _on_studio_merge)
    ui.on("nle-key-toggle-play", _on_key_toggle_play)
    ui.on("nle-key-seek", _on_key_seek)

    # Periodic UI sync timer for background jobs & batch queue
    def _poll_background() -> None:
        if ctrl.task.dirty:
            ctrl.task.dirty = False
            status_label.text = ctrl.task.label
            status_bar.value = ctrl.task.progress
            if ctrl.task.error:
                ui.notify(ctrl.task.error, type="negative")
                ctrl.task.error = ""
            if ctrl.task.refresh_script:
                ctrl.task.refresh_script = False
                render_script_bin()
                render_inspector()
            if ctrl.task.refresh_timeline:
                ctrl.task.refresh_timeline = False
                sync_timeline_js(reinit_wavesurfers=True)
            if ctrl.task.refresh_models:
                ctrl.task.refresh_models = False
                _render_models_modal()

        if ctrl.batch_runner.is_running:
            _render_batch_table()

        _push_new_console_lines()

    ui.timer(0.25, _poll_background)

    if ctrl.project:
        refresh_all_views()


def _install_asyncio_noise_filter() -> None:
    """Hide the benign WinError 10054 traceback emitted by asyncio's Proactor transport.

    When a browser tab closes or drops its connection, asyncio's
    ``_ProactorBasePipeTransport._call_connection_lost`` calls ``sock.shutdown()`` on an
    already-reset socket. CPython logs that as "Exception in callback ..." even though it
    is harmless and unavoidable on Windows.
    """
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()

    def _handler(active_loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        exc = context.get("exception")
        handle = context.get("handle")
        callback = getattr(handle, "_callback", None)
        win_error = getattr(exc, "winerror", None) or getattr(exc, "errno", None)
        if (
            isinstance(exc, ConnectionResetError)
            and win_error == 10054
            and getattr(callback, "__name__", "") == "_call_connection_lost"
        ):
            return
        if previous is not None:
            previous(active_loop, context)
        else:
            active_loop.default_exception_handler(context)

    loop.set_exception_handler(_handler)


app.on_startup(_install_asyncio_noise_filter)


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(
        title="Dubbing Studio KH",
        dark=True,
        port=8080,
        reload=False,
        show=False,
    )
