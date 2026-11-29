"""Persistent configuration, directory layout, and project state schemas for Dubbing Studio KH."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any, Optional
import uuid

BASE_DIR = Path(__file__).resolve().parent
USER_SETTINGS_PATH = BASE_DIR / "user_settings.json"
MODELS_CACHE_DIR = BASE_DIR / "models_cache"
WHISPER_CACHE_DIR = MODELS_CACHE_DIR / "whisper"
DEMUCS_CACHE_DIR = MODELS_CACHE_DIR / "demucs"
NLLB_CACHE_DIR = MODELS_CACHE_DIR / "nllb"
VOXCPM_CACHE_DIR = MODELS_CACHE_DIR / "voxcpm"
WORKSPACE_DIR = BASE_DIR / "workspace"
EXPORTS_DIR = BASE_DIR / "exports"
EXPORTS_BATCH_DIR = BASE_DIR / "exports_batch"
ASSETS_FONTS_DIR = BASE_DIR / "assets" / "fonts"

SUPPORTED_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}

KHMER_VOICES = {
    "M": "km-KH-PisethNeural",
    "F": "km-KH-SreymomNeural",
}

VOICE_LABELS = {
    "km-KH-PisethNeural": "Male - Piseth (km-KH)",
    "km-KH-SreymomNeural": "Female - Sreymom (km-KH)",
}

VOICE_MODE_OPTIONS = {
    "auto": "Auto Detect (Male / Female)",
    "male": "Piseth (Male) only",
    "female": "Sreymom (Female) only",
}

# How the original voice behaves in the final dubbed mix:
#   "remove"      -> professional dub: only dub voice + background music/SFX stem
#   "keep_ducked" -> mix the original vocals stem back in, ducked under the dub
#                    (voice-over reference style; needs a real Demucs separation)
ORIGINAL_VOICE_MODE_OPTIONS = {
    "remove": "Removed (professional dub)",
    "keep_ducked": "Keep ducked (voice-over style)",
}

SOURCE_LANGUAGE_OPTIONS = {
    "auto": "Auto-Detect",
    "en": "English",
    "zh": "Chinese (Mandarin/Cantonese)",
}

CUSTOM_API_PRESETS: dict[str, dict[str, str]] = {
    "openrouter": {
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "google/gemini-2.5-flash",
    },
    "groq": {
        "label": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
    },
    "deepseek": {
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
    },
    "ollama": {
        "label": "Ollama Local",
        "base_url": "http://localhost:11434/v1",
        "model": "qwen2.5:14b",
    },
    "custom": {
        "label": "Custom",
        "base_url": "",
        "model": "",
    },
}

GEMINI_MODEL_CHOICES = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
]

VOXCPM2_GENRE_PRESETS: list[dict[str, str]] = [
    {
        "id": "movie_trailer",
        "title": "Movie Trailer / Epic Recap",
        "description": "Deep dramatic narration with cinematic pacing and crisp transient presence.",
        "tag": "[dramatic, deep, cinematic]",
    },
    {
        "id": "storytime_warm",
        "title": "Storytime / Warm Narrator",
        "description": "Calm, expressive storytelling timbre suited for audiobooks and documentaries.",
        "tag": "[warm, conversational, storytelling]",
    },
    {
        "id": "breaking_news",
        "title": "Breaking News Anchor",
        "description": "Clear, authoritative broadcast articulation for informational and news clips.",
        "tag": "[clear, authoritative, broadcast]",
    },
    {
        "id": "suspense_mystery",
        "title": "Suspense / Mystery",
        "description": "Controlled, tense vocal tone tailored for thriller and true-crime recaps.",
        "tag": "[tense, whispered, mysterious]",
    },
    {
        "id": "anime_energetic",
        "title": "Anime / Energetic Shorts",
        "description": "High-energy youthful expression for shorts, gaming, and anime recaps.",
        "tag": "[energetic, bright, expressive]",
    },
]


def ensure_base_dirs() -> None:
    """Create application runtime directories without downloading any model weights."""
    for directory in (
        MODELS_CACHE_DIR,
        WHISPER_CACHE_DIR,
        DEMUCS_CACHE_DIR,
        NLLB_CACHE_DIR,
        VOXCPM_CACHE_DIR,
        WORKSPACE_DIR,
        EXPORTS_DIR,
        EXPORTS_BATCH_DIR,
        ASSETS_FONTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def resolve_khmer_font_path() -> Optional[Path]:
    """Return the best available Khmer TrueType font path on disk, if present."""
    candidates = [
        ASSETS_FONTS_DIR / "NotoSansKhmer-Bold.ttf",
        ASSETS_FONTS_DIR / "NotoSansKhmer-Regular.ttf",
        Path(r"C:\Windows\Fonts\KhmerUIb.ttf"),
        Path(r"C:\Windows\Fonts\KhmerOSsys.ttf"),
        Path(r"C:\Windows\Fonts\KhmerOSbattambang.ttf"),
        Path(r"C:\Windows\Fonts\KhmerOS.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansKhmer-Bold.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansKhmer-Regular.ttf"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


@dataclass
class AppSettings:
    """Global persistent settings saved to user_settings.json."""

    # Hardware & compute
    compute_mode: str = "auto"  # "auto" | "cuda" | "cpu"
    cuda_compute_type: str = "float16"  # "float16" | "int8_float16"
    cpu_compute_type: str = "int8"  # "int8" | "float32"

    # Active ASR & Source Separation
    active_whisper_model: str = "large-v3-turbo"
    source_language: str = "auto"  # "auto" | "en" | "zh"
    demucs_model: str = "htdemucs"
    demucs_segment_sec: int = 10
    bypass_demucs: bool = False

    # Translation Provider
    translation_provider: str = "gemini"  # "gemini" | "gemini_chat" (browser pool) | "custom_openai" | "nllb200"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash"
    gemini_custom_model: str = ""

    custom_preset: str = "openrouter"
    custom_base_url: str = "https://openrouter.ai/api/v1"
    custom_api_key: str = ""
    custom_model: str = "google/gemini-2.5-flash"

    nllb_model_id: str = "facebook/nllb-200-distilled-600M"
    translation_batch_size: int = 25
    translation_context_lines: int = 2

    # TTS & Voice Library (VoxCPM 2 schema slots marked Coming Soon)
    tts_engine: str = "edge_tts"  # "edge_tts" (active) | "voxcpm2_clone" (soon) | "voxcpm2_narrator" (soon)
    male_voice: str = "km-KH-PisethNeural"
    female_voice: str = "km-KH-SreymomNeural"
    edge_voice_mode: str = "auto"  # "auto" (per-segment gender) | "male" | "female"
    voxcpm2_coming_soon: dict[str, Any] = field(
        default_factory=lambda: {
            "status": "coming_soon",
            "model_id": "openbmb/VoxCPM2",
            "mode": "standard_edge_tts",
            "selected_genre_preset": "movie_trailer",
            "clone_video_speakers": False,
            "default_emotion_tag": "",
            "custom_voices": [],
        }
    )

    # Mixer & Export Defaults
    sfx_volume_db: float = -2.0
    ducking_db: float = -10.0
    burn_subtitles: bool = False
    original_voice_mode: str = "remove"  # "remove" | "keep_ducked" (see ORIGINAL_VOICE_MODE_OPTIONS)
    batch_output_dir: str = str(EXPORTS_BATCH_DIR)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppSettings":
        valid = cls()
        for key, value in data.items():
            if hasattr(valid, key):
                setattr(valid, key, value)
        if not isinstance(valid.voxcpm2_coming_soon, dict):
            valid.voxcpm2_coming_soon = cls().voxcpm2_coming_soon
        if valid.edge_voice_mode not in VOICE_MODE_OPTIONS:
            valid.edge_voice_mode = "auto"
        if valid.original_voice_mode not in ORIGINAL_VOICE_MODE_OPTIONS:
            valid.original_voice_mode = "remove"
        return valid

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def effective_gemini_model(self) -> str:
        custom = (self.gemini_custom_model or "").strip()
        return custom if custom else (self.gemini_model or "gemini-3.5-flash")


def load_settings(path: Path = USER_SETTINGS_PATH) -> AppSettings:
    """Load persistent user settings from disk, creating defaults if missing."""
    ensure_base_dirs()
    if not path.is_file():
        settings = AppSettings()
        save_settings(settings, path)
        return settings
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return AppSettings.from_dict(raw)
    except Exception:
        pass
    return AppSettings()


def save_settings(settings: AppSettings, path: Path = USER_SETTINGS_PATH) -> None:
    """Persist user settings safely to user_settings.json."""
    _atomic_write_json(path, settings.to_dict())


@dataclass
class Segment:
    """Single subtitle / dubbing timeline clip."""

    id: int
    start: float
    end: float
    source_text: str = ""
    khmer_text: str = ""
    gender: str = "M"  # "M" | "F"
    voice: str = "km-KH-PisethNeural"
    speed_pct: int = 0  # -25 to +35
    auto_speed_pct: int = 0  # speech rate actually applied after auto-fit (0 = none)
    tts_audio_path: str = ""
    tts_duration: float = 0.0
    tts_signature: str = ""
    speaker_ref_wav: str = ""
    # Pending VoxCPM 2 schema slots (UI / schema only — Coming Soon)
    voxcpm_clone_speaker: bool = False
    voxcpm_emotion_tag: str = ""
    voxcpm_narrator_preset: str = ""

    @property
    def slot_duration(self) -> float:
        return max(0.05, float(self.end) - float(self.start))

    @property
    def has_duration_overflow(self) -> bool:
        return self.tts_duration > 0.0 and self.tts_duration > (self.slot_duration + 0.15)

    def compute_tts_signature(self) -> str:
        payload = f"{self.khmer_text.strip()}|{self.voice}|{int(self.speed_pct)}"
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Segment":
        obj = cls(
            id=int(data.get("id", 1)),
            start=float(data.get("start", 0.0)),
            end=float(data.get("end", 1.0)),
        )
        for key in (
            "source_text",
            "khmer_text",
            "gender",
            "voice",
            "speed_pct",
            "auto_speed_pct",
            "tts_audio_path",
            "tts_duration",
            "tts_signature",
            "speaker_ref_wav",
            "voxcpm_clone_speaker",
            "voxcpm_emotion_tag",
            "voxcpm_narrator_preset",
        ):
            if key in data:
                setattr(obj, key, data[key])
        obj.gender = "F" if str(obj.gender).upper() == "F" else "M"
        if not obj.voice:
            obj.voice = KHMER_VOICES[obj.gender]
        obj.speed_pct = max(-25, min(35, int(obj.speed_pct)))
        obj.tts_duration = float(obj.tts_duration or 0.0)
        return obj

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProjectState:
    """Persistent state for one video dubbing project in workspace/<project_id>/project.json."""

    project_id: str
    video_path: str
    video_name: str
    duration: float = 0.0
    source_language: str = "auto"
    detected_language: str = ""
    extracted_audio_path: str = ""
    vocals_path: str = ""
    no_vocals_path: str = ""
    translated_batches_done: int = 0
    segments: list[Segment] = field(default_factory=list)
    sfx_volume_db: float = -2.0
    ducking_db: float = -10.0
    burn_subtitles: bool = False
    original_voice_mode: str = "remove"  # "remove" | "keep_ducked"
    studio: dict = field(default_factory=lambda: {"styles": [], "active_style_id": "", "enabled": True})
    masks: list = field(default_factory=list)      # MaskRegion dicts (blur/mask editor)
    transform: dict = field(default_factory=dict)  # TransformSettings dict
    export_cfg: dict = field(default_factory=dict) # ExportSettings dict
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    @property
    def project_dir(self) -> Path:
        return WORKSPACE_DIR / self.project_id

    @property
    def project_json_path(self) -> Path:
        return self.project_dir / "project.json"

    def next_segment_id(self) -> int:
        if not self.segments:
            return 1
        return max(seg.id for seg in self.segments) + 1

    def get_segment(self, seg_id: int) -> Optional[Segment]:
        for seg in self.segments:
            if seg.id == seg_id:
                return seg
        return None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["segments"] = [seg.to_dict() for seg in self.segments]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProjectState":
        segments = [Segment.from_dict(s) for s in data.get("segments", [])]
        from core.video_edit import ExportSettings, TransformSettings  # local import: config <- core
        studio = data.get("studio") or {"styles": [], "active_style_id": "", "enabled": True}
        studio.setdefault("styles", [])
        studio.setdefault("active_style_id", "")
        if not studio.get("styles"):
            from core.subtitle_studio import studio_dict_for_project
            studio = studio_dict_for_project()
        else:
            # ensure builtin presets always exist + active id is resolvable
            from core.subtitle_studio import default_presets
            existing_ids = {s.get("id") for s in studio.get("styles", [])}
            for preset in default_presets():
                if preset.id not in existing_ids:
                    studio["styles"].append(preset.to_dict())
            if studio.get("active_style_id") not in existing_ids:
                studio["active_style_id"] = "classic"
        transform = TransformSettings.from_dict(data.get("transform") or {}).to_dict()
        export_cfg = ExportSettings.from_dict(data.get("export_cfg") or {}).to_dict()
        return cls(
            project_id=str(data.get("project_id", "")),
            video_path=str(data.get("video_path", "")),
            video_name=str(data.get("video_name", "")),
            duration=float(data.get("duration", 0.0)),
            source_language=str(data.get("source_language", "auto")),
            detected_language=str(data.get("detected_language", "")),
            extracted_audio_path=str(data.get("extracted_audio_path", "")),
            vocals_path=str(data.get("vocals_path", "")),
            no_vocals_path=str(data.get("no_vocals_path", "")),
            translated_batches_done=int(data.get("translated_batches_done", 0)),
            segments=segments,
            sfx_volume_db=float(data.get("sfx_volume_db", -2.0)),
            ducking_db=float(data.get("ducking_db", -10.0)),
            burn_subtitles=bool(data.get("burn_subtitles", False)),
            original_voice_mode=str(data.get("original_voice_mode", "remove")),
            studio=studio,
            masks=[dict(m) for m in data.get("masks", [])],
            transform=transform,
            export_cfg=export_cfg,
            created_at=float(data.get("created_at", time.time())),
            updated_at=float(data.get("updated_at", time.time())),
        )


def slugify_project_id(video_path: Path) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", video_path.stem).strip("_").lower()
    stem = stem[:36] or "video"
    short_uid = uuid.uuid4().hex[:8]
    return f"{stem}_{short_uid}"


def create_project(
    video_path: str | Path,
    settings: AppSettings,
    duration: float = 0.0,
    project_id: Optional[str] = None,
) -> ProjectState:
    """Create and persist a new ProjectState under workspace/<project_id>/."""
    ensure_base_dirs()
    vpath = Path(video_path).resolve()
    pid = project_id or slugify_project_id(vpath)
    proj = ProjectState(
        project_id=pid,
        video_path=str(vpath),
        video_name=vpath.name,
        duration=float(duration),
        source_language=settings.source_language,
        sfx_volume_db=settings.sfx_volume_db,
        ducking_db=settings.ducking_db,
        burn_subtitles=settings.burn_subtitles,
        original_voice_mode=settings.original_voice_mode,
    )
    proj.project_dir.mkdir(parents=True, exist_ok=True)
    from core.subtitle_studio import studio_dict_for_project
    proj.studio = studio_dict_for_project()
    save_project(proj)
    return proj


def save_project(project: ProjectState) -> None:
    """Atomically write project.json for crash/resume safety."""
    project.updated_at = time.time()
    _atomic_write_json(project.project_json_path, project.to_dict())


def load_project(project_dir: str | Path) -> ProjectState:
    """Load an existing ProjectState from workspace/<project_id> or project.json."""
    p = Path(project_dir)
    json_path = p if p.name == "project.json" else p / "project.json"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    return ProjectState.from_dict(data)


def list_workspace_projects() -> list[Path]:
    """Return all workspace project folders (newest first by project.json mtime)."""
    if not WORKSPACE_DIR.is_dir():
        return []
    return sorted(
        (p for p in WORKSPACE_DIR.iterdir() if p.is_dir() and (p / "project.json").is_file()),
        key=lambda p: (p / "project.json").stat().st_mtime,
        reverse=True,
    )


def delete_workspace_project(project_dir: str | Path) -> None:
    """Permanently remove a project folder (audio, segments, exports) from the workspace.

    Refuses to delete anything that is not a project folder directly inside WORKSPACE_DIR.
    """
    p = Path(project_dir).resolve()
    if p.parent != WORKSPACE_DIR.resolve():
        raise ValueError(f"Refusing to delete a folder outside the workspace: {p}")
    if not p.is_dir():
        raise FileNotFoundError(f"Project folder not found: {p}")
    if not (p / "project.json").is_file():
        raise ValueError(f"Not a project folder (missing project.json): {p.name}")
    shutil.rmtree(p)


def format_timestamp_srt(seconds: float) -> str:
    """Format seconds as HH:MM:SS,mmm for SRT files."""
    total_ms = max(0, int(round(float(seconds) * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def format_timestamp_short(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mm or MM:SS.mm for NLE timeline UI."""
    total_ms = max(0, int(round(float(seconds) * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    centis = ms // 10
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{centis:02d}"
    return f"{minutes:02d}:{secs:02d}.{centis:02d}"


def parse_timestamp_str(value: str | float | int) -> float:
    """Parse seconds or HH:MM:SS(.mmm|,mmm) or MM:SS(.mmm) string into float seconds."""
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    text = str(value).strip().replace(",", ".")
    if not text:
        return 0.0
    if ":" not in text:
        return max(0.0, float(text))
    parts = text.split(":")
    if len(parts) == 2:
        m, s = parts
        return max(0.0, int(m) * 60 + float(s))
    if len(parts) == 3:
        h, m, s = parts
        return max(0.0, int(h) * 3600 + int(m) * 60 + float(s))
    raise ValueError(f"Invalid timecode format: {value!r}")
