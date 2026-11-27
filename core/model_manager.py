"""Hardware detection and on-demand model download/cache management for Dubbing Studio KH."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import Callable, Optional

from config import (
    AppSettings,
    DEMUCS_CACHE_DIR,
    MODELS_CACHE_DIR,
    NLLB_CACHE_DIR,
    WHISPER_CACHE_DIR,
    ensure_base_dirs,
)

ProgressCallback = Optional[Callable[[str, float], None]]

WHISPER_MODEL_CATALOG: list[dict[str, object]] = [
    {
        "name": "tiny",
        "repo_id": "Systran/faster-whisper-tiny",
        "approx_size": "~75 MB",
        "recommended": False,
        "notes": "Fastest CPU fallback; lower accuracy for accents/noise.",
    },
    {
        "name": "base",
        "repo_id": "Systran/faster-whisper-base",
        "approx_size": "~142 MB",
        "recommended": False,
        "notes": "Lightweight model for quick drafts on CPU.",
    },
    {
        "name": "small",
        "repo_id": "Systran/faster-whisper-small",
        "approx_size": "~466 MB",
        "recommended": False,
        "notes": "Balanced speed and accuracy on mid-range CPUs.",
    },
    {
        "name": "medium",
        "repo_id": "Systran/faster-whisper-medium",
        "approx_size": "~1.5 GB",
        "recommended": False,
        "notes": "Strong English/Chinese accuracy on GPU or fast CPU.",
    },
    {
        "name": "large-v2",
        "repo_id": "Systran/faster-whisper-large-v2",
        "approx_size": "~2.9 GB",
        "recommended": False,
        "notes": "Classic high-accuracy multilingual model.",
    },
    {
        "name": "large-v3",
        "repo_id": "Systran/faster-whisper-large-v3",
        "approx_size": "~2.9 GB",
        "recommended": False,
        "notes": "Maximum Whisper accuracy; slower on CPU.",
    },
    {
        "name": "large-v3-turbo",
        "repo_id": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "approx_size": "~1.5 GB",
        "recommended": True,
        "notes": "Recommended default: near large-v3 accuracy at much higher speed.",
    },
]

WHISPER_REPO_MAP: dict[str, str] = {
    str(item["name"]): str(item["repo_id"]) for item in WHISPER_MODEL_CATALOG
}

NLLB_MODEL_ID = "facebook/nllb-200-distilled-600M"
DEMUCS_MODEL_NAME = "htdemucs"
VOXCPM2_MODEL_ID = "openbmb/VoxCPM2"


@dataclass
class HardwareInfo:
    """Snapshot of detected GPU and CPU capabilities."""

    cuda_available: bool
    gpu_name: str
    vram_gb: float
    cpu_count: int
    recommended_device: str
    recommended_compute_type: str


def detect_hardware() -> HardwareInfo:
    """Detect NVIDIA CUDA GPU availability, VRAM, and CPU core count."""
    cpu_count = os.cpu_count() or 4
    cuda_available = False
    gpu_name = "None (CPU Only)"
    vram_gb = 0.0

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024**3), 2)
    except Exception:
        cuda_available = False

    if cuda_available:
        rec_device = "cuda"
        rec_compute = "float16" if vram_gb >= 6.0 else "int8_float16"
    else:
        rec_device = "cpu"
        rec_compute = "int8"

    return HardwareInfo(
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        cpu_count=cpu_count,
        recommended_device=rec_device,
        recommended_compute_type=rec_compute,
    )


def resolve_device_and_compute_type(settings: AppSettings) -> tuple[str, str, Optional[str]]:
    """Resolve runtime device & compute_type from settings with safe CPU fallback."""
    hw = detect_hardware()
    mode = (settings.compute_mode or "auto").lower()
    warning: Optional[str] = None

    if mode == "cuda":
        if hw.cuda_available:
            return "cuda", settings.cuda_compute_type or "float16", None
        warning = "CUDA GPU was selected in settings, but no CUDA device is available; falling back to CPU."
        return "cpu", settings.cpu_compute_type or "int8", warning

    if mode == "cpu":
        return "cpu", settings.cpu_compute_type or "int8", None

    # Auto-detect
    if hw.cuda_available:
        return "cuda", settings.cuda_compute_type or hw.recommended_compute_type, None
    return "cpu", settings.cpu_compute_type or "int8", None


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return round(total / (1024 * 1024), 1)


def whisper_model_dir(model_name: str) -> Path:
    ensure_base_dirs()
    return WHISPER_CACHE_DIR / model_name


def is_whisper_downloaded(model_name: str) -> bool:
    mdir = whisper_model_dir(model_name)
    return (mdir / "model.bin").is_file() and (mdir / "config.json").is_file()


def download_whisper_model(model_name: str, progress_cb: ProgressCallback = None) -> Path:
    """Download a faster-whisper CTranslate2 model on demand into ./models_cache/whisper/<name>/."""
    if model_name not in WHISPER_REPO_MAP:
        raise ValueError(f"Unknown Whisper model: {model_name!r}")

    repo_id = WHISPER_REPO_MAP[model_name]
    target_dir = whisper_model_dir(model_name)
    target_dir.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb(f"Downloading Whisper '{model_name}' from {repo_id}...", 0.1)

    from huggingface_hub import snapshot_download

    allow_patterns = [
        "config.json",
        "preprocessor_config.json",
        "model.bin",
        "tokenizer.json",
        "vocabulary.*",
    ]
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        allow_patterns=allow_patterns,
    )

    if not is_whisper_downloaded(model_name):
        raise RuntimeError(
            f"Whisper download finished for '{model_name}' but model.bin/config.json is missing in {target_dir}."
        )

    if progress_cb:
        progress_cb(f"Whisper '{model_name}' downloaded.", 1.0)
    return target_dir


def delete_whisper_model(model_name: str) -> bool:
    """Delete a cached Whisper model directory."""
    target_dir = whisper_model_dir(model_name)
    if target_dir.exists():
        shutil.rmtree(target_dir, ignore_errors=False)
        return True
    return False


def get_whisper_models_status(active_model: str) -> list[dict[str, object]]:
    """Return status rows for all supported faster-whisper models."""
    rows: list[dict[str, object]] = []
    for entry in WHISPER_MODEL_CATALOG:
        name = str(entry["name"])
        mdir = whisper_model_dir(name)
        downloaded = is_whisper_downloaded(name)
        rows.append(
            {
                "name": name,
                "repo_id": entry["repo_id"],
                "approx_size": entry["approx_size"],
                "recommended": bool(entry["recommended"]),
                "notes": entry["notes"],
                "downloaded": downloaded,
                "active": name == active_model,
                "disk_mb": _dir_size_mb(mdir) if downloaded else 0.0,
                "path": str(mdir),
            }
        )
    return rows


def demucs_checkpoints_dir() -> Path:
    ensure_base_dirs()
    return DEMUCS_CACHE_DIR / "hub" / "checkpoints"


def is_demucs_downloaded(model_name: str = DEMUCS_MODEL_NAME) -> bool:
    ckpt_dir = demucs_checkpoints_dir()
    if not ckpt_dir.is_dir():
        return False
    return any(ckpt_dir.glob("*.th")) or any(ckpt_dir.glob("*.pt"))


def download_demucs_model(
    model_name: str = DEMUCS_MODEL_NAME,
    progress_cb: ProgressCallback = None,
) -> Path:
    """Download Demucs htdemucs weights on demand into ./models_cache/demucs/."""
    ensure_base_dirs()
    os.environ["TORCH_HOME"] = str(DEMUCS_CACHE_DIR)
    import torch

    torch.hub.set_dir(str(DEMUCS_CACHE_DIR / "hub"))

    if progress_cb:
        progress_cb(f"Downloading Demucs '{model_name}' weights...", 0.2)

    try:
        from demucs.pretrained import get_model
    except OSError as exc:
        # Most commonly a torch/torchaudio ABI mismatch: torchaudio loads a DLL
        # built for a different torch build and raises WinError 127 on Windows.
        raise RuntimeError(
            "Could not import Demucs. This usually means torch and torchaudio "
            "versions do not match (torchaudio must equal torch). "
            f"Reinstall the pair, e.g. `pip install torch==2.7.0 torchaudio==2.7.0 "
            "--index-url https://download.pytorch.org/whl/cpu`. "
            f"Original error: {exc}"
        ) from exc

    _ = get_model(model_name)

    if progress_cb:
        progress_cb(f"Demucs '{model_name}' cached in {DEMUCS_CACHE_DIR}.", 1.0)
    return demucs_checkpoints_dir()


def delete_demucs_model() -> bool:
    """Delete cached Demucs weights."""
    if DEMUCS_CACHE_DIR.exists():
        shutil.rmtree(DEMUCS_CACHE_DIR, ignore_errors=False)
        DEMUCS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        return True
    return False


def nllb_model_dir() -> Path:
    ensure_base_dirs()
    return NLLB_CACHE_DIR / "facebook--nllb-200-distilled-600M"


def is_nllb_downloaded() -> bool:
    mdir = nllb_model_dir()
    if not (mdir / "config.json").is_file():
        return False
    return (mdir / "pytorch_model.bin").is_file() or (mdir / "model.safetensors").is_file()


def download_nllb_model(progress_cb: ProgressCallback = None) -> Path:
    """Download NLLB-200 distilled 600M model on demand into ./models_cache/nllb/."""
    target_dir = nllb_model_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb(f"Downloading {NLLB_MODEL_ID} (~1.2 GB)...", 0.1)

    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=NLLB_MODEL_ID,
        local_dir=str(target_dir),
    )

    if not is_nllb_downloaded():
        raise RuntimeError(f"NLLB-200 download completed, but model weights are missing in {target_dir}.")

    if progress_cb:
        progress_cb("NLLB-200 offline translator downloaded.", 1.0)
    return target_dir


def delete_nllb_model() -> bool:
    """Delete cached NLLB-200 weights."""
    target_dir = nllb_model_dir()
    if target_dir.exists():
        shutil.rmtree(target_dir, ignore_errors=False)
        return True
    return False


def get_other_models_status() -> list[dict[str, object]]:
    """Return status metadata for Demucs, NLLB-200, and VoxCPM 2 (Coming Soon)."""
    demucs_ok = is_demucs_downloaded()
    nllb_ok = is_nllb_downloaded()
    return [
        {
            "key": "demucs",
            "name": "Demucs (htdemucs)",
            "subtitle": "Vocals vs. Background Music/SFX Separation",
            "approx_size": "~80 MB",
            "downloaded": demucs_ok,
            "disk_mb": _dir_size_mb(DEMUCS_CACHE_DIR) if demucs_ok else 0.0,
            "coming_soon": False,
            "path": str(DEMUCS_CACHE_DIR),
        },
        {
            "key": "nllb200",
            "name": NLLB_MODEL_ID,
            "subtitle": "Offline Local Khmer Neural Translator",
            "approx_size": "~1.2 GB",
            "downloaded": nllb_ok,
            "disk_mb": _dir_size_mb(nllb_model_dir()) if nllb_ok else 0.0,
            "coming_soon": False,
            "path": str(nllb_model_dir()),
        },
        {
            "key": "voxcpm2",
            "name": f"VoxCPM 2 ({VOXCPM2_MODEL_ID})",
            "subtitle": "2B • 48kHz Voice Cloning & Design",
            "approx_size": "~4+ GB",
            "downloaded": False,
            "disk_mb": 0.0,
            "coming_soon": True,
            "path": str(MODELS_CACHE_DIR / "voxcpm"),
        },
    ]
