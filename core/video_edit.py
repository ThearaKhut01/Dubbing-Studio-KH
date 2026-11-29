"""Video editing engines: blur/mask regions, transforms, and export settings.

All editing state is stored non-destructively as serializable settings on the
project. The web preview maps the same settings to CSS/canvas overlays (real
time, zero re-encoding); the exporter converts them into an FFmpeg
``filter_complex`` graph. Mask/transform coordinates are relative (0..1) so they
survive resolution changes.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Optional

MASK_KINDS = ("gaussian", "mosaic", "solid")
RESOLUTION_PRESETS = {
    "original": None,
    "3840x2160": (3840, 2160),
    "2560x1440": (2560, 1440),
    "1920x1080": (1920, 1080),
    "1280x720": (1280, 720),
    "854x480": (854, 480),
}
ASPECT_PRESETS = {
    "original": None,
    "16:9": (16, 9),
    "9:16": (9, 16),
    "1:1": (1, 1),
    "4:3": (4, 3),
    "21:9": (21, 9),
}
FPS_CHOICES = [0, 24, 25, 30, 50, 60]  # 0 = keep original
QUALITY_PRESETS = ["ultrafast", "superfast", "veryfast", "medium", "slow", "veryslow"]
# codec -> containers it can live in
VCODEC_CHOICES = {
    "libx264": ["mp4", "mkv", "mov"],
    "libx265": ["mp4", "mkv", "mov"],
    "h264_nvenc": ["mp4", "mkv", "mov"],
    "libvpx-vp9": ["webm"],
}
ACODEC_BY_CONTAINER = {"mp4": ["copy", "aac"], "mkv": ["copy", "aac"], "mov": ["copy", "aac"], "webm": ["libopus"]}


@dataclass
class MaskRegion:
    """One blur/pixelate/solid region, relative to the output canvas (0..1)."""

    id: str = ""
    label: str = "Mask"
    kind: str = "gaussian"           # gaussian | mosaic | solid
    x: float = 0.30
    y: float = 0.80
    w: float = 0.40
    h: float = 0.12
    strength: float = 12.0           # gaussian: blur px | mosaic: pixel block px
    opacity: float = 1.0
    radius: int = 0                  # rounded corners (preview only)
    color: str = "#000000"           # solid kind
    start: float = -1.0              # seconds; -1 = always
    end: float = -1.0
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MaskRegion":
        base = cls()
        for key, value in (data or {}).items():
            if hasattr(base, key):
                setattr(base, key, value)
        base.kind = base.kind if base.kind in MASK_KINDS else "gaussian"
        return base


@dataclass
class TransformSettings:
    """Non-destructive frame transformation (flip / rotate / crop / zoom / aspect)."""

    flip_h: bool = False
    flip_v: bool = False
    quarter_turns: int = 0           # 0=0deg 1=90CW 2=180 3=90CCW
    rotate_deg: float = 0.0          # fine custom rotation added on top
    crop_x: float = 0.0              # relative crop rect (0..1)
    crop_y: float = 0.0
    crop_w: float = 1.0
    crop_h: float = 1.0
    zoom: float = 1.0                # 1.0 = fit canvas; >1 = scale up inside canvas
    pos_x: float = 0.0               # pan offsets in % of canvas when zoomed
    pos_y: float = 0.0
    aspect: str = "original"         # key of ASPECT_PRESETS or "16:9x9:16" custom "W:H"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TransformSettings":
        base = cls()
        for key, value in (data or {}).items():
            if hasattr(base, key):
                setattr(base, key, value)
        base.quarter_turns = int(base.quarter_turns) % 4
        base.zoom = max(0.2, min(4.0, float(base.zoom) or 1.0))
        return base

    def reset(self) -> None:
        fresh = TransformSettings()
        self.__dict__.update(fresh.__dict__)

    @property
    def is_identity(self) -> bool:
        return (
            not self.flip_h and not self.flip_v and self.quarter_turns == 0
            and abs(self.rotate_deg) < 0.01 and self.crop_w >= 0.999 and self.crop_h >= 0.999
            and self.crop_x <= 0.001 and self.crop_y <= 0.001
            and abs(self.zoom - 1.0) < 0.01 and abs(self.pos_x) < 0.01 and abs(self.pos_y) < 0.01
            and self.aspect == "original"
        )


@dataclass
class ExportSettings:
    """Resolution / format / codec configuration for the final render."""

    resolution: str = "original"     # key of RESOLUTION_PRESETS
    custom_w: int = 1920
    custom_h: int = 1080
    aspect: str = "original"         # key of ASPECT_PRESETS
    container: str = "mp4"           # mp4 | mkv | mov | webm
    vcodec: str = "libx264"
    acodec: str = "copy"             # copy | aac | libopus
    fps: int = 0                     # 0 = keep original
    v_bitrate_kbps: int = 0          # 0 = quality-preset CRF mode
    a_bitrate_kbps: int = 192
    quality: str = "medium"
    hw_accel: bool = False           # prefer h264_nvenc when supported
    audio_mode: str = "dubbed_mix"   # dubbed_mix | dub_only | original
    burn_subtitles: bool = True
    export_srt: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExportSettings":
        base = cls()
        for key, value in (data or {}).items():
            if hasattr(base, key):
                setattr(base, key, value)
        if base.vcodec not in VCODEC_CHOICES:
            base.vcodec = "libx264"
        container = base.container if base.container in ACODEC_BY_CONTAINER else "mp4"
        if base.acodec not in ACODEC_BY_CONTAINER[container]:
            base.acodec = ACODEC_BY_CONTAINER[container][0]
        if base.quality not in QUALITY_PRESETS:
            base.quality = "medium"
        if base.fps not in FPS_CHOICES:
            base.fps = 0
        if base.audio_mode not in ("dubbed_mix", "dub_only", "original"):
            base.audio_mode = "dubbed_mix"
        return base

    def resolved_resolution(self, base_w: int, base_h: int) -> tuple[int, int]:
        """Output canvas WxH after resolution preset + aspect pillar/letterbox."""
        preset = RESOLUTION_PRESETS.get(self.resolution, "original")
        if self.resolution == "custom":
            w, h = max(16, int(self.custom_w)), max(16, int(self.custom_h))
        elif preset:
            w, h = preset
        else:
            w, h = base_w, base_h
        aspect = ASPECT_PRESETS.get(self.aspect)
        if self.aspect == "custom":
            # "custom" uses the custom_w/h ratio directly
            aspect = (max(1, int(self.custom_w)), max(1, int(self.custom_h)))
        if aspect:
            target = aspect[0] / aspect[1]
            current = w / max(1, h)
            if abs(current - target) > 0.001:
                # fit inside the target aspect box (shrink the overflowing side)
                if current > target:
                    w = max(2, int(round(h * target)))
                else:
                    h = max(2, int(round(w / target)))
        if w % 2:
            w += 1
        if h % 2:
            h += 1
        return w, h

    def effective_vcodec(self) -> str:
        if self.hw_accel and self.container in VCODEC_CHOICES.get("h264_nvenc", []):
            return "h264_nvenc"
        if self.vcodec not in VCODEC_CHOICES.get(self.container, []):
            return "libx264"
        return self.vcodec

    def estimate_size_mb(self, duration_s: float, base_w: int, base_h: int) -> float:
        """Rough file-size estimate: video bitrate (or CRF heuristic) + audio."""
        v_kbps = self.v_bitrate_kbps
        if not v_kbps:
            w, h = self.resolved_resolution(base_w, base_h)
            pixels = w * h
            # heuristic bitrate for x264 CRF ~20 at 30fps
            v_kbps = int(max(400, min(60000, pixels * 0.11 * (30 if not self.fps else self.fps) / 30)))
        a_kbps = 0 if self.acodec == "copy" else max(32, self.a_bitrate_kbps)
        return (v_kbps + a_kbps) * max(0.0, duration_s) / 8.0 / 1024.0


# ---------------------------------------------------------------------------
# FFmpeg filter-graph construction
# ---------------------------------------------------------------------------
def _mask_enabled_expr(mask: MaskRegion) -> str:
    if mask.start < 0 or mask.end < 0 or mask.end <= mask.start:
        return ""
    return f"between(t,{mask.start:.3f},{mask.end:.3f})"


def build_filter_complex(
    masks: list[MaskRegion],
    transform: TransformSettings,
    export: ExportSettings,
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
    fps: int,
) -> str:
    """Build the full FFmpeg ``filter_complex`` for transforms + masks + canvas.

    Pipeline order: crop -> flip/rotate -> zoom-fit into canvas -> aspect pad ->
    resolution scale -> fps -> masks (relative to final canvas) -> output.
    """
    t = transform
    chain: list[str] = []
    cur = "0:v"
    label_i = 0

    def next_label() -> str:
        nonlocal label_i
        label_i += 1
        return f"ve{label_i}"

    parts: list[str] = []

    # 1. Crop (relative rect -> pixels)
    cw = max(16, int(round(src_w * max(0.05, min(1.0, t.crop_w)))))
    ch = max(16, int(round(src_h * max(0.05, min(1.0, t.crop_h)))))
    cx = int(round(src_w * min(0.99, max(0.0, t.crop_x))))
    cy = int(round(src_h * min(0.99, max(0.0, t.crop_y))))
    cx = min(cx, src_w - 16) if cw <= src_w - cx else cx
    cy = min(cy, src_h - 16) if ch <= src_h - cy else cy
    if cw != src_w or ch != src_h or cx or cy:
        chain.append(f"crop={cw}:{ch}:{cx}:{cy}")
    cur_dims = (cw, ch)

    # 2. Rotation (quarter turns -> transpose; custom angle -> rotate filter)
    if t.quarter_turns == 1:
        chain.append("transpose=1")   # 90 CW
        cur_dims = (cur_dims[1], cur_dims[0])
    elif t.quarter_turns == 2:
        chain.append("transpose=1,transpose=1")
    elif t.quarter_turns == 3:
        chain.append("transpose=2")   # 90 CCW
        cur_dims = (cur_dims[1], cur_dims[0])
    if abs(t.rotate_deg) >= 0.05 and t.quarter_turns % 2 == 0:
        chain.append(f"rotate={t.rotate_deg}*PI/180:fillcolor=black@0")
    if t.flip_h:
        chain.append("hflip")
    if t.flip_v:
        chain.append("vflip")

    # 3. Scale into output canvas (aspect fit/fill) + zoom via scale-up
    fw, fh = out_w, out_h
    if t.zoom > 1.001:
        zw = int(round(fw * t.zoom))
        zh = int(round(fh * t.zoom))
        chain.append(f"scale={zw}:{zh}:flags=lanczos")
        chain.append(f"crop={fw}:{fh}:((iw-ow)/2)+({t.pos_x:.3f}*iw/2):((ih-oh)/2)+({t.pos_y:.3f}*ih/2)")
    else:
        chain.append(f"scale={fw}:{fh}:force_original_aspect_ratio=decrease:flags=lanczos")
        chain.append(f"pad={fw}:{fh}:(ow-iw)/2:(oh-ih)/2")

    if fps:
        chain.append(f"fps={fps}")

    parts.append(f"[{cur}]{','.join(chain)}[b0]")
    cur = "b0"

    # 4. Masks: each region = split chain, crop region, effect, overlay back
    active = [m for m in masks if m.enabled]
    for idx, mask in enumerate(active):
        mx = int(round(mask.x * fw))
        my = int(round(mask.y * fh))
        mw = max(8, int(round(mask.w * fw)))
        mh = max(8, int(round(mask.h * fh)))
        mw = min(mw, fw - 1)
        mh = min(mh, fh - 1)
        enable = _mask_enabled_expr(mask)
        en_part = f":enable='{enable}'" if enable else ""

        base_lbl = cur if idx == 0 else f"{cur}"
        split_out = f"ms{idx}a"
        parts.append(f"[{base_lbl}]split=2[{split_out}a][ms{idx}b]")
        region_lbl = f"ms{idx}r"
        if mask.kind == "gaussian":
            strength = max(0.5, mask.strength)
            parts.append(
                f"[{split_out}a]crop={mw}:{mh}:{mx}:{my},boxblur=luma_radius={int(strength)}:luma_power=2"
                f":chroma_radius={max(1, int(strength / 2))}[{region_lbl}]"
            )
        elif mask.kind == "mosaic":
            block = max(4, int(mask.strength))
            dw = max(2, mw // block)
            dh = max(2, mh // block)
            parts.append(
                f"[{split_out}a]crop={mw}:{mh}:{mx}:{my},scale={dw}:{dh}:flags=neighbor,"
                f"scale={mw}:{mh}:flags=neighbor[{region_lbl}]"
            )
        else:  # solid
            color = (mask.color or "#000000").lstrip("#")
            op = max(0.0, min(1.0, mask.opacity))
            parts.append(
                f"[{split_out}a]crop={mw}:{mh}:{mx}:{my},drawbox=x=0:y=0:w={mw}:h={mh}:"
                f"color=0x{color[4:6]}{color[2:4]}{color[0:2]}@{op:.2f}:t=fill[{region_lbl}]"
            )
        parts.append(
            f"[ms{idx}b][{region_lbl}]overlay={mx}:{my}{en_part}[mo{idx}]"
        )
        cur = f"mo{idx}"

    parts.append(f"[{cur}]null[outv]")
    return ";".join(parts)


def build_export_cmd(
    project_video_path: str,
    audio_source: str,
    out_path: str,
    masks: list[MaskRegion],
    transform: TransformSettings,
    export: ExportSettings,
    src_w: int,
    src_h: int,
    duration: float,
    subtitles_filter: Optional[str] = None,
) -> tuple[list[str], str]:
    """Compose the complete FFmpeg command for the styled export.

    Returns (command, estimated_size_mb). Falls back to libx264 automatically if
    an NVENC build is unavailable (handled by caller retry).
    """
    out_w, out_h = export.resolved_resolution(src_w, src_h)
    fps = export.fps
    complex_filter = build_filter_complex(masks, transform, export, src_w, src_h, out_w, out_h, fps)

    if subtitles_filter:
        complex_filter += f";[outv]{subtitles_filter}[outv2]"
        final_label = "outv2"
    else:
        final_label = "outv"

    vcodec = export.effective_vcodec()
    vargs = ["-c:v", vcodec]
    if vcodec in ("libx264", "libx265"):
        vargs += ["-preset", export.quality]
        if export.v_bitrate_kbps:
            vargs += ["-b:v", f"{export.v_bitrate_kbps}k"]
        else:
            crf = {"ultrafast": 28, "superfast": 26, "veryfast": 23, "medium": 20, "slow": 18, "veryslow": 16}[export.quality]
            vargs += ["-crf", str(crf)]
        if vcodec == "libx265":
            vargs += ["-tag:v", "hvc1"]
    elif vcodec == "libvpx-vp9":
        if export.v_bitrate_kbps:
            vargs += ["-b:v", f"{export.v_bitrate_kbps}k"]
        vargs += ["-deadline", "realtime", "-cpu-used", "4"]
    elif vcodec == "h264_nvenc":
        if export.v_bitrate_kbps:
            vargs += ["-b:v", f"{export.v_bitrate_kbps}k"]
        vargs += ["-preset", "p4"]

    acodec = export.acodec
    aargs = ["-c:a", acodec]
    if acodec in ("aac", "libopus"):
        aargs += ["-b:a", f"{export.a_bitrate_kbps}k"]

    cmd = [
        "ffmpeg", "-y",
        "-i", project_video_path,
        "-i", audio_source,
        "-filter_complex", complex_filter,
        "-map", f"[{final_label}]",
        "-map", "1:a:0",
        *vargs,
        *aargs,
        "-shortest",
        "-movflags", "+faststart",
        out_path,
    ]
    return cmd, export.estimate_size_mb(duration, src_w, src_h)
