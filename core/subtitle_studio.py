"""Subtitle Studio: styles, presets, line-wrapping and ASS/FFmpeg style conversion.

Single source of truth for how burned-in subtitles look. The web preview renders
the same style dict via CSS (app.py), and the exporter converts it to libass
``force_style`` — both consume the same serializable SubtitleStyle dataclass.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Optional

# Alignment mapping: (align_h, position_v) -> libass alignment number
# libass numpad alignment: 1=bottom-left 2=bottom-center 3=bottom-right
#                          4=middle-left  5=middle       6=middle-right
#                          7=top-left     8=top-center   9=top-right
ASS_ALIGNMENT = {
    ("left", "bottom"): 1,
    ("center", "bottom"): 2,
    ("right", "bottom"): 3,
    ("left", "middle"): 4,
    ("center", "middle"): 5,
    ("right", "middle"): 6,
    ("left", "top"): 7,
    ("center", "top"): 8,
    ("right", "top"): 9,
}

FONT_CHOICES = [
    "Noto Sans Khmer",
    "Khmer OS Battambang",
    "Khmer OS Content",
    "Khmer OS Muol Light",
    "Arial",
    "Tahoma",
    "Segoe UI",
]


@dataclass
class SubtitleStyle:
    """Full subtitle appearance definition (serializable, non-destructive)."""

    id: str = ""
    name: str = "Custom Style"
    builtin: bool = False

    font_family: str = "Noto Sans Khmer"
    font_size: int = 42          # px at 1080p reference height
    bold: bool = False
    italic: bool = False
    underline: bool = False

    text_color: str = "#FFFFFF"
    text_opacity: float = 1.0
    outline_color: str = "#000000"
    outline_thickness: float = 2.0   # px
    shadow_color: str = "#000000"
    shadow_strength: float = 1.5     # px offset of drop shadow
    back_color: str = "#000000"      # background box / outline backing
    back_opacity: float = 0.0
    border_style: int = 1            # 1 = outline+shadow, 3 = opaque box (libass)

    char_spacing: float = 0.0        # px
    line_spacing: float = 1.15       # multiplier

    align_h: str = "center"          # left | center | right
    position_v: str = "bottom"       # bottom | middle | top
    margin_v: float = 5.0            # % of frame height from edge
    margin_h: float = 5.0            # % of frame width from edge

    max_lines: int = 2               # 1-3 (0 = unlimited)
    max_chars_per_line: int = 42
    auto_wrap: bool = True
    karaoke: bool = False            # progressive word highlight (preview)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SubtitleStyle":
        base = cls()
        for key, value in (data or {}).items():
            if hasattr(base, key):
                setattr(base, key, value)
        return base

    def copy_as(self, name: str) -> "SubtitleStyle":
        return replace(self, id=uuid.uuid4().hex[:10], name=name, builtin=False)


def default_presets() -> list[SubtitleStyle]:
    """The seven builtin display styles from the spec."""
    presets = [
        SubtitleStyle(
            id="classic", name="Classic Subtitle", builtin=True,
            font_size=44, bold=False, text_color="#FFFFFF", outline_color="#000000",
            outline_thickness=2.5, shadow_strength=0.0, back_opacity=0.0,
        ),
        SubtitleStyle(
            id="netflix", name="Netflix Style", builtin=True,
            font_size=40, bold=False, text_color="#FFFFFF", outline_thickness=0.0,
            shadow_color="#000000", shadow_strength=2.0, back_opacity=0.0,
        ),
        SubtitleStyle(
            id="youtube", name="YouTube Style", builtin=True,
            font_size=44, bold=True, text_color="#FFFFFF", outline_color="#000000",
            outline_thickness=1.5, shadow_strength=1.0,
        ),
        SubtitleStyle(
            id="karaoke", name="Karaoke Style", builtin=True,
            font_size=46, bold=True, text_color="#FFFFFF", outline_color="#111111",
            outline_thickness=2.0, karaoke=True,
        ),
        SubtitleStyle(
            id="minimal", name="Minimal Style", builtin=True,
            font_size=36, bold=False, text_color="#FFFFFF", outline_thickness=0.0,
            shadow_strength=1.0, back_opacity=0.15, border_style=3,
        ),
        SubtitleStyle(
            id="box", name="Box Style", builtin=True,
            font_size=38, bold=False, text_color="#FFFFFF", back_color="#101014",
            back_opacity=0.75, border_style=3, outline_thickness=0.0, shadow_strength=0.0,
        ),
    ]
    for p in presets:
        p.builtin = True
    return presets


# ---------------------------------------------------------------------------
# Style manager (project-level: preset CRUD + active selection)
# ---------------------------------------------------------------------------
class SubtitleStyleManager:
    """CRUD over the styles stored inside a project's studio dict."""

    def __init__(self, studio: dict[str, Any]) -> None:
        self.studio = studio

    def _styles(self) -> list[SubtitleStyle]:
        return [SubtitleStyle.from_dict(s) for s in self.studio.get("styles", [])]

    def all(self) -> list[SubtitleStyle]:
        return self._styles()

    def get(self, style_id: str) -> Optional[SubtitleStyle]:
        for s in self._styles():
            if s.id == style_id:
                return s
        return next((s for s in self._styles()), None)

    def active(self) -> SubtitleStyle:
        """The style currently applied to the project."""
        active_id = self.studio.get("active_style_id", "")
        return self.get(active_id) or (self._styles()[0] if self._styles() else SubtitleStyle(id="custom", name="Custom"))

    def ensure_defaults(self) -> None:
        if not self.studio.get("styles"):
            self.studio["styles"] = [s.to_dict() for s in default_presets()]
            self.studio["active_style_id"] = "classic"

    def set_active(self, style_id: str) -> None:
        self.studio["active_style_id"] = style_id

    def add(self, style: SubtitleStyle) -> SubtitleStyle:
        styles = self.studio.setdefault("styles", [])
        styles.append(style.to_dict())
        return style

    def update(self, style: SubtitleStyle) -> None:
        styles = self.studio.setdefault("styles", [])
        for i, existing in enumerate(styles):
            if existing.get("id") == style.id:
                styles[i] = style.to_dict()
                return
        styles.append(style.to_dict())

    def duplicate(self, style_id: str) -> Optional[SubtitleStyle]:
        src = self.get(style_id)
        if not src:
            return None
        dup = src.copy_as(f"{src.name} (copy)")
        self.add(dup)
        return dup

    def rename(self, style_id: str, name: str) -> None:
        s = self.get(style_id)
        if s:
            self.update(replace(s, name=name))

    def delete(self, style_id: str) -> bool:
        styles = self.studio.get("styles", [])
        target = next((s for s in styles if s.get("id") == style_id), None)
        if not target or target.get("builtin"):
            return False  # builtin presets stay
        self.studio["styles"] = [s for s in styles if s.get("id") != style_id]
        if self.studio.get("active_style_id") == style_id:
            self.studio["active_style_id"] = (self.studio["styles"] or [{}])[0].get("id", "")
        return True


# ---------------------------------------------------------------------------
# Line wrapping / display control
# ---------------------------------------------------------------------------
def wrap_subtitle_lines(text: str, style: SubtitleStyle) -> list[str]:
    """Wrap a subtitle text into display lines honoring max chars/lines.

    Manual line breaks (\\n) in the text are always honored first; automatic
    wrapping then packs words up to ``max_chars_per_line`` and clips to
    ``max_lines`` (0 = unlimited).
    """
    manual = [ln.strip() for ln in (text or "").split("\n") if ln.strip()]
    if not manual:
        return []

    if style.auto_wrap and style.max_chars_per_line > 4:
        wrapped: list[str] = []
        for para in manual:
            words = para.split()
            if not words:
                continue
            line = words[0]
            for word in words[1:]:
                if len(line) + 1 + len(word) <= style.max_chars_per_line:
                    line += " " + word
                else:
                    wrapped.append(line)
                    line = word
            wrapped.append(line)
        lines = wrapped
    else:
        lines = manual

    if style.max_lines and style.max_lines > 0 and len(lines) > style.max_lines:
        # keep the first N lines and mark continuation instead of dropping words
        lines = lines[: style.max_lines - 1] + [" ".join(lines[style.max_lines - 1:])]
        rewrapped: list[str] = []
        for para in lines:
            words = para.split()
            line = ""
            for word in words:
                cand = (line + " " + word).strip()
                if len(cand) <= max(8, style.max_chars_per_line) or not line:
                    line = cand
                else:
                    rewrapped.append(line)
                    line = word
            if line:
                rewrapped.append(line)
        lines = rewrapped[: max(style.max_lines, 1)]
    return lines


# ---------------------------------------------------------------------------
# libass (FFmpeg force_style) conversion
# ---------------------------------------------------------------------------
def _hex_to_ass_color(hex_color: str, opacity: float = 1.0) -> str:
    """'#RRGGBB' + opacity -> libass &HAABBGGRR (alpha 00=opaque, FF=transparent)."""
    hex_color = (hex_color or "#FFFFFF").lstrip("#")
    if len(hex_color) != 6:
        hex_color = "FFFFFF"
    try:
        r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    except ValueError:
        r, g, b = 255, 255, 255
    alpha = max(0, min(255, int(round((1.0 - max(0.0, min(1.0, opacity))) * 255))))
    return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"


def ass_force_style(style: SubtitleStyle, video_h: float = 1080.0) -> str:
    """Convert a SubtitleStyle to the libass ``force_style`` string for FFmpeg."""
    font_size = max(8, int(round(style.font_size * (video_h / 1080.0))))
    align = ASS_ALIGNMENT.get((style.align_h, style.position_v), 2)
    style_int = 3 if style.border_style == 3 or style.back_opacity > 0.05 else 1
    parts = [
        f"FontName={style.font_family}",
        f"FontSize={font_size}",
        f"PrimaryColour={_hex_to_ass_color(style.text_color, style.text_opacity)}",
        f"OutlineColour={_hex_to_ass_color(style.outline_color, 1.0)}",
        f"BackColour={_hex_to_ass_color(style.back_color, style.back_opacity)}",
        f"Bold={'1' if style.bold else '0'}",
        f"Italic={'1' if style.italic else '0'}",
        f"Underline={'1' if style.underline else '0'}",
        f"Outline={max(0.0, style.outline_thickness):.1f}",
        f"Shadow={max(0.0, style.shadow_strength):.1f}",
        f"Spacing={max(0.0, style.char_spacing):.1f}",
        f"Alignment={align}",
        f"MarginV={max(0, int(round(style.margin_v / 100.0 * video_h)))}",
        f"MarginL={max(0, int(round(style.margin_h / 100.0 * 1920)))}",
        f"MarginR={max(0, int(round(style.margin_h / 100.0 * 1920)))}",
        f"BorderStyle={style_int}",
    ]
    if style.shadow_color.lower() not in ("#000000", "#000"):
        parts.append(f"ShadowColour={_hex_to_ass_color(style.shadow_color, 1.0)}")
    return ",".join(parts)


def studio_dict_for_project() -> dict[str, Any]:
    """Initial studio section for a fresh project (all builtin presets)."""
    styles = [s.to_dict() for s in default_presets()]
    return {
        "styles": styles,
        "active_style_id": "classic",
        "enabled": True,
    }
