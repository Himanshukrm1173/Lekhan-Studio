"""Single-line Catmull-Rom smoothed Bezier handwriting glyph engine + Unicode/Devanagari fallback."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
from HersheyFonts import HersheyFonts

from annotator.schema import BBox


@dataclass
class InkStroke:
    """A single continuous stylus stroke in canvas pixel coordinates."""

    points: list[tuple[float, float]]
    color: str
    width: float
    alpha: float = 1.0
    is_highlighter: bool = False
    dashed: bool = False
    start_time: float = 0.0
    end_time: float = 1.0
    erase_time: Optional[float] = None
    event_id: str = ""
    cum_lengths: list[float] = field(default_factory=list, repr=False)
    total_length: float = 0.0
    fraction_part: str = ""
    math_glyph: str = ""

    def __post_init__(self) -> None:
        self.recompute_lengths()

    def recompute_lengths(self) -> None:
        if len(self.points) < 2:
            self.cum_lengths = [0.0] * len(self.points)
            self.total_length = 0.0
            return
        dists = [0.0]
        acc = 0.0
        for i in range(1, len(self.points)):
            dx = self.points[i][0] - self.points[i - 1][0]
            dy = self.points[i][1] - self.points[i - 1][1]
            acc += math.hypot(dx, dy)
            dists.append(acc)
        self.cum_lengths = dists
        self.total_length = acc

    def bbox(self) -> BBox:
        if not self.points:
            return BBox(x1=0.0, y1=0.0, x2=0.0, y2=0.0)
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        pad = self.width * 0.5
        return BBox(x1=min(xs) - pad, y1=min(ys) - pad, x2=max(xs) + pad, y2=max(ys) + pad)


# ---------------------------------------------------------------------------
# Custom clean single-line symbol strokes (normalized box: x in [0, 1], y in [-1, 0.25], baseline at y=0)
# ---------------------------------------------------------------------------
CUSTOM_SYMBOLS: dict[str, tuple[list[list[tuple[float, float]]], float]] = {
    "⇒": (
        [
            [(0.06, -0.44), (0.82, -0.44)],
            [(0.06, -0.24), (0.82, -0.24)],
            [(0.62, -0.58), (0.94, -0.34), (0.62, -0.10)],
        ],
        1.05,
    ),
    "→": (
        [
            [(0.06, -0.34), (0.92, -0.34)],
            [(0.66, -0.52), (0.94, -0.34), (0.66, -0.16)],
        ],
        1.05,
    ),
    "↔": (
        [
            [(0.08, -0.34), (0.92, -0.34)],
            [(0.30, -0.50), (0.06, -0.34), (0.30, -0.18)],
            [(0.70, -0.50), (0.94, -0.34), (0.70, -0.18)],
        ],
        1.05,
    ),
    "×": (
        [
            [(0.14, -0.56), (0.66, -0.06)],
            [(0.66, -0.56), (0.14, -0.06)],
        ],
        0.82,
    ),
    "·": ([[(0.24, -0.34), (0.28, -0.30), (0.24, -0.26), (0.20, -0.30), (0.24, -0.34)]], 0.50),
    "÷": (
        [
            [(0.10, -0.32), (0.74, -0.32)],
            [(0.40, -0.54), (0.44, -0.50), (0.40, -0.46), (0.36, -0.50), (0.40, -0.54)],
            [(0.40, -0.16), (0.44, -0.12), (0.40, -0.08), (0.36, -0.12), (0.40, -0.16)],
        ],
        0.84,
    ),
    "±": (
        [
            [(0.42, -0.64), (0.42, -0.16)],
            [(0.14, -0.40), (0.70, -0.40)],
            [(0.14, -0.04), (0.70, -0.04)],
        ],
        0.84,
    ),
    "≠": (
        [
            [(0.10, -0.44), (0.78, -0.44)],
            [(0.10, -0.22), (0.78, -0.22)],
            [(0.62, -0.64), (0.26, -0.02)],
        ],
        0.88,
    ),
    "≤": (
        [
            [(0.74, -0.64), (0.14, -0.40), (0.74, -0.16)],
            [(0.14, -0.02), (0.74, -0.02)],
        ],
        0.88,
    ),
    "≥": (
        [
            [(0.14, -0.64), (0.74, -0.40), (0.14, -0.16)],
            [(0.14, -0.02), (0.74, -0.02)],
        ],
        0.88,
    ),
    "≈": (
        [
            [(0.08, -0.44), (0.26, -0.52), (0.44, -0.44), (0.62, -0.36), (0.80, -0.44)],
            [(0.08, -0.22), (0.26, -0.30), (0.44, -0.22), (0.62, -0.14), (0.80, -0.22)],
        ],
        0.88,
    ),
    "°": (
        [[(0.24, -0.88), (0.34, -0.84), (0.36, -0.74), (0.26, -0.66), (0.16, -0.70), (0.14, -0.80), (0.24, -0.88)]],
        0.48,
    ),
    "∞": (
        [
            [
                (0.46, -0.32),
                (0.34, -0.48),
                (0.18, -0.48),
                (0.08, -0.34),
                (0.18, -0.18),
                (0.34, -0.18),
                (0.46, -0.32),
                (0.58, -0.48),
                (0.74, -0.48),
                (0.84, -0.34),
                (0.74, -0.18),
                (0.58, -0.18),
                (0.46, -0.32),
            ]
        ],
        0.92,
    ),
    "∝": (
        [
            [
                (0.82, -0.44),
                (0.62, -0.38),
                (0.42, -0.20),
                (0.24, -0.18),
                (0.10, -0.32),
                (0.22, -0.48),
                (0.42, -0.46),
                (0.62, -0.28),
                (0.82, -0.20),
            ]
        ],
        0.90,
    ),
    "√": ([[(0.04, -0.38), (0.18, -0.42), (0.32, 0.04), (0.58, -0.92), (0.72, -0.92)]], 0.76),
    "∫": (
        [[(0.62, -0.95), (0.50, -1.00), (0.42, -0.85), (0.38, -0.35), (0.34, 0.14), (0.24, 0.24), (0.12, 0.18)]],
        0.70,
    ),
    "∑": ([[(0.74, -0.86), (0.14, -0.86), (0.48, -0.42), (0.14, 0.02), (0.76, 0.02)]], 0.86),
    "Δ": ([[(0.44, -0.84), (0.10, 0.0), (0.78, 0.0), (0.44, -0.84)]], 0.88),
    "θ": (
        [
            [(0.42, -0.84), (0.24, -0.78), (0.14, -0.44), (0.20, -0.06), (0.38, 0.02), (0.56, -0.10), (0.64, -0.48), (0.56, -0.78), (0.42, -0.84)],
            [(0.16, -0.42), (0.62, -0.42)],
        ],
        0.76,
    ),
    "π": (
        [
            [(0.08, -0.54), (0.78, -0.54)],
            [(0.28, -0.54), (0.26, -0.14), (0.22, 0.0)],
            [(0.54, -0.54), (0.54, -0.12), (0.60, 0.0), (0.70, -0.04)],
        ],
        0.84,
    ),
    "α": (
        [
            [(0.70, -0.50), (0.54, -0.22), (0.38, -0.02), (0.20, 0.0), (0.10, -0.18), (0.18, -0.44), (0.36, -0.52), (0.52, -0.34), (0.64, -0.04), (0.74, 0.0)],
        ],
        0.82,
    ),
    "β": (
        [
            [(0.20, 0.22), (0.22, -0.68), (0.34, -0.86), (0.52, -0.84), (0.58, -0.68), (0.46, -0.50), (0.30, -0.44), (0.56, -0.36), (0.62, -0.16), (0.48, 0.0), (0.26, -0.02)],
        ],
        0.74,
    ),
    "γ": (
        [
            [(0.08, -0.50), (0.22, -0.48), (0.38, -0.10), (0.40, 0.20), (0.34, 0.22), (0.32, 0.02), (0.54, -0.50)],
        ],
        0.70,
    ),
    "λ": (
        [
            [(0.14, -0.84), (0.26, -0.84), (0.64, 0.0)],
            [(0.40, -0.44), (0.12, 0.0)],
        ],
        0.76,
    ),
    "μ": (
        [
            [(0.18, 0.22), (0.20, -0.52)],
            [(0.20, -0.14), (0.34, 0.0), (0.52, -0.10), (0.56, -0.52)],
            [(0.54, -0.12), (0.60, 0.02), (0.70, -0.02)],
        ],
        0.78,
    ),
    "σ": (
        [
            [(0.74, -0.52), (0.40, -0.52), (0.18, -0.40), (0.14, -0.14), (0.28, 0.0), (0.50, -0.06), (0.56, -0.28), (0.42, -0.50)],
        ],
        0.82,
    ),
    "ω": (
        [
            [(0.14, -0.50), (0.08, -0.18), (0.20, 0.0), (0.36, -0.14), (0.42, -0.34), (0.46, -0.14), (0.62, 0.0), (0.74, -0.18), (0.68, -0.50)],
        ],
        0.84,
    ),
    "Ω": (
        [
            [(0.10, 0.0), (0.30, 0.0), (0.20, -0.24), (0.16, -0.56), (0.34, -0.82), (0.56, -0.82), (0.74, -0.56), (0.70, -0.24), (0.60, 0.0), (0.80, 0.0)],
        ],
        0.90,
    ),
    "Σ": ([[(0.74, -0.86), (0.14, -0.86), (0.48, -0.42), (0.14, 0.02), (0.76, 0.02)]], 0.86),
    "✓": ([[(0.08, -0.34), (0.34, -0.04), (0.92, -0.82)]], 1.00),
    "−": ([[(0.10, -0.32), (0.72, -0.32)]], 0.82),
    "²": ([[(0.12, -0.78), (0.24, -0.88), (0.38, -0.84), (0.36, -0.70), (0.12, -0.52), (0.42, -0.52)]], 0.50),
    "³": ([[(0.12, -0.82), (0.32, -0.88), (0.36, -0.74), (0.20, -0.70), (0.38, -0.62), (0.34, -0.52), (0.12, -0.52)]], 0.50),
}


@lru_cache(maxsize=4)
def _load_hershey_font(font_name: str = "futural") -> HersheyFonts:
    hf = HersheyFonts()
    hf.load_default_font(font_name)
    return hf


def _catmull_rom_subdivide(pts: list[tuple[float, float]], subdivisions: int = 3) -> list[tuple[float, float]]:
    """Smooth curved segments via centripetal Catmull-Rom while preserving sharp corners."""
    if len(pts) < 3:
        return pts
    out: list[tuple[float, float]] = [pts[0]]
    n = len(pts)
    for i in range(n - 1):
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(n - 1, i + 2)]

        # Check turn angle at p1 and p2; keep crisp corners sharp (e.g. '4', '7', 'A', '=')
        sharp = False
        if 0 < i < n - 1:
            v1 = (p1[0] - p0[0], p1[1] - p0[1])
            v2 = (p2[0] - p1[0], p2[1] - p1[1])
            m1, m2 = math.hypot(*v1), math.hypot(*v2)
            if m1 > 1e-4 and m2 > 1e-4:
                cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (m1 * m2)))
                if cos_a < 0.35:  # sharp corner > ~70 deg turn
                    sharp = True

        if sharp or math.hypot(p2[0] - p1[0], p2[1] - p1[1]) < 1e-4:
            out.append(p2)
            continue

        for s in range(1, subdivisions + 1):
            t = s / float(subdivisions)
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    return out


@lru_cache(maxsize=1)
def _find_unicode_font_path() -> Optional[Path]:
    candidates = [
        Path("/System/Library/Fonts/Kohinoor.ttc"),
        Path("/System/Library/Fonts/Supplemental/DevanagariMT.ttc"),
        Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
        Path("/System/Library/Fonts/Helvetica.ttc"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _fonttools_glyph_strokes(ch: str) -> Optional[tuple[list[list[tuple[float, float]]], float]]:
    """Fallback vector contour stroke extractor via fontTools for Devanagari / rare Unicode."""
    font_path = _find_unicode_font_path()
    if font_path is None:
        return None
    try:
        from fontTools.pens.recordingPen import RecordingPen
        from fontTools.ttLib import TTFont

        tt = TTFont(str(font_path), fontNumber=0)
        cmap = tt.getBestCmap()
        if not cmap or ord(ch) not in cmap:
            return None
        glyph_name = cmap[ord(ch)]
        glyph_set = tt.getGlyphSet()
        pen = RecordingPen()
        glyph_set[glyph_name].draw(pen)
        upem = float(tt["head"].unitsPerEm or 1000)
        adv_raw = float(glyph_set[glyph_name].width or upem * 0.6)
        scale = 1.0 / upem

        strokes: list[list[tuple[float, float]]] = []
        cur: list[tuple[float, float]] = []
        for op, args in pen.value:
            if op == "moveTo":
                if len(cur) >= 2:
                    strokes.append(cur)
                pt = args[0]
                cur = [(pt[0] * scale, -pt[1] * scale)]
            elif op == "lineTo":
                pt = args[0]
                cur.append((pt[0] * scale, -pt[1] * scale))
            elif op in ("qCurveTo", "curveTo"):
                pt = args[-1]
                cur.append((pt[0] * scale, -pt[1] * scale))
            elif op == "closePath":
                if cur:
                    cur.append(cur[0])
                    if len(cur) >= 2:
                        strokes.append(cur)
                cur = []
        if len(cur) >= 2:
            strokes.append(cur)
        return strokes, max(0.35, adv_raw * scale)
    except Exception:
        return None


def get_glyph_strokes(
    ch: str,
    italic: bool = False,
) -> tuple[list[list[tuple[float, float]]], float]:
    """Return normalized strokes (baseline y=0, cap height ~0.85) and advance width."""
    if ch == " ":
        return [], 0.38

    if ch in CUSTOM_SYMBOLS:
        raw_strokes, adv = CUSTOM_SYMBOLS[ch]
        strokes = [_catmull_rom_subdivide(st, 2) for st in raw_strokes]
        return strokes, adv

    # ASCII 33..126 via Hershey futural (clean legible stylus sans)
    if 33 <= ord(ch) <= 126:
        hf = _load_hershey_font("futural")
        hf_strokes = list(hf.strokes_for_text(ch))
        if hf_strokes:
            # Hershey futural baseline sits around y=+9, cap top around y=-12 (height ~21 units)
            scale = 1.0 / 24.0
            norm_strokes: list[list[tuple[float, float]]] = []
            min_x = 1e9
            max_x = -1e9
            for st in hf_strokes:
                pts = []
                for px, py in st:
                    nx = float(px) * scale
                    ny = (float(py) - 9.0) * scale  # baseline at 0
                    if italic:
                        nx += -ny * 0.14
                    min_x = min(min_x, nx)
                    max_x = max(max_x, nx)
                    pts.append((nx, ny))
                norm_strokes.append(_catmull_rom_subdivide(pts, 2))
            if min_x < 1e8:
                # Left-align cleanly with small natural bearing
                shift_x = 0.05 - min_x
                norm_strokes = [[(px + shift_x, py) for px, py in st] for st in norm_strokes]
                adv = max(0.30, (max_x - min_x) + 0.14)
                return norm_strokes, adv

    ft_res = _fonttools_glyph_strokes(ch)
    if ft_res is not None:
        return ft_res

    # Final safe placeholder (small middle dot) so pipeline never crashes
    return [[(0.20, -0.35), (0.28, -0.35)]], 0.45


def text_to_ink_strokes(
    text: str,
    x: float,
    y_baseline: float,
    font_size: float,
    color: str,
    stroke_width: float,
    italic_single_letters: bool = False,
    seed: int = 42,
    event_id: str = "",
) -> tuple[list[InkStroke], BBox, float]:
    """Convert plain text or symbol run into humanized InkStrokes starting at (x, y_baseline)."""
    rng = random.Random(seed)
    cx = x
    out: list[InkStroke] = []
    min_x, min_y, max_x, max_y = x, y_baseline - font_size * 0.85, x, y_baseline + font_size * 0.15

    for idx, ch in enumerate(text):
        is_italic = italic_single_letters and ch.isalpha() and len(text.strip()) <= 2
        glyph_st, adv = get_glyph_strokes(ch, italic=is_italic)

        # Subtle natural stylus micro-variations
        jitter_y = rng.uniform(-0.025, 0.025) * font_size
        scale_var = rng.uniform(0.96, 1.04) * font_size
        rot = rng.uniform(-0.028, 0.028)  # ~ +-1.6 deg
        cos_r, sin_r = math.cos(rot), math.sin(rot)
        pivot_x = adv * 0.4 * scale_var

        for st in glyph_st:
            pts: list[tuple[float, float]] = []
            for gx, gy in st:
                lx = gx * scale_var
                ly = gy * scale_var
                dx = lx - pivot_x
                rx = cx + pivot_x + (dx * cos_r - ly * sin_r)
                ry = y_baseline + jitter_y + (dx * sin_r + ly * cos_r)
                min_x = min(min_x, rx)
                min_y = min(min_y, ry)
                max_x = max(max_x, rx)
                max_y = max(max_y, ry)
                pts.append((rx, ry))
            if len(pts) >= 2:
                out.append(
                    InkStroke(
                        points=pts,
                        color=color,
                        width=stroke_width,
                        event_id=event_id,
                    )
                )
        cx += adv * font_size * rng.uniform(0.97, 1.03)

    bbox = BBox(
        x1=min_x - stroke_width,
        y1=min_y - stroke_width,
        x2=max(max_x + stroke_width, cx),
        y2=max_y + stroke_width,
    )
    return out, bbox, cx
