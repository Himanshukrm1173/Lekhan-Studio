"""Parametric Rough.js-style hand-drawn diagram and chart synthesizer."""

from __future__ import annotations

import math
import random
from typing import Optional

import numpy as np
import sympy as sp

from annotator.safe_math import parse_math

from annotator.ink.glyphs import InkStroke, _catmull_rom_subdivide, text_to_ink_strokes
from annotator.ink.math_layout import layout_math_expression
from annotator.schema import BBox, ColorPalette, DiagramPrimitive, DiagramSpec


def _palette_color(palette: ColorPalette, role: str) -> str:
    mapping = {
        "primary": palette.primary_ink,
        "formula": palette.formula_ink,
        "accent": palette.accent_ink,
        "success": palette.success_ink,
        "diagram": palette.diagram_ink,
        "muted": palette.muted_ink,
        "highlight": palette.highlight_fill,
    }
    return mapping.get(role, palette.diagram_ink)


def _rough_line(
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str,
    width: float,
    rng: random.Random,
    dashed: bool = False,
    bow: float = 1.2,
    double_pass: bool = False,
    event_id: str = "",
) -> list[InkStroke]:
    """Generate a subtly bowed, hand-drawn line (or dashed line) between p1 and p2."""
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return []

    if dashed:
        dash_len = max(8.0, min(14.0, dist * 0.08))
        gap_len = dash_len * 0.65
        ux, uy = dx / dist, dy / dist
        strokes: list[InkStroke] = []
        pos = 0.0
        while pos < dist:
            seg_end = min(dist, pos + dash_len)
            sx = x1 + ux * pos + rng.uniform(-0.6, 0.6)
            sy = y1 + uy * pos + rng.uniform(-0.6, 0.6)
            ex = x1 + ux * seg_end + rng.uniform(-0.6, 0.6)
            ey = y1 + uy * seg_end + rng.uniform(-0.6, 0.6)
            strokes.append(InkStroke(points=[(sx, sy), (ex, ey)], color=color, width=width, dashed=True, event_id=event_id))
            pos += dash_len + gap_len
        return strokes

    nx, ny = -dy / dist, dx / dist
    mid_offset = rng.uniform(-bow, bow) * min(3.0, dist * 0.025)
    mx = (x1 + x2) * 0.5 + nx * mid_offset
    my = (y1 + y2) * 0.5 + ny * mid_offset
    pts = _catmull_rom_subdivide(
        [
            (x1 + rng.uniform(-0.7, 0.7), y1 + rng.uniform(-0.7, 0.7)),
            (mx, my),
            (x2 + rng.uniform(-0.7, 0.7), y2 + rng.uniform(-0.7, 0.7)),
        ],
        subdivisions=3,
    )
    out = [InkStroke(points=pts, color=color, width=width, event_id=event_id)]
    if double_pass:
        mid_offset2 = rng.uniform(-bow, bow) * min(2.5, dist * 0.02)
        pts2 = _catmull_rom_subdivide(
            [
                (x1 + rng.uniform(-1.0, 1.0), y1 + rng.uniform(-1.0, 1.0)),
                ((x1 + x2) * 0.5 + nx * mid_offset2, (y1 + y2) * 0.5 + ny * mid_offset2),
                (x2 + rng.uniform(-1.0, 1.0), y2 + rng.uniform(-1.0, 1.0)),
            ],
            subdivisions=2,
        )
        out.append(InkStroke(points=pts2, color=color, width=max(1.2, width * 0.7), alpha=0.55, event_id=event_id))
    return out


def _rough_arrow(
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str,
    width: float,
    rng: random.Random,
    head_len: float = 10.0,
    event_id: str = "",
) -> list[InkStroke]:
    strokes = _rough_line(p1, p2, color, width, rng, event_id=event_id)
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 4.0:
        return strokes
    ang = math.atan2(dy, dx)
    a1 = ang + math.pi * 0.80
    a2 = ang - math.pi * 0.80
    hl = min(head_len, dist * 0.35)
    h1 = (p2[0] + hl * math.cos(a1), p2[1] + hl * math.sin(a1))
    h2 = (p2[0] + hl * math.cos(a2), p2[1] + hl * math.sin(a2))
    strokes.append(InkStroke(points=[h1, p2, h2], color=color, width=width, event_id=event_id))
    return strokes


def _rough_circle_arc(
    cx: float,
    cy: float,
    r: float,
    start_deg: float,
    end_deg: float,
    color: str,
    width: float,
    rng: random.Random,
    steps: int = 28,
    event_id: str = "",
) -> list[InkStroke]:
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / float(steps)
        deg = start_deg + (end_deg - start_deg) * t
        rad = math.radians(deg)
        jitter = 1.0 + rng.uniform(-0.022, 0.022)
        pts.append((cx + r * jitter * math.cos(rad), cy + r * jitter * math.sin(rad)))
    return [InkStroke(points=_catmull_rom_subdivide(pts, 2), color=color, width=width, event_id=event_id)]


def _safe_eval_expr(expr: str, xs: np.ndarray) -> Optional[np.ndarray]:
    """Safely evaluate 1D math expression f(x) or f(t) using SymPy lambdify."""
    if not expr.strip():
        return None
    cleaned = expr.replace("^", "**").replace("−", "-").strip()
    try:
        x_sym, t_sym = sp.symbols("x t")
        parsed = parse_math(cleaned, allow_equation=False)
        if parsed is None or not parsed.free_symbols <= {x_sym, t_sym} or len(parsed.free_symbols) > 1:
            return None
        free = parsed.free_symbols
        var = t_sym if (t_sym in free and x_sym not in free) else x_sym
        fn = sp.lambdify(var, parsed, modules=["numpy"])
        vals = np.asarray(fn(xs), dtype=np.float64)
        if vals.ndim == 0:
            vals = np.full_like(xs, float(vals))
        return vals
    except Exception:
        return None


def _draw_label(
    text: str,
    x: float,
    y: float,
    font_size: float,
    color: str,
    width: float,
    pos_hint: str,
    rng: random.Random,
    event_id: str,
) -> list[InkStroke]:
    if not text:
        return []
    # Estimate width to center/align cleanly
    est_w = len(text) * font_size * 0.48
    ox, oy = x + 6.0, y - 6.0
    if pos_hint == "top":
        ox, oy = x - est_w * 0.5, y - font_size * 0.65
    elif pos_hint == "bottom":
        ox, oy = x - est_w * 0.5, y + font_size * 1.05
    elif pos_hint == "left":
        ox, oy = x - est_w - 8.0, y + font_size * 0.3
    elif pos_hint == "right":
        ox, oy = x + 8.0, y + font_size * 0.3
    elif pos_hint == "top_right":
        ox, oy = x + 6.0, y - font_size * 0.55
    elif pos_hint == "bottom_right":
        ox, oy = x + 6.0, y + font_size * 0.95

    if "\\" in text or "^" in text or "_" in text:
        st, _ = layout_math_expression(text, ox, oy, font_size, color, max(1.4, width * 0.8), rng.randint(1, 9999), event_id)
        return st
    st, _, _ = text_to_ink_strokes(text, ox, oy, font_size, color, max(1.4, width * 0.8), seed=rng.randint(1, 9999), event_id=event_id)
    return st


def render_diagram_spec(
    spec: DiagramSpec,
    zone: BBox,
    palette: ColorPalette,
    base_stroke_width: float = 2.4,
    seed: int = 77,
    event_id: str = "",
) -> tuple[list[InkStroke], BBox]:
    """Convert DiagramSpec into humanized Rough-Skia InkStrokes fitted cleanly inside `zone`."""
    rng = random.Random(seed)
    strokes: list[InkStroke] = []

    pad_x = max(18.0, zone.width * 0.08)
    pad_y = max(20.0, zone.height * 0.10)
    title_offset = 0.0
    label_fs = max(13.0, min(19.0, zone.height * 0.055))

    if spec.title:
        st, _, _ = text_to_ink_strokes(
            spec.title,
            zone.x1 + pad_x * 0.5,
            zone.y1 + label_fs + 4.0,
            label_fs * 1.05,
            palette.primary_ink,
            max(1.6, base_stroke_width * 0.85),
            seed=seed,
            event_id=event_id,
        )
        strokes.extend(st)
        title_offset = label_fs + 16.0

    inner = BBox(
        x1=zone.x1 + pad_x,
        y1=zone.y1 + pad_y + title_offset,
        x2=zone.x2 - pad_x,
        y2=zone.y2 - pad_y,
    )
    if inner.width < 40 or inner.height < 40:
        inner = zone

    # Discover data coordinate bounds if `axes` primitive exists
    x_min, x_max = -1.0, 6.0
    y_min, y_max = -1.0, 6.0
    for prim in spec.primitives:
        if prim.kind == "axes":
            if prim.x_range and len(prim.x_range) == 2 and prim.x_range[1] > prim.x_range[0]:
                x_min, x_max = float(prim.x_range[0]), float(prim.x_range[1])
            if prim.y_range and len(prim.y_range) == 2 and prim.y_range[1] > prim.y_range[0]:
                y_min, y_max = float(prim.y_range[0]), float(prim.y_range[1])
            break

    def to_px(px: float, py: float, space: str) -> tuple[float, float]:
        if space == "data":
            nx = (px - x_min) / max(1e-6, (x_max - x_min))
            ny = (py - y_min) / max(1e-6, (y_max - y_min))
            return inner.x1 + nx * inner.width, inner.y2 - ny * inner.height
        return inner.x1 + px * inner.width, inner.y1 + py * inner.height

    for prim in spec.primitives:
        col = _palette_color(palette, prim.color_role)
        sw = base_stroke_width

        if prim.kind == "axes":
            # Draw y-axis (at x=0 if inside range, else left edge) & x-axis (at y=0 if inside range, else bottom)
            x0_val = 0.0 if x_min <= 0.0 <= x_max else x_min
            y0_val = 0.0 if y_min <= 0.0 <= y_max else y_min
            ax_x1, ax_y1 = to_px(x_min, y0_val, "data")
            ax_x2, ax_y2 = to_px(x_max, y0_val, "data")
            ay_x1, ay_y1 = to_px(x0_val, y_min, "data")
            ay_x2, ay_y2 = to_px(x0_val, y_max, "data")

            if prim.show_grid:
                for gx in range(int(math.ceil(x_min)), int(math.floor(x_max)) + 1):
                    gp1 = to_px(float(gx), y_min, "data")
                    gp2 = to_px(float(gx), y_max, "data")
                    strokes.extend(_rough_line(gp1, gp2, palette.grid_ink, 1.0, rng, dashed=True, event_id=event_id))
                for gy in range(int(math.ceil(y_min)), int(math.floor(y_max)) + 1):
                    gp1 = to_px(x_min, float(gy), "data")
                    gp2 = to_px(x_max, float(gy), "data")
                    strokes.extend(_rough_line(gp1, gp2, palette.grid_ink, 1.0, rng, dashed=True, event_id=event_id))

            strokes.extend(_rough_arrow((ax_x1, ax_y1), (ax_x2, ax_y2), palette.primary_ink, sw, rng, event_id=event_id))
            strokes.extend(_rough_arrow((ay_x1, ay_y1), (ay_x2, ay_y2), palette.primary_ink, sw, rng, event_id=event_id))
            strokes.extend(_draw_label(prim.x_label or "x", ax_x2, ax_y2, label_fs, palette.primary_ink, sw, "right", rng, event_id))
            strokes.extend(_draw_label(prim.y_label or "y", ay_x2, ay_y2, label_fs, palette.primary_ink, sw, "top", rng, event_id))
            if x_min <= 0 <= x_max and y_min <= 0 <= y_max:
                ox, oy = to_px(0.0, 0.0, "data")
                strokes.extend(_draw_label("O", ox - 4, oy + 4, label_fs * 0.85, palette.muted_ink, sw, "bottom", rng, event_id))

        elif prim.kind == "plot_curve":
            xr = prim.x_range if (prim.x_range and len(prim.x_range) == 2) else [x_min, x_max]
            xs = np.linspace(float(xr[0]), float(xr[1]), 60)
            ys = _safe_eval_expr(prim.expr, xs)
            if ys is not None:
                pts = []
                for xv, yv in zip(xs, ys):
                    if np.isfinite(yv) and (y_min - 2.0 <= yv <= y_max + 2.0):
                        pts.append(to_px(float(xv), float(yv), "data"))
                if len(pts) >= 2:
                    strokes.append(InkStroke(points=_catmull_rom_subdivide(pts, 2), color=col, width=sw * 1.1, event_id=event_id))
                    if prim.label:
                        mid_pt = pts[len(pts) // 2]
                        strokes.extend(_draw_label(prim.label, mid_pt[0], mid_pt[1], label_fs, col, sw, prim.label_pos, rng, event_id))

        elif prim.kind == "shaded_area":
            xr = prim.x_range if (prim.x_range and len(prim.x_range) == 2) else [x_min, x_max]
            xs = np.linspace(float(xr[0]), float(xr[1]), 14)
            ys = _safe_eval_expr(prim.expr, xs)
            if ys is not None:
                for xv, yv in zip(xs, ys):
                    if np.isfinite(yv):
                        p_base = to_px(float(xv), 0.0, "data")
                        p_top = to_px(float(xv), float(yv), "data")
                        strokes.append(
                            InkStroke(points=[p_base, p_top], color=col, width=max(1.5, sw * 0.7), alpha=0.35, event_id=event_id)
                        )

        elif prim.kind == "point":
            if prim.x is not None and prim.y is not None:
                px, py = to_px(prim.x, prim.y, prim.coord_space)
                strokes.extend(_rough_circle_arc(px, py, 4.5, 0, 360, col, sw * 1.4, rng, steps=12, event_id=event_id))
                strokes.append(InkStroke(points=[(px - 2, py), (px + 2, py)], color=col, width=sw * 1.8, event_id=event_id))
                pt_label = prim.label or (prim.point_labels[0] if prim.point_labels else "")
                if pt_label:
                    pos = prim.label_pos if prim.label_pos != "auto" else "top_right"
                    # Guard against point label crossing the y-axis when point is close to x=0
                    if prim.coord_space == "data" and pos == "left":
                        y_ax_x = to_px(0.0 if x_min <= 0.0 <= x_max else x_min, 0.0, "data")[0]
                        est_w = len(pt_label) * label_fs * 0.48
                        if px - y_ax_x < est_w + 14.0:
                            pos = "bottom"
                    strokes.extend(_draw_label(pt_label, px, py, label_fs, col, sw, pos, rng, event_id))

        elif prim.kind in ("segment", "dashed_line", "vector"):
            if prim.x1 is not None and prim.y1 is not None and prim.x2 is not None and prim.y2 is not None:
                p1 = to_px(prim.x1, prim.y1, prim.coord_space)
                p2 = to_px(prim.x2, prim.y2, prim.coord_space)
                if prim.kind == "vector":
                    strokes.extend(_rough_arrow(p1, p2, col, sw * 1.1, rng, event_id=event_id))
                else:
                    strokes.extend(
                        _rough_line(p1, p2, col, sw, rng, dashed=(prim.kind == "dashed_line" or prim.dashed), event_id=event_id)
                    )
                if prim.label:
                    mx, my = (p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5
                    pos = prim.label_pos if prim.label_pos != "auto" else ("bottom" if abs(p2[1] - p1[1]) < abs(p2[0] - p1[0]) else "right")
                    strokes.extend(_draw_label(prim.label, mx, my, label_fs, col, sw, pos, rng, event_id))

        elif prim.kind in ("triangle", "polygon"):
            if len(prim.points) >= 3:
                px_pts = [to_px(float(p[0]), float(p[1]), prim.coord_space) for p in prim.points]
                for idx in range(len(px_pts)):
                    a = px_pts[idx]
                    b = px_pts[(idx + 1) % len(px_pts)]
                    strokes.extend(_rough_line(a, b, col, sw, rng, double_pass=False, event_id=event_id))
                for idx, lbl in enumerate(prim.point_labels[: len(px_pts)]):
                    if lbl:
                        strokes.extend(_draw_label(lbl, px_pts[idx][0], px_pts[idx][1], label_fs, col, sw, "top_right", rng, event_id))
                if prim.right_angle_vertex_idx is not None and 0 <= prim.right_angle_vertex_idx < len(px_pts):
                    vi = prim.right_angle_vertex_idx
                    v = px_pts[vi]
                    p_prev = px_pts[(vi - 1) % len(px_pts)]
                    p_next = px_pts[(vi + 1) % len(px_pts)]
                    u1 = (p_prev[0] - v[0], p_prev[1] - v[1])
                    u2 = (p_next[0] - v[0], p_next[1] - v[1])
                    m1, m2 = math.hypot(*u1), math.hypot(*u2)
                    if m1 > 1 and m2 > 1:
                        sz = min(14.0, m1 * 0.22, m2 * 0.22)
                        e1 = (v[0] + u1[0] / m1 * sz, v[1] + u1[1] / m1 * sz)
                        e2 = (v[0] + u2[0] / m2 * sz, v[1] + u2[1] / m2 * sz)
                        corner = (e1[0] + u2[0] / m2 * sz, e1[1] + u2[1] / m2 * sz)
                        strokes.append(InkStroke(points=[e1, corner, e2], color=col, width=max(1.5, sw * 0.75), event_id=event_id))

        elif prim.kind == "right_angle":
            if prim.x is not None and prim.y is not None:
                vx, vy = to_px(prim.x, prim.y, prim.coord_space)
                sz = 12.0
                sx = -1.0 if prim.x >= (x_min + x_max) * 0.5 else 1.0
                sy = -1.0 if prim.y >= (y_min + y_max) * 0.5 else 1.0
                p_a = (vx + sx * sz, vy)
                p_b = (vx + sx * sz, vy - sy * sz)
                p_c = (vx, vy - sy * sz)
                strokes.append(InkStroke(points=[p_a, p_b, p_c], color=col, width=max(1.5, sw * 0.75), event_id=event_id))

        elif prim.kind in ("circle", "arc", "angle_arc"):
            if prim.x is not None and prim.y is not None:
                cx, cy = to_px(prim.x, prim.y, prim.coord_space)
                r_px = (prim.radius or 0.18) * min(inner.width, inner.height)
                if prim.coord_space == "data":
                    r_px = (prim.radius or 1.0) * (inner.width / max(1e-6, (x_max - x_min)))
                s_deg = prim.start_deg if prim.start_deg is not None else 0.0
                e_deg = prim.end_deg if prim.end_deg is not None else (65.0 if prim.kind == "angle_arc" else 360.0)
                strokes.extend(_rough_circle_arc(cx, cy, r_px, s_deg, e_deg, col, sw, rng, event_id=event_id))
                if prim.label:
                    mid_rad = math.radians((s_deg + e_deg) * 0.5)
                    strokes.extend(
                        _draw_label(
                            prim.label,
                            cx + (r_px + 10) * math.cos(mid_rad),
                            cy + (r_px + 10) * math.sin(mid_rad),
                            label_fs,
                            col,
                            sw,
                            "right",
                            rng,
                            event_id,
                        )
                    )

        elif prim.kind in ("rect", "block", "flowchart_node"):
            px, py = to_px(prim.x or 0.5, prim.y or 0.5, prim.coord_space)
            rw = (prim.w or 0.24) * inner.width
            rh = (prim.h or 0.16) * inner.height
            x1, y1, x2, y2 = px - rw * 0.5, py - rh * 0.5, px + rw * 0.5, py + rh * 0.5
            ang = math.radians(prim.angle_deg or 0.0)
            ca, sa = math.cos(ang), math.sin(ang)
            corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            rc = [(px + (cx_ - px) * ca - (cy_ - py) * sa, py + (cx_ - px) * sa + (cy_ - py) * ca) for cx_, cy_ in corners]
            for idx in range(4):
                strokes.extend(_rough_line(rc[idx], rc[(idx + 1) % 4], col, sw, rng, event_id=event_id))
            if prim.label:
                strokes.extend(_draw_label(prim.label, px - rw * 0.28, py + label_fs * 0.3, label_fs, col, sw, "right", rng, event_id))

        elif prim.kind == "incline":
            ang = math.radians(max(10.0, min(70.0, prim.angle_deg or 30.0)))
            base_left = to_px(0.12, 0.82, "norm")
            base_right = to_px(0.86, 0.82, "norm")
            run = base_right[0] - base_left[0]
            rise = min(inner.height * 0.62, run * math.tan(ang))
            top_right = (base_right[0], base_left[1] - rise)
            for a, b in [(base_left, base_right), (base_right, top_right), (top_right, base_left)]:
                strokes.extend(_rough_line(a, b, col, sw, rng, event_id=event_id))
            strokes.extend(_rough_circle_arc(base_left[0], base_left[1], 32.0, -math.degrees(ang), 0.0, col, sw * 0.8, rng, event_id=event_id))
            if prim.label:
                strokes.extend(_draw_label(prim.label, base_left[0] + 42, base_left[1] - 10, label_fs, col, sw, "right", rng, event_id))

        elif prim.kind in ("resistor", "spring"):
            p1 = to_px(prim.x1 if prim.x1 is not None else 0.2, prim.y1 if prim.y1 is not None else 0.5, prim.coord_space)
            p2 = to_px(prim.x2 if prim.x2 is not None else 0.8, prim.y2 if prim.y2 is not None else 0.5, prim.coord_space)
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            dist = max(1.0, math.hypot(dx, dy))
            ux, uy = dx / dist, dy / dist
            nx, ny = -uy, ux
            pts = [p1]
            coils = 8
            amp = min(14.0, dist * 0.1)
            for k in range(1, coils):
                t = k / float(coils)
                sign = 1.0 if k % 2 == 1 else -1.0
                pts.append((p1[0] + dx * t + nx * amp * sign, p1[1] + dy * t + ny * amp * sign))
            pts.append(p2)
            strokes.append(InkStroke(points=pts, color=col, width=sw, event_id=event_id))
            if prim.label:
                strokes.extend(_draw_label(prim.label, (p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5 - 14, label_fs, col, sw, "top", rng, event_id))

        elif prim.kind == "battery":
            p1 = to_px(prim.x1 if prim.x1 is not None else 0.35, prim.y1 if prim.y1 is not None else 0.5, prim.coord_space)
            p2 = to_px(prim.x2 if prim.x2 is not None else 0.65, prim.y2 if prim.y2 is not None else 0.5, prim.coord_space)
            mx, my = (p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5
            gap = 8.0
            strokes.extend(_rough_line(p1, (mx - gap, my), col, sw, rng, event_id=event_id))
            strokes.extend(_rough_line((mx + gap, my), p2, col, sw, rng, event_id=event_id))
            strokes.extend(_rough_line((mx - gap, my - 16), (mx - gap, my + 16), col, sw * 1.1, rng, event_id=event_id))
            strokes.extend(_rough_line((mx + gap, my - 9), (mx + gap, my + 9), col, sw * 1.3, rng, event_id=event_id))
            if prim.label:
                strokes.extend(_draw_label(prim.label, mx, my - 18, label_fs, col, sw, "top", rng, event_id))

        elif prim.kind == "pulley":
            px, py = to_px(prim.x or 0.5, prim.y or 0.25, prim.coord_space)
            r_px = (prim.radius or 0.08) * min(inner.width, inner.height)
            strokes.extend(_rough_circle_arc(px, py, r_px, 0, 360, col, sw, rng, event_id=event_id))
            strokes.extend(_rough_circle_arc(px, py, 3.0, 0, 360, col, sw, rng, steps=10, event_id=event_id))

        elif prim.kind in ("lens", "mirror", "light_ray", "wave"):
            if prim.kind in ("lens", "mirror"):
                px, py = to_px(prim.x or 0.5, prim.y or 0.5, prim.coord_space)
                hh = (prim.h or 0.55) * inner.height * 0.5
                strokes.extend(_rough_line((px, py - hh), (px, py + hh), col, sw * 1.2, rng, event_id=event_id))
                strokes.extend(_rough_circle_arc(px - 18, py, hh * 1.05, -55, 55, col, sw, rng, event_id=event_id))
                if prim.kind == "lens":
                    strokes.extend(_rough_circle_arc(px + 18, py, hh * 1.05, 125, 235, col, sw, rng, event_id=event_id))
            elif prim.kind == "light_ray":
                p1 = to_px(prim.x1 or 0.1, prim.y1 or 0.4, prim.coord_space)
                p2 = to_px(prim.x2 or 0.9, prim.y2 or 0.6, prim.coord_space)
                strokes.extend(_rough_arrow(p1, p2, col, sw, rng, event_id=event_id))
            else:
                p1 = to_px(0.08, 0.5, "norm")
                p2 = to_px(0.92, 0.5, "norm")
                xs = np.linspace(p1[0], p2[0], 60)
                amp = inner.height * 0.18
                pts = [(float(xv), p1[1] - amp * math.sin((xv - p1[0]) / max(1.0, p2[0] - p1[0]) * 4 * math.pi)) for xv in xs]
                strokes.append(InkStroke(points=pts, color=col, width=sw, event_id=event_id))

        elif prim.kind == "bar_chart" and prim.values:
            n = len(prim.values)
            vmax = max(1e-6, max(prim.values) * 1.15)
            origin = (inner.x1 + 24, inner.y2 - 20)
            top_y = (origin[0], inner.y1 + 10)
            right_x = (inner.x2 - 10, origin[1])
            strokes.extend(_rough_arrow(origin, top_y, palette.primary_ink, sw, rng, event_id=event_id))
            strokes.extend(_rough_arrow(origin, right_x, palette.primary_ink, sw, rng, event_id=event_id))
            chart_w = right_x[0] - origin[0] - 20
            chart_h = origin[1] - top_y[1] - 14
            slot = chart_w / max(1, n)
            bw = slot * 0.62
            for idx, val in enumerate(prim.values):
                bx1 = origin[0] + 12 + idx * slot
                bx2 = bx1 + bw
                bh = (val / vmax) * chart_h
                by1 = origin[1] - bh
                by2 = origin[1]
                for a, b in [((bx1, by2), (bx1, by1)), ((bx1, by1), (bx2, by1)), ((bx2, by1), (bx2, by2))]:
                    strokes.extend(_rough_line(a, b, col, sw, rng, event_id=event_id))
                lbl = prim.categories[idx] if idx < len(prim.categories) else str(idx + 1)
                strokes.extend(_draw_label(lbl, (bx1 + bx2) * 0.5, by2 + 12, label_fs * 0.85, palette.primary_ink, sw, "bottom", rng, event_id))
                strokes.extend(_draw_label(f"{val:g}", (bx1 + bx2) * 0.5, by1 - 6, label_fs * 0.85, col, sw, "top", rng, event_id))

        elif prim.kind == "pie_chart" and prim.values:
            cx, cy = inner.cx, inner.cy
            r = min(inner.width, inner.height) * 0.36
            total = sum(max(0.0, v) for v in prim.values) or 1.0
            strokes.extend(_rough_circle_arc(cx, cy, r, 0, 360, palette.primary_ink, sw, rng, event_id=event_id))
            ang = 0.0
            for idx, val in enumerate(prim.values):
                sweep = (max(0.0, val) / total) * 360.0
                rad = math.radians(ang)
                strokes.extend(_rough_line((cx, cy), (cx + r * math.cos(rad), cy + r * math.sin(rad)), palette.primary_ink, sw * 0.9, rng, event_id=event_id))
                mid = math.radians(ang + sweep * 0.5)
                lbl = prim.categories[idx] if idx < len(prim.categories) else f"{val:g}"
                strokes.extend(_draw_label(lbl, cx + r * 0.6 * math.cos(mid), cy + r * 0.6 * math.sin(mid), label_fs * 0.85, col, sw, "right", rng, event_id))
                ang += sweep

        elif prim.kind == "number_line":
            mn = prim.x_range[0] if (prim.x_range and len(prim.x_range) == 2) else -5.0
            mx = prim.x_range[1] if (prim.x_range and len(prim.x_range) == 2) else 5.0
            p1 = (inner.x1 + 10, inner.cy)
            p2 = (inner.x2 - 10, inner.cy)
            strokes.extend(_rough_arrow(p1, p2, palette.primary_ink, sw, rng, event_id=event_id))
            marks = prim.marks or [float(k) for k in range(int(mn), int(mx) + 1)]
            for m in marks:
                t = (m - mn) / max(1e-6, (mx - mn))
                tx = p1[0] + t * (p2[0] - p1[0])
                strokes.extend(_rough_line((tx, inner.cy - 8), (tx, inner.cy + 8), col, sw, rng, event_id=event_id))
                strokes.extend(_draw_label(f"{m:g}", tx, inner.cy + 14, label_fs * 0.85, col, sw, "bottom", rng, event_id))

        elif prim.kind == "bezier" and len(prim.points) >= 2:
            px_pts = [to_px(float(p[0]), float(p[1]), prim.coord_space) for p in prim.points]
            if prim.closed and px_pts[0] != px_pts[-1]:
                px_pts.append(px_pts[0])
            strokes.append(
                InkStroke(
                    points=_catmull_rom_subdivide(px_pts, 3),
                    color=col,
                    width=sw,
                    dashed=prim.dashed,
                    event_id=event_id,
                )
            )

    # Compute exact diagram bbox
    if not strokes:
        return [], inner
    all_boxes = [st.bbox() for st in strokes]
    bbox = BBox(
        x1=min(b.x1 for b in all_boxes),
        y1=min(b.y1 for b in all_boxes),
        x2=max(b.x2 for b in all_boxes),
        y2=max(b.y2 for b in all_boxes),
    )
    return strokes, bbox


def rasterize_diagram(strokes: list[InkStroke], bounds: BBox) -> np.ndarray:
    """Render the existing diagram geometry as a transparent Matplotlib overlay."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgba
    from matplotlib.figure import Figure

    dpi = 64
    fig = Figure(figsize=(bounds.width / dpi, bounds.height / dpi), dpi=dpi, facecolor="none")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(bounds.x1, bounds.x2), ylim=(bounds.y2, bounds.y1))
    ax.set_axis_off()
    ax.add_collection(LineCollection(
        [stroke.points for stroke in strokes],
        colors=[to_rgba(stroke.color, stroke.alpha) for stroke in strokes],
        linewidths=[stroke.width * 72 / dpi for stroke in strokes],
        capstyle="round",
        joinstyle="round",
    ), autolim=False)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).copy()
