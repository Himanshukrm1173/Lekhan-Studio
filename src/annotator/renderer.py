"""Stage 5: Incremental Skia Surface Cache Renderer & FFmpeg VideoToolbox/x264 Muxer."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import skia

from annotator.config import Settings
from annotator.ink.glyphs import InkStroke
from annotator.ink.solver import ResolvedScene
from annotator.schema import BBox


def _hex_to_skia_color(hex_color: str, alpha: float = 1.0) -> int:
    c = hex_color.lstrip("#")
    if len(c) != 6:
        return skia.ColorSetARGB(int(alpha * 255), 22, 25, 37)
    r = int(c[0:2], 16)
    g = int(c[2:4], 16)
    b = int(c[4:6], 16)
    a = max(0, min(255, int(round(alpha * 255))))
    return skia.ColorSetARGB(a, r, g, b)


def _ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _slice_points_by_progress(stroke: InkStroke, progress: float) -> list[tuple[float, float]]:
    if progress >= 1.0 or len(stroke.points) < 2 or stroke.total_length <= 0.0:
        return stroke.points
    if progress <= 0.0:
        return []

    target_len = stroke.total_length * progress
    out: list[tuple[float, float]] = [stroke.points[0]]
    for i in range(1, len(stroke.points)):
        d_prev = stroke.cum_lengths[i - 1]
        d_cur = stroke.cum_lengths[i]
        if d_cur <= target_len:
            out.append(stroke.points[i])
        else:
            seg_len = max(1e-6, d_cur - d_prev)
            frac = max(0.0, min(1.0, (target_len - d_prev) / seg_len))
            px = stroke.points[i - 1][0] + frac * (stroke.points[i][0] - stroke.points[i - 1][0])
            py = stroke.points[i - 1][1] + frac * (stroke.points[i][1] - stroke.points[i - 1][1])
            out.append((px, py))
            break
    return out


def _points_to_smooth_path(pts: list[tuple[float, float]]) -> skia.Path:
    path = skia.Path()
    if len(pts) < 2:
        return path
    path.moveTo(pts[0][0], pts[0][1])
    if len(pts) == 2:
        path.lineTo(pts[1][0], pts[1][1])
        return path
    # Quadratic midpoint spline for curves, while preserving sharp corners (> ~55 deg turn)
    for i in range(1, len(pts) - 1):
        v1x, v1y = pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]
        v2x, v2y = pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]
        m1, m2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        is_corner = False
        if m1 > 1e-4 and m2 > 1e-4:
            cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (m1 * m2)))
            if cos_a < 0.55:
                is_corner = True
        if is_corner:
            path.lineTo(pts[i][0], pts[i][1])
        else:
            mx = 0.5 * (pts[i][0] + pts[i + 1][0])
            my = 0.5 * (pts[i][1] + pts[i + 1][1])
            path.quadTo(pts[i][0], pts[i][1], mx, my)
    path.lineTo(pts[-1][0], pts[-1][1])
    return path


def _draw_stroke(
    canvas: skia.Canvas,
    stroke: InkStroke,
    pts: list[tuple[float, float]],
    is_dark_bg: bool = False,
    alpha_mult: float = 1.0,
) -> None:
    if len(pts) < 2 or alpha_mult <= 0.01:
        return
    paint = skia.Paint(
        AntiAlias=True,
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=stroke.width,
        StrokeCap=skia.Paint.kRound_Cap,
        StrokeJoin=skia.Paint.kRound_Join,
        Color=_hex_to_skia_color(stroke.color, stroke.alpha * alpha_mult),
    )
    if stroke.is_highlighter:
        paint.setBlendMode(skia.BlendMode.kScreen if is_dark_bg else skia.BlendMode.kMultiply)
    canvas.drawPath(_points_to_smooth_path(pts), paint)


def _draw_pen_cursor(canvas: skia.Canvas, tip: tuple[float, float], accent_hex: str) -> None:
    x, y = tip
    halo = skia.Paint(
        AntiAlias=True,
        Style=skia.Paint.kFill_Style,
        Color=_hex_to_skia_color(accent_hex, 0.28),
    )
    core = skia.Paint(
        AntiAlias=True,
        Style=skia.Paint.kFill_Style,
        Color=_hex_to_skia_color(accent_hex, 0.92),
    )
    canvas.drawCircle(x, y, 8.5, halo)
    canvas.drawCircle(x, y, 3.8, core)


def _load_slide_rgba(image_path: Path) -> tuple[np.ndarray, int, int, bool]:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")
    h, w = bgr.shape[:2]
    # Ensure even dimensions for H.264 yuv420p encoding
    ew, eh = w & ~1, h & ~1
    if ew != w or eh != h:
        bgr = cv2.resize(bgr, (ew, eh), interpolation=cv2.INTER_AREA)
    gray_med = float(np.median(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))
    is_dark = gray_med < 135.0
    rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
    return np.ascontiguousarray(rgba, dtype=np.uint8), ew, eh, is_dark


def snapshot_pixels(image_path: Path, scene: ResolvedScene, t_sec: float) -> np.ndarray:
    """Return a cue-free BGR reference frame in slide coordinates."""
    rgba, w, h, is_dark = _load_slide_rgba(image_path)
    bg_img = skia.Image.fromarray(rgba, colorType=skia.kRGBA_8888_ColorType)
    surface = skia.Surface(w, h)
    canvas = surface.getCanvas()
    canvas.drawImage(bg_img, 0, 0)

    for diagram in scene.diagrams:
        if diagram.start_time <= t_sec:
            overlay = skia.Image.fromarray(diagram.rgba, colorType=skia.kRGBA_8888_ColorType)
            canvas.drawImage(overlay, diagram.bounds.x1, diagram.bounds.y1)

    for st in scene.strokes:
        if st.start_time > t_sec:
            continue
        if st.erase_time is not None and t_sec >= st.erase_time:
            continue
        if st.end_time <= t_sec:
            _draw_stroke(canvas, st, st.points, is_dark)
        else:
            prog = _ease_in_out((t_sec - st.start_time) / max(1e-4, st.end_time - st.start_time))
            pts = _slice_points_by_progress(st, prog)
            _draw_stroke(canvas, st, pts, is_dark)

    out_arr = surface.toarray(colorType=skia.kRGBA_8888_ColorType)
    return cv2.cvtColor(out_arr, cv2.COLOR_RGBA2BGR)


def render_snapshot(
    image_path: Path, scene: ResolvedScene, t_sec: float, out_path: Path,
    crop_bbox: Optional[BBox] = None,
) -> Path:
    """Write the reference frame, optionally cropped for visual readback."""
    bgr_out = snapshot_pixels(image_path, scene, t_sec)
    h, w = bgr_out.shape[:2]
    if crop_bbox is not None:
        x1 = max(0, int(crop_bbox.x1))
        y1 = max(0, int(crop_bbox.y1))
        x2 = min(w, int(crop_bbox.x2))
        y2 = min(h, int(crop_bbox.y2))
        if x2 > x1 + 10 and y2 > y1 + 10:
            bgr_out = bgr_out[y1:y2, x1:x2]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), bgr_out)
    return out_path


def _spawn_ffmpeg(
    w: int,
    h: int,
    fps: int,
    master_wav: Path,
    output_mp4: Path,
    use_videotoolbox: bool,
) -> subprocess.Popen:
    vcodec_args = (
        ["-c:v", "h264_videotoolbox", "-q:v", "62"]
        if use_videotoolbox
        else ["-c:v", "libx264", "-preset", "fast", "-crf", "18"]
    )
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        str(master_wav),
        "-fps_mode",
        "cfr",
        "-r",
        str(fps),
        *vcodec_args,
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def render_video_mp4(
    image_path: Path,
    master_wav: Path,
    scene: ResolvedScene,
    duration_sec: float,
    output_mp4: Path,
    settings: Settings,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Path:
    """Stream incremental Skia frames into FFmpeg and mux with zero-offset master WAV."""
    rgba, slide_w, slide_h, is_dark = _load_slide_rgba(image_path)
    h = int(settings.output_height)
    w = h * 16 // 9
    scale = min(w / slide_w, h / slide_h)
    offset_x = (w - slide_w * scale) / 2
    offset_y = (h - slide_h * scale) / 2
    slide_rect = skia.Rect.MakeWH(slide_w, slide_h)
    sampling = skia.SamplingOptions(skia.FilterMode.kLinear)
    bg_img = skia.Image.fromarray(rgba, colorType=skia.kRGBA_8888_ColorType)
    fps = settings.output_fps
    total_frames = max(1, int(math.ceil(duration_sec * fps)))

    # Sort strokes by start_time for clean incremental caching
    ordered = sorted(scene.strokes, key=lambda s: (s.start_time, s.end_time))
    diagrams = [
        (diagram, skia.Image.fromarray(diagram.rgba, colorType=skia.kRGBA_8888_ColorType))
        for diagram in scene.diagrams
    ]

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Try hardware-accelerated h264_videotoolbox first if enabled, fallback to libx264 cleanly
    attempts = [True, False] if settings.use_videotoolbox else [False]
    last_err = ""

    for vt in attempts:
        completed_surface = skia.Surface(w, h)
        completed_canvas = completed_surface.getCanvas()
        completed_canvas.clear(skia.ColorBLACK)
        completed_canvas.translate(offset_x, offset_y)
        completed_canvas.scale(scale, scale)
        completed_canvas.clipRect(slide_rect)
        completed_canvas.drawImageRect(bg_img, slide_rect, sampling)
        cached_snap = completed_surface.makeImageSnapshot()

        frame_surface = skia.Surface(w, h)
        frame_canvas = frame_surface.getCanvas()

        committed_flags = [False] * len(ordered)
        erased_flags = [False] * len(ordered)
        visible_diagram_count = 0
        proc = _spawn_ffmpeg(w, h, fps, master_wav, output_mp4, use_videotoolbox=vt)
        assert proc.stdin is not None

        try:
            for f_idx in range(total_frames):
                t = f_idx / float(fps)
                newly_committed = False
                visible_diagrams = [(diagram, overlay) for diagram, overlay in diagrams if diagram.start_time <= t]
                need_rebuild = len(visible_diagrams) != visible_diagram_count
                visible_diagram_count = len(visible_diagrams)

                for i, st in enumerate(ordered):
                    if st.erase_time is not None and not erased_flags[i] and st.erase_time <= t:
                        erased_flags[i] = True
                        if committed_flags[i]:
                            need_rebuild = True
                    if (
                        not committed_flags[i]
                        and not erased_flags[i]
                        and st.end_time <= t
                        and (st.erase_time is None or t < st.erase_time)
                    ):
                        _draw_stroke(completed_canvas, st, st.points, is_dark)
                        committed_flags[i] = True
                        newly_committed = True

                if need_rebuild:
                    completed_canvas.drawImageRect(bg_img, slide_rect, sampling)
                    for diagram, overlay in visible_diagrams:
                        completed_canvas.drawImage(overlay, diagram.bounds.x1, diagram.bounds.y1, sampling)
                    for i, st in enumerate(ordered):
                        if committed_flags[i] and not erased_flags[i]:
                            _draw_stroke(completed_canvas, st, st.points, is_dark)
                    cached_snap = completed_surface.makeImageSnapshot()
                elif newly_committed:
                    cached_snap = completed_surface.makeImageSnapshot()

                frame_canvas.drawImage(cached_snap, 0, 0)
                frame_canvas.save()
                frame_canvas.translate(offset_x, offset_y)
                frame_canvas.scale(scale, scale)
                frame_canvas.clipRect(slide_rect)

                pen_tip: Optional[tuple[float, float]] = None
                pen_color = "#C92A2A"
                for i, st in enumerate(ordered):
                    if committed_flags[i] or erased_flags[i]:
                        continue
                    if st.start_time > t:
                        continue
                    prog = _ease_in_out((t - st.start_time) / max(1e-4, st.end_time - st.start_time))
                    pts = _slice_points_by_progress(st, prog)
                    if len(pts) >= 2:
                        _draw_stroke(frame_canvas, st, pts, is_dark)
                        if not st.is_highlighter:
                            pen_tip = pts[-1]
                            pen_color = st.color

                if settings.enable_pen_cursor and pen_tip is not None:
                    _draw_pen_cursor(frame_canvas, pen_tip, pen_color)
                frame_canvas.restore()

                arr = frame_surface.toarray(colorType=skia.kRGBA_8888_ColorType)
                proc.stdin.write(arr.tobytes())

                if progress_cb and (f_idx % max(1, fps) == 0 or f_idx == total_frames - 1):
                    progress_cb((f_idx + 1) / float(total_frames))

            proc.stdin.close()
            stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            ret = proc.wait()
            if ret == 0 and output_mp4.exists() and output_mp4.stat().st_size > 1000:
                return output_mp4
            last_err = stderr_out
        except BrokenPipeError:
            last_err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else "Broken pipe"
            proc.wait()

    raise RuntimeError(f"FFmpeg video encoding failed: {last_err}")
