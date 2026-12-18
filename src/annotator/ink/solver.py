"""Global Pre-Render Spatial & Collision Solver: converts AnnotationPlan into non-overlapping timed InkStrokes."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from annotator.factors import cancellable_factor
from annotator.ink.diagrams import _palette_color, _rough_arrow, _rough_circle_arc, _rough_line, rasterize_diagram, render_diagram_spec
from annotator.ink.glyphs import InkStroke, _catmull_rom_subdivide, text_to_ink_strokes
from annotator.ink.math_layout import layout_math_expression
from annotator.schema import AnnotationEvent, AnnotationPlan, BBox, SlideElement, SlideLayout


@dataclass
class DiagramOverlay:
    bounds: BBox
    start_time: float
    rgba: np.ndarray


@dataclass
class ResolvedScene:
    strokes: list[InkStroke]
    event_boxes: dict[str, BBox] = field(default_factory=dict)
    layout_warnings: list[str] = field(default_factory=list)
    scale_used: float = 1.0
    diagrams: list[DiagramOverlay] = field(default_factory=list)


def _find_target_bbox(ev: AnnotationEvent, elements_by_id: dict[str, SlideElement]) -> Optional[BBox]:
    el = elements_by_id.get(ev.target_element_id or "")
    if el is None:
        return None
    b = el.bbox
    if ev.target_phrase and ev.target_phrase.strip() and el.text:
        orig = el.text
        stripped_chars: list[str] = []
        orig_indices: list[int] = []
        for idx, ch in enumerate(orig):
            if not ch.isspace():
                stripped_chars.append(ch.lower())
                orig_indices.append(idx)
        norm_text = "".join(stripped_chars)
        norm_ph = "".join(ch.lower() for ch in ev.target_phrase if not ch.isspace())
        pos = norm_text.find(norm_ph)
        match_len = len(norm_ph)
        if pos == -1 and len(norm_ph) >= 4:
            anchor = norm_ph[: max(3, min(5, len(norm_ph)))]
            pos = norm_text.find(anchor)
            match_len = max(len(anchor), min(len(norm_text) - max(0, pos), len(norm_ph)))
        if pos != -1 and orig_indices:
            orig_start = orig_indices[pos]
            orig_end = orig_indices[min(len(orig_indices) - 1, pos + match_len - 1)] + 1
            r1 = orig_start / float(len(orig))
            r2 = min(1.0, orig_end / float(len(orig)))
            return BBox(
                x1=b.x1 + r1 * b.width,
                y1=b.y1,
                x2=b.x1 + max(r1 + 0.06, r2) * b.width,
                y2=b.y2,
            )
    return b


def _distribute_event_timing(strokes: list[InkStroke], start_t: float, end_t: float) -> None:
    """Assign start_time/end_time across an event's strokes proportional to arc length."""
    if not strokes:
        return
    dur = max(0.18, end_t - start_t)
    lengths = [max(8.0, st.total_length) for st in strokes]
    total_l = sum(lengths) or 1.0
    cur = start_t
    for st, l_val in zip(strokes, lengths):
        dt = dur * (l_val / total_l)
        st.start_time = round(cur, 4)
        st.end_time = round(cur + dt, 4)
        cur += dt


def _shift_ink_strokes(strokes: list[InkStroke], dx: float, dy: float) -> list[InkStroke]:
    shifted = []
    for st in strokes:
        shifted.append(
            InkStroke(
                points=[(px + dx, py + dy) for px, py in st.points],
                color=st.color,
                width=st.width,
                alpha=st.alpha,
                is_highlighter=st.is_highlighter,
                dashed=st.dashed,
                erase_time=st.erase_time,
                event_id=st.event_id,
                fraction_part=st.fraction_part,
                math_glyph=st.math_glyph,
            )
        )
    return shifted


def _union_bbox(boxes: list[BBox]) -> BBox:
    return BBox(
        x1=min(b.x1 for b in boxes),
        y1=min(b.y1 for b in boxes),
        x2=max(b.x2 for b in boxes),
        y2=max(b.y2 for b in boxes),
    )


def _build_columns(layout: SlideLayout, has_diagram: bool) -> list[BBox]:
    """Construct ordered non-overlapping writing columns from available safe zones."""
    cols: list[BBox] = []
    gap = max(16.0, layout.width * 0.015)
    has_existing_diag = any(el.role == "existing_diagram" for el in layout.elements)

    if has_diagram or has_existing_diag:
        wz = layout.work_zone
        if wz.width >= 580.0:
            mid_x = wz.x1 + wz.width * 0.50
            cols.append(BBox(x1=wz.x1, y1=wz.y1, x2=mid_x - gap * 0.5, y2=wz.y2))
            cols.append(BBox(x1=mid_x + gap * 0.5, y1=wz.y1, x2=wz.x2, y2=wz.y2))
        else:
            cols.append(wz)
        if layout.secondary_work_zone is not None and layout.secondary_work_zone.height >= 90.0:
            cols.append(layout.secondary_work_zone)
    else:
        full_wz = BBox(
            x1=layout.work_zone.x1,
            y1=layout.work_zone.y1,
            x2=max(layout.work_zone.x2, layout.diagram_zone.x2),
            y2=max(layout.work_zone.y2, layout.diagram_zone.y2),
        )
        if full_wz.width >= 580.0:
            mid_x = full_wz.x1 + full_wz.width * 0.50
            cols.append(BBox(x1=full_wz.x1, y1=full_wz.y1, x2=mid_x - gap * 0.5, y2=full_wz.y2))
            cols.append(BBox(x1=mid_x + gap * 0.5, y1=full_wz.y1, x2=full_wz.x2, y2=full_wz.y2))
        else:
            cols.append(full_wz)

    return cols


def _avoid_collisions(
    place_x: float,
    place_y: float,
    raw_box: BBox,
    avoid_boxes: list[BBox],
    pad_y: float,
) -> float:
    """Shift place_y downward until the placed bounding box clears every box in avoid_boxes."""
    y = place_y
    for _ in range(len(avoid_boxes) + 1):
        cand = BBox(
            x1=place_x + raw_box.x1,
            y1=y + raw_box.y1,
            x2=place_x + raw_box.x2,
            y2=y + raw_box.y2,
        )
        moved = False
        for ab in avoid_boxes:
            if cand.intersects(ab.padded(2.0)):
                new_y = ab.y2 + pad_y - raw_box.y1
                if new_y > y + 0.5:
                    y = new_y
                    moved = True
                    break
        if not moved:
            break
    return y


def resolve_scene_layout(
    layout: SlideLayout,
    plan: AnnotationPlan,
    base_scale: float = 1.0,
) -> ResolvedScene:
    """Resolve every AnnotationEvent into non-overlapping pixel InkStrokes across columns with auto-erase."""
    elements_map = {el.id: el for el in layout.elements}
    palette = layout.palette

    has_diagram = any(ev.action == "draw_diagram" and ev.diagram for ev in plan.events)
    columns = _build_columns(layout, has_diagram)
    diag_zone = layout.diagram_zone

    # Try clean readable scale steps before resorting to board auto-erase
    candidate_scales = [base_scale, base_scale * 0.88, base_scale * 0.80]
    best_scene: Optional[ResolvedScene] = None
    best_rank = (-1, -10**9)

    for scale in candidate_scales:
        rng = random.Random(2026)
        base_fs = max(18.0, min(32.0, layout.height * 0.048)) * scale
        base_sw = max(1.8, min(3.2, layout.height * 0.0042)) * max(0.84, scale)

        all_strokes: list[InkStroke] = []
        page_work_strokes: list[InkStroke] = []
        placed_boxes_on_page: list[BBox] = []
        event_boxes: dict[str, BBox] = {}
        warnings: list[str] = []

        col_idx = 0
        active_zone = columns[col_idx]
        cursor_y = active_zone.y1 + 8.0
        row_sep = max(14.0, base_fs * 0.44)
        prev_row_bottom = active_zone.y1
        last_written_event_id: Optional[str] = None
        last_written_baseline: Optional[float] = None
        diagram_boxes: list[BBox] = []
        diagrams: list[DiagramOverlay] = []
        had_unavoidable_collision = False
        erase_count = 0

        for idx, ev in enumerate(plan.events):
            col = _palette_color(palette, ev.color_role)
            ev_strokes: list[InkStroke] = []

            if ev.action == "underline":
                tb = _find_target_bbox(ev, elements_map)
                if tb:
                    y_line = tb.y2 + 4.0
                    ev_strokes = _rough_line(
                        (tb.x1, y_line),
                        (tb.x2, y_line),
                        palette.accent_ink if ev.color_role == "primary" else col,
                        max(2.2, base_sw * 1.1),
                        rng,
                        bow=1.5,
                        event_id=ev.id,
                    )
                    event_boxes[ev.id] = _union_bbox([s.bbox() for s in ev_strokes]) if ev_strokes else tb

            elif ev.action == "highlight":
                tb = _find_target_bbox(ev, elements_map)
                if tb:
                    ym = (tb.y1 + tb.y2) * 0.5
                    ev_strokes = [
                        InkStroke(
                            points=[(tb.x1 - 3, ym), (tb.x2 + 3, ym)],
                            color=palette.highlight_fill,
                            width=max(14.0, tb.height * 0.92),
                            alpha=0.38,
                            is_highlighter=True,
                            event_id=ev.id,
                        )
                    ]
                    event_boxes[ev.id] = tb

            elif ev.action == "circle_target":
                tb = _find_target_bbox(ev, elements_map)
                if tb:
                    rx = tb.width * 0.62 + 8.0
                    ry = tb.height * 0.68 + 6.0
                    cx, cy = tb.cx, tb.cy
                    pts = []
                    for k in range(29):
                        ang = (k / 28.0) * 2.0 * math.pi + 0.2
                        jit = 1.0 + rng.uniform(-0.03, 0.03)
                        pts.append((cx + rx * jit * math.cos(ang), cy + ry * jit * math.sin(ang)))
                    ev_strokes = [
                        InkStroke(
                            points=_catmull_rom_subdivide(pts, 2),
                            color=palette.success_ink if ev.color_role == "primary" else col,
                            width=max(2.4, base_sw),
                            event_id=ev.id,
                        )
                    ]
                    event_boxes[ev.id] = tb.padded(8.0)

            elif ev.action == "checkmark":
                tb = _find_target_bbox(ev, elements_map)
                if tb:
                    x0 = tb.x1 + 4.0
                    y0 = tb.cy
                    p1 = (x0, y0)
                    p2 = (x0 + max(12.0, tb.height * 0.35), tb.y2 + 2.0)
                    p3 = (x0 + max(36.0, tb.height * 1.15), tb.y1 - 8.0)
                    ev_strokes = [
                        InkStroke(
                            points=_catmull_rom_subdivide([p1, p2, p3], 2),
                            color=palette.success_ink if ev.color_role == "primary" else col,
                            width=max(2.8, base_sw * 1.25),
                            event_id=ev.id,
                        )
                    ]
                    event_boxes[ev.id] = _union_bbox([s.bbox() for s in ev_strokes])

            elif ev.action == "draw_diagram" and ev.diagram is not None:
                # If the slide already contains an existing figure inside diag_zone, skip redundant diagram overlap
                existing_diag = next(
                    (el for el in layout.elements if el.role == "existing_diagram" and el.bbox.intersects(diag_zone.padded(-15.0))),
                    None,
                )
                if existing_diag is not None:
                    continue
                paths, dbox = render_diagram_spec(
                    ev.diagram,
                    diag_zone,
                    palette,
                    base_stroke_width=max(2.0, base_sw * 0.9),
                    seed=100 + idx,
                    event_id=ev.id,
                )
                dbox = BBox(
                    x1=max(math.ceil(diag_zone.x1), math.floor(dbox.x1)),
                    y1=max(math.ceil(diag_zone.y1), math.floor(dbox.y1)),
                    x2=min(math.floor(diag_zone.x2), math.ceil(dbox.x2)),
                    y2=min(math.floor(diag_zone.y2), math.ceil(dbox.y2)),
                )
                if not paths or not dbox.area:
                    continue
                diagrams.append(DiagramOverlay(dbox, ev.start_time, rasterize_diagram(paths, dbox)))
                event_boxes[ev.id] = dbox
                diagram_boxes.append(dbox)

            elif ev.action in ("write_math", "write_text", "side_note"):
                content = ev.latex.strip() or ev.text.strip()
                if not content:
                    continue

                is_side = ev.action == "side_note" or ev.placement_hint == "margin_note"
                fs = base_fs * (0.78 if is_side else 1.0)
                sw = base_sw * (0.86 if is_side else 1.0)
                ink_col = palette.formula_ink if (is_side and ev.color_role == "primary") else col

                def _render_raw(expr: str, font_sz: float, st_w: float) -> tuple[list[InkStroke], BBox]:
                    if ev.action == "write_math" or "\\" in expr or "^" in expr or "_" in expr:
                        sts, b_box = layout_math_expression(expr, 0.0, 0.0, font_sz, ink_col, st_w, seed=300 + idx, event_id=ev.id)
                    else:
                        sts, b_box, _ = text_to_ink_strokes(expr, 0.0, 0.0, font_sz, ink_col, st_w, seed=300 + idx, event_id=ev.id)
                    if sts:
                        actual = _union_bbox([b_box] + [s.bbox() for s in sts])
                        return sts, actual
                    return sts, b_box

                raw_st, raw_box = _render_raw(content, fs, sw)
                if not raw_st:
                    continue

                avail_w = max(80.0, active_zone.width - 18.0)
                if raw_box.width > avail_w:
                    shrink = max(0.64, avail_w / raw_box.width)
                    raw_st, raw_box = _render_raw(content, fs * shrink, max(1.5, sw * shrink))

                is_inline = (
                    ev.placement_hint == "inline_right"
                    and last_written_event_id is not None
                    and last_written_event_id in event_boxes
                    and last_written_baseline is not None
                )
                placed_inline = False
                if is_inline:
                    prev_b = event_boxes[last_written_event_id]  # type: ignore[index]
                    cand_x = prev_b.x2 + max(10.0, fs * 0.35)
                    cand_y = last_written_baseline  # type: ignore[assignment]
                    cand_top = cand_y + raw_box.y1
                    fits_x = (cand_x + raw_box.width) <= (active_zone.x2 - 6.0)
                    clears_above = cand_top >= (prev_row_bottom + 6.0)
                    cand_box = BBox(
                        x1=cand_x + raw_box.x1,
                        y1=cand_top,
                        x2=cand_x + raw_box.x2,
                        y2=cand_y + raw_box.y2,
                    )
                    clears_protected = not any(cand_box.intersects(pb) for pb in layout.protected_boxes + diagram_boxes)
                    if fits_x and clears_above and clears_protected:
                        place_x, place_y = cand_x, cand_y
                        placed_inline = True

                if not placed_inline:
                    # Starting a brand-new line cleanly below cursor_y
                    prev_row_bottom = cursor_y - row_sep
                    place_x = active_zone.x1 + (18.0 if is_side else 8.0)
                    place_y = cursor_y + max(fs * 0.72, -raw_box.y1) + 2.0
                    place_y = _avoid_collisions(
                        place_x,
                        place_y,
                        raw_box,
                        layout.protected_boxes + diagram_boxes + placed_boxes_on_page,
                        pad_y=row_sep,
                    )

                # Column overflow -> switch to Next Column or Auto-Erase Board!
                if place_y + raw_box.y2 > active_zone.y2 - 6.0:
                    if col_idx + 1 < len(columns):
                        col_idx += 1
                        active_zone = columns[col_idx]
                        cursor_y = active_zone.y1 + 8.0
                        prev_row_bottom = active_zone.y1
                    else:
                        # All columns filled -> erase previous work strokes cleanly and restart Column 0!
                        erase_count += 1
                        erase_t = max(0.05, ev.start_time - 0.12)
                        for old_st in page_work_strokes:
                            old_st.erase_time = max(old_st.end_time + 0.04, erase_t)
                        page_work_strokes.clear()
                        placed_boxes_on_page.clear()
                        col_idx = 0
                        active_zone = columns[0]
                        cursor_y = active_zone.y1 + 8.0
                        prev_row_bottom = active_zone.y1

                    # Re-fit width for new column and compute clean top placement
                    avail_w = max(80.0, active_zone.width - 18.0)
                    if raw_box.width > avail_w:
                        shrink = max(0.64, avail_w / raw_box.width)
                        raw_st, raw_box = _render_raw(content, fs * shrink, max(1.5, sw * shrink))
                    place_x = active_zone.x1 + (18.0 if is_side else 8.0)
                    place_y = cursor_y + max(fs * 0.72, -raw_box.y1) + 2.0
                    place_y = _avoid_collisions(
                        place_x,
                        place_y,
                        raw_box,
                        layout.protected_boxes + diagram_boxes + placed_boxes_on_page,
                        pad_y=row_sep,
                    )
                    placed_inline = False

                ev_strokes = _shift_ink_strokes(raw_st, place_x, place_y)
                placed_box = BBox(
                    x1=place_x + raw_box.x1,
                    y1=place_y + raw_box.y1,
                    x2=place_x + raw_box.x2,
                    y2=place_y + raw_box.y2,
                )
                event_boxes[ev.id] = placed_box
                placed_boxes_on_page.append(placed_box)
                last_written_event_id = ev.id
                last_written_baseline = place_y
                # CRITICAL: ALWAYS advance cursor_y past placed_box.y2, including for tall inline_right items!
                cursor_y = max(cursor_y, placed_box.y2 + row_sep)

            elif ev.action == "arrow":
                b_from = event_boxes.get(ev.from_event_id or "") or (event_boxes.get(last_written_event_id) if last_written_event_id else None)
                b_to = event_boxes.get(ev.to_event_id or "")
                if b_from and b_to:
                    p1 = (b_from.x2 + 6.0, b_from.cy)
                    p2 = (b_to.x1 - 6.0, b_to.cy)
                    if abs(b_from.cx - b_to.cx) < 60:
                        p1 = (b_from.cx, b_from.y2 + 4.0)
                        p2 = (b_to.cx, b_to.y1 - 4.0)
                    ev_strokes = _rough_arrow(p1, p2, col, base_sw, rng, event_id=ev.id)
                    event_boxes[ev.id] = _union_bbox([s.bbox() for s in ev_strokes]) if ev_strokes else b_to

            elif ev.action in ("box", "strikethrough"):
                target_b = event_boxes.get(ev.from_event_id or "")
                if ev.action == "box" and target_b is None and last_written_event_id:
                    target_b = event_boxes.get(last_written_event_id)
                if ev.action == "strikethrough":
                    target = next((item for item in plan.events if item.id == ev.from_event_id), None)
                    if target is None or target.action not in {"write_math", "write_text"}:
                        target_b = None
                    elif cancellable_factor(target.latex, ev.target_phrase):
                        ink = [s for s in page_work_strokes if s.event_id == target.id]
                        top = [s.bbox() for s in ink if s.fraction_part == "numerator" and s.math_glyph == ev.target_phrase]
                        bottom = [s.bbox() for s in ink if s.fraction_part == "denominator"]
                        target_b = None
                        if top and bottom and target.end_time <= ev.start_time:
                            paired_boxes = [_union_bbox(top), _union_bbox(bottom)]
                            for region in paired_boxes:
                                box = region.padded(1.5)
                                ev_strokes.extend(_rough_line((box.x1, box.y2), (box.x2, box.y1),
                                                              palette.accent_ink, base_sw, rng, event_id=ev.id))
                            event_boxes[ev.id] = _union_bbox(paired_boxes)
                    elif "=" in (target.latex or target.text) or (ev.target_phrase and r"\frac" in target.latex):
                        target_b = None
                if target_b:
                    pad_b = target_b.padded(7.0 if ev.action == "box" else 2.0)
                    if ev.action == "box":
                        c = [(pad_b.x1, pad_b.y1), (pad_b.x2, pad_b.y1), (pad_b.x2, pad_b.y2), (pad_b.x1, pad_b.y2)]
                        for k in range(4):
                            ev_strokes.extend(_rough_line(c[k], c[(k + 1) % 4], col, base_sw, rng, event_id=ev.id))
                    else:
                        ev_strokes = _rough_line((pad_b.x1, pad_b.y2), (pad_b.x2, pad_b.y1), palette.accent_ink, base_sw, rng, event_id=ev.id)
                    event_boxes[ev.id] = pad_b

            if ev_strokes:
                _distribute_event_timing(ev_strokes, ev.start_time, ev.end_time)
                all_strokes.extend(ev_strokes)
                if ev.action in ("write_math", "write_text", "side_note", "arrow", "box", "strikethrough"):
                    page_work_strokes.extend(ev_strokes)

        # Verify against protected boxes (only flag truly colliding non-target strokes)
        for pb in layout.protected_boxes:
            for eid, eb in event_boxes.items():
                if eb.intersects(pb):
                    ev_obj = next((e for e in plan.events if e.id == eid), None)
                    if ev_obj and ev_obj.action not in {"underline", "highlight", "circle_target", "checkmark"}:
                        had_unavoidable_collision = True
                        warnings.append(f"Event {eid} bbox touches protected slide element.")

        cand_scene = ResolvedScene(
            strokes=all_strokes,
            event_boxes=event_boxes,
            layout_warnings=warnings,
            scale_used=scale,
            diagrams=diagrams,
        )
        rank = (1 if not had_unavoidable_collision else 0, -erase_count)
        if best_scene is None or rank > best_rank:
            best_scene = cand_scene
            best_rank = rank
        if not had_unavoidable_collision and erase_count == 0:
            break

    assert best_scene is not None
    return best_scene
