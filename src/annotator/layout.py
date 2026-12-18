"""Stage 2: Slide OCR, Watermark-Aware Occupancy Mask, Theme Detection & Safe Zone Solver."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

from annotator.schema import BBox, ColorPalette, SlideElement, SlideLayout, SlideRole


_OPT_RE = re.compile(r"^\s*\(?\s*([A-Da-d])\s*[\)\.]")
_PW_LOGO_RE = re.compile(r"^(pw|physics\s*wallah)$", re.IGNORECASE)


class NoWritingAreaError(ValueError):
    """No safe region can fit readable handwriting."""


def _detect_theme(img_bgr: np.ndarray) -> tuple[str, float]:
    """Detect whether slide background is light (whiteboard) or dark (chalkboard)."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Sample central 60% so black pillarbox bars do not skew background luminance
    core = gray[h // 5 : (4 * h) // 5, w // 5 : (4 * w) // 5]
    med = float(np.median(core)) if core.size > 0 else float(np.median(gray))
    return ("light" if med >= 135.0 else "dark"), med


def _palette_for_theme(theme: str) -> ColorPalette:
    if theme == "dark":
        return ColorPalette(
            theme="dark",
            primary_ink="#F4F6FA",
            formula_ink="#64B5F6",
            accent_ink="#FF7B72",
            highlight_fill="#F59E0B",
            success_ink="#4ADE80",
            diagram_ink="#7DD3FC",
            muted_ink="#94A3B8",
            grid_ink="#334155",
        )
    return ColorPalette(
        theme="light",
        primary_ink="#161925",
        formula_ink="#1254B5",
        accent_ink="#C92A2A",
        highlight_fill="#FFE066",
        success_ink="#217A36",
        diagram_ink="#19589D",
        muted_ink="#5A6270",
        grid_ink="#CBD5E1",
    )


def _classify_role(text: str, bbox: BBox, width: int, height: int) -> SlideRole:
    t = text.strip()
    m = _OPT_RE.match(t)
    if m and bbox.x1 < width * 0.45:
        letter = m.group(1).upper()
        return f"option_{letter}"  # type: ignore[return-value]
    if _PW_LOGO_RE.match(t) or (bbox.x2 > width * 0.78 and bbox.y1 < height * 0.30 and len(t) <= 4):
        return "logo"
    if any(sym in t for sym in ("=", "^", "/", "√", "+", "-", "(", ")")) and len(t) < 40:
        return "question_formula"
    return "question_text"


def _run_ocr(image_path: Path) -> list[tuple[BBox, str, float]]:
    """Run RapidOCR (cross-platform deterministic) with optional macOS Vision fallback."""
    items: list[tuple[BBox, str, float]] = []
    try:
        from rapidocr_onnxruntime import RapidOCR

        engine = RapidOCR()
        result, _ = engine(str(image_path))
        if result:
            for row in result:
                pts, text, conf = row
                xs = [float(p[0]) for p in pts]
                ys = [float(p[1]) for p in pts]
                items.append(
                    (
                        BBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys)),
                        str(text),
                        float(conf),
                    )
                )
    except Exception:
        pass

    if not items:
        try:
            from PIL import Image
            from ocrmac import ocrmac as om

            im = Image.open(image_path)
            w, h = im.size
            res = om.OCR(im).recognize()
            for text, conf, vbbox in res or []:
                x1, y1, x2, y2 = om.convert_coordinates_pil(vbbox, w, h)
                items.append((BBox(x1=x1, y1=y1, x2=x2, y2=y2), str(text), float(conf)))
        except Exception:
            pass
    return items


def _remove_notebook_rules(ink: np.ndarray) -> None:
    """Remove only repeated, evenly spaced thin rules, retaining crossing marks."""
    for view in (ink, ink.T):
        height, width = view.shape
        center = view[:, width // 5 : 4 * width // 5]
        dense = np.flatnonzero(center.mean(axis=1) > 0.75)
        if dense.size < 4:
            continue
        bands = np.split(dense, np.flatnonzero(np.diff(dense) > 1) + 1)
        thin = [b for b in bands if len(b) <= max(3, height // 200)]
        if len(thin) < 4:
            continue
        gaps = np.diff([b[0] for b in thin])
        spacing = np.median(gaps)
        regular = np.abs(gaps - spacing) <= max(2, spacing * 0.12)
        if spacing < 10 or regular.sum() < 3:
            continue
        repeated = np.r_[regular, False] | np.r_[False, regular]
        for i in np.flatnonzero(repeated):
            band = thin[i]
            first, last = int(band[0]), int(band[-1])
            if first > 0 and last + 1 < height:
                view[first : last + 1] &= view[first - 1] | view[last + 1]


def _build_occupancy_mask(
    img_bgr: np.ndarray,
    theme: str,
    med_lum: float,
) -> tuple[np.ndarray, float]:
    """Build binary occupancy mask (255 = protected content, 0 = writable space).

    Faint gray background watermarks (near background luminance with low saturation)
    remain 0 (writable), matching real teacher handwriting behavior.
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)

    if theme == "light":
        # Light gray PW watermark sits around L=210..248 with low saturation; real ink/logos are darker or saturated
        ink = (gray < min(175.0, med_lum - 52.0)) | (sat > 65.0)
        faint_watermark = (gray >= 175.0) & (gray < med_lum - 8.0) & (sat <= 65.0)
    else:
        ink = (gray > max(95.0, med_lum + 45.0)) | (sat > 65.0)
        faint_watermark = (gray <= 95.0) & (gray > med_lum + 8.0) & (sat <= 65.0)

    # On a blue or green board, saturation alone would mark the entire board as ink.
    core = img_bgr[h // 5 : 4 * h // 5 : 8, w // 5 : 4 * w // 5 : 8]
    if core.size and np.median(sat[h // 5 : 4 * h // 5 : 8, w // 5 : 4 * w // 5 : 8]) > 65:
        background = np.median(core, axis=(0, 1)).astype(np.uint8)
        ink = np.max(cv2.absdiff(img_bgr, tuple(map(int, background))), axis=2) > 45

    # Preserve solid black edge bars even on dark gray chalkboards.
    if theme == "dark" and med_lum >= 14:
        for mask, values in ((ink, gray), (ink.T, gray.T)):
            black = (values <= 8).mean(axis=0) > 0.94
            mask[:, np.logical_and.accumulate(black)] = True
            mask[:, np.logical_and.accumulate(black[::-1])[::-1]] = True

    _remove_notebook_rules(ink)
    # Look up each pixel's component once, even on high-resolution, noisy slides.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    keep = ((stats[:, cv2.CC_STAT_AREA] >= max(18, int(w * h * 0.00002)))
            | (stats[:, cv2.CC_STAT_WIDTH] >= 12) | (stats[:, cv2.CC_STAT_HEIGHT] >= 12))
    keep[0] = False
    clean_mask = (keep.astype(np.uint8) * 255)[labels]

    # Dilate to pad around real characters/logos/figures
    pad_k = max(9, int(min(w, h) * 0.014) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_k, pad_k))
    mask = cv2.dilate(clean_mask, kernel)
    writable_watermark_ratio = float(np.mean(faint_watermark))
    return mask, writable_watermark_ratio


def _max_free_rect(
    grid: np.ndarray,
    gx1: int,
    gy1: int,
    gx2: int,
    gy2: int,
    cell_w: float,
    cell_h: float,
) -> BBox:
    """Find largest all-free axis-aligned rectangle inside subgrid [gy1:gy2, gx1:gx2]."""
    sub = grid[gy1:gy2, gx1:gx2]
    rows, cols = sub.shape
    if rows <= 0 or cols <= 0:
        return BBox(x1=gx1 * cell_w, y1=gy1 * cell_h, x2=gx2 * cell_w, y2=gy2 * cell_h)

    heights = np.zeros(cols, dtype=np.int32)
    best_area = -1
    best_coords = (0, 0, 0, 0)

    for r in range(rows):
        for c in range(cols):
            heights[c] = heights[c] + 1 if sub[r, c] == 0 else 0
        # Largest rectangle in histogram
        stack: list[int] = []
        for c in range(cols + 1):
            cur_h = heights[c] if c < cols else 0
            while stack and heights[stack[-1]] > cur_h:
                h_val = int(heights[stack.pop()])
                left = stack[-1] + 1 if stack else 0
                w_val = c - left
                area = h_val * w_val
                if area > best_area and h_val > 0 and w_val > 0:
                    best_area = area
                    best_coords = (left, r - h_val + 1, c, r + 1)
            stack.append(c)

    c1, r1, c2, r2 = best_coords
    return BBox(
        x1=(gx1 + c1) * cell_w,
        y1=(gy1 + r1) * cell_h,
        x2=(gx1 + c2) * cell_w,
        y2=(gy1 + r2) * cell_h,
    )


def analyze_slide_layout(image_path: Path) -> SlideLayout:
    """Analyze static question slide image to locate OCR targets and safe writing/diagram zones."""
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read slide image: {image_path}")
    h, w = img_bgr.shape[:2]

    theme, med_lum = _detect_theme(img_bgr)
    palette = _palette_for_theme(theme)
    occ_mask, wm_ratio = _build_occupancy_mask(img_bgr, theme, med_lum)

    ocr_items = _run_ocr(image_path)
    elements: list[SlideElement] = []
    protected_boxes: list[BBox] = []

    for i, (bbox, text, conf) in enumerate(ocr_items):
        role = _classify_role(text, bbox, w, h)
        el_id = f"opt_{role[-1]}" if role.startswith("option_") else f"el_{i}"
        # Avoid duplicate option IDs if OCR splits `(B)` and `4 units`
        if any(e.id == el_id for e in elements):
            el_id = f"el_{i}"
        elements.append(SlideElement(id=el_id, role=role, text=text, bbox=bbox, confidence=conf))
        protected_boxes.append(bbox.padded(8.0))
        # Burn OCR boxes into occupancy mask too
        ix1 = max(0, int(bbox.x1 - 10))
        iy1 = max(0, int(bbox.y1 - 8))
        ix2 = min(w, int(bbox.x2 + 10))
        iy2 = min(h, int(bbox.y2 + 8))
        occ_mask[iy1:iy2, ix1:ix2] = 255

    # Detect non-OCR connected components (corner logos, pre-existing diagrams)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(occ_mask, connectivity=8)
    for lbl in range(1, num_labels):
        x, y, cw, ch, area = [int(v) for v in stats[lbl]]
        if cw * ch < (w * h * 0.004):
            continue
        box = BBox(x1=float(x), y1=float(y), x2=float(x + cw), y2=float(y + ch))
        # Identify small top-right corner PW logo; larger shapes are existing diagrams or pillarboxes
        is_pillarbox = ch > h * 0.88 and cw < w * 0.25 and (box.x1 < w * 0.05 or box.x2 > w * 0.95)
        is_small_corner_logo = box.x2 > w * 0.78 and box.y1 < h * 0.28 and cw < w * 0.22 and ch < h * 0.30
        # A thin border around the canvas is not a full-slide illustration.
        if cw > w * 0.90 and ch > h * 0.90 and area < 0.50 * w * h:
            continue
        if is_small_corner_logo:
            if not any(e.role == "logo" and e.bbox.intersects(box) for e in elements):
                elements.append(SlideElement(id=f"logo_{lbl}", role="logo", text="PW Logo", bbox=box))
            protected_boxes.append(box.padded(10.0))
        elif is_pillarbox:
            protected_boxes.append(box.padded(6.0))
        elif not any(e.bbox.intersects(box) for e in elements):
            elements.append(SlideElement(id=f"fig_{lbl}", role="existing_diagram", text="Existing Figure", bbox=box))
            protected_boxes.append(box.padded(10.0))

    # Use exactly the same protected regions as the stroke collision checker.
    # The empty interior of a figure or corner logo is not a writable region.
    for box in protected_boxes:
        occ_mask[max(0, int(box.y1)):int(np.ceil(box.y2)),
                 max(0, int(box.x1)):int(np.ceil(box.x2))] = 255

    # Downsample occupancy mask to 64x36 grid to compute clean safe zones
    gx, gy = 64, 36
    cell_w = w / float(gx)
    cell_h = h / float(gy)
    grid = np.zeros((gy, gx), dtype=np.uint8)
    for r in range(gy):
        for c in range(gx):
            patch = occ_mask[int(r * cell_h) : int((r + 1) * cell_h), int(c * cell_w) : int((c + 1) * cell_w)]
            if np.mean(patch > 0) > 0.12:
                grid[r, c] = 1

    # Add small outer margin around canvas edges
    grid[0, :] = 1
    grid[-1, :] = 1
    grid[:, 0] = 1
    grid[:, -1] = 1

    # Compute largest overall free rectangle
    full_free = _max_free_rect(grid, 1, 1, gx - 1, gy - 1, cell_w, cell_h)
    pad = max(6.0, w * 0.015)
    if full_free.width < 2 * pad + 80 or full_free.height < 2 * pad + 45:
        raise NoWritingAreaError("No clear writing area found. Use a slide with blank space below or beside the question.")

    # Check if an existing diagram already sits to the right of full_free
    right_existing_diag = next(
        (e.bbox for e in elements if e.role == "existing_diagram" and e.bbox.x1 >= full_free.x2 - pad * 3),
        None,
    )

    if right_existing_diag is not None:
        # Slide already has a diagram on the right: use ALL of full_free for math columns,
        # and reclaim any free area below the existing diagram as secondary_work_zone!
        work_zone = BBox(
            x1=full_free.x1 + pad,
            y1=full_free.y1 + pad * 0.5,
            x2=full_free.x2 - pad,
            y2=full_free.y2 - pad,
        )
        below_gy1 = min(gy - 2, max(1, int((right_existing_diag.y2 + pad) / cell_h)))
        diag_gx1 = min(gx - 2, max(1, int((right_existing_diag.x1 - pad) / cell_w)))
        below_free = _max_free_rect(grid, diag_gx1, below_gy1, gx - 1, gy - 1, cell_w, cell_h)
        secondary_work_zone = (
            BBox(
                x1=below_free.x1 + pad * 0.5,
                y1=below_free.y1 + pad * 0.5,
                x2=below_free.x2 - pad * 0.5,
                y2=below_free.y2 - pad * 0.5,
            )
            if below_free.width >= 220.0 and below_free.height >= h * 0.14
            else None
        )
        diagram_zone = right_existing_diag
    else:
        # Keep both zones inside the *same* verified free rectangle. Extending a
        # second search to the canvas edge can jump over a logo or a side bar.
        split_x = full_free.x1 + full_free.width * 0.58
        work_zone = BBox(
            x1=full_free.x1 + pad,
            y1=full_free.y1 + pad * 0.5,
            x2=split_x - pad * 0.5,
            y2=full_free.y2 - pad,
        )
        diagram_zone = BBox(
            x1=split_x + pad * 0.5,
            y1=work_zone.y1,
            x2=full_free.x2 - pad,
            y2=min(work_zone.y2, work_zone.y1 + max(h * 0.44, work_zone.height * 0.58)),
        )
        secondary_work_zone = (
            BBox(
                x1=diagram_zone.x1,
                y1=diagram_zone.y2 + pad,
                x2=diagram_zone.x2,
                y2=work_zone.y2,
            )
            if work_zone.y2 - diagram_zone.y2 - pad > h * 0.14
            else None
        )

    return SlideLayout(
        width=w,
        height=h,
        elements=elements,
        protected_boxes=protected_boxes,
        diagram_zone=diagram_zone,
        work_zone=work_zone,
        secondary_work_zone=secondary_work_zone,
        palette=palette,
        watermark_writable_ratio=round(wm_ratio, 4),
    )


def render_layout_debug(image_path: Path, layout: SlideLayout, out_path: Path) -> Path:
    """Save an annotated layout inspection overlay image for debugging/Web UI."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)
    for el in layout.elements:
        b = el.bbox
        color = (0, 180, 0) if el.role.startswith("option_") else ((0, 0, 220) if el.role == "logo" else (220, 120, 0))
        cv2.rectangle(img, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), color, 2)
        cv2.putText(img, el.id, (int(b.x1), max(14, int(b.y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    wz = layout.work_zone
    dz = layout.diagram_zone
    cv2.rectangle(img, (int(wz.x1), int(wz.y1)), (int(wz.x2), int(wz.y2)), (255, 0, 160), 2)
    cv2.putText(img, "WORK_ZONE", (int(wz.x1) + 6, int(wz.y1) + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 160), 2)
    cv2.rectangle(img, (int(dz.x1), int(dz.y1)), (int(dz.x2), int(dz.y2)), (0, 165, 255), 2)
    cv2.putText(img, "DIAGRAM_ZONE", (int(dz.x1) + 6, int(dz.y1) + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    return out_path
