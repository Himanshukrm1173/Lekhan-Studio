"""Writing zones must stay inside the board, clear of questions and logos."""

import cv2
import numpy as np
import pytest

from annotator import layout
from annotator.schema import BBox


@pytest.fixture
def analyze(monkeypatch, tmp_path):
    def run(image, boxes=()):
        path = tmp_path / "slide.png"
        assert cv2.imwrite(str(path), image)
        monkeypatch.setattr(layout, "_run_ocr", lambda _: [(b, "Question", 1.0) for b in boxes])
        return layout.analyze_slide_layout(path)
    return run


@pytest.mark.parametrize("board", [(255, 255, 255), (20, 20, 20), (85, 73, 15)])
def test_ruled_board_with_side_bars(analyze, board):
    slide = np.zeros((600, 1200, 3), np.uint8)
    slide[:, 100:1100] = board
    ink = (80, 80, 80) if board[0] > 128 else (220, 220, 220)
    for y in range(160, 590, 38):
        cv2.line(slide, (100, y), (1099, y), ink, 1)
    question = BBox(x1=140, y1=20, x2=850, y2=120)
    found = analyze(slide, [question])
    assert found.work_zone.height > 350
    assert found.work_zone.x2 < found.diagram_zone.x1
    for zone in (found.work_zone, found.diagram_zone):
        assert zone.area > 0
        assert not zone.intersects(question)
        assert 100 <= zone.x1 < zone.x2 <= 1100


def test_corner_logo_is_neither_a_diagram_nor_a_writing_surface(analyze):
    slide = np.full((720, 1280, 3), 255, np.uint8)
    cv2.circle(slide, (1210, 65), 122, (35, 35, 35), -1)
    found = analyze(slide, [BBox(x1=30, y1=40, x2=870, y2=110)])
    assert any(e.role == "logo" for e in found.elements)
    assert not any(e.role == "existing_diagram" for e in found.elements)
    for zone in (found.work_zone, found.diagram_zone):
        assert not any(zone.intersects(box) for box in found.protected_boxes)


def test_occupied_slide_does_not_fall_back_to_writing_over_question(analyze):
    slide = np.full((480, 640, 3), 255, np.uint8)
    with pytest.raises(ValueError, match="No clear writing area"):
        analyze(slide, [BBox(x1=0, y1=0, x2=640, y2=480)])


def test_single_horizontal_figure_line_is_protected(analyze):
    slide = np.full((600, 1200, 3), 255, np.uint8)
    cv2.line(slide, (20, 240), (1180, 240), (0, 0, 0), 2)
    found = analyze(slide)
    assert found.work_zone.y1 > 240
    assert found.diagram_zone.y1 > 240
