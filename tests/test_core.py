"""Comprehensive tests for STEM Brain SymPy checks, 2D Math, Rough Diagrams, Solver, ASR Sync & FFmpeg Renderer."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from annotator.asr import _subdivide_chunk_by_energy, detect_pauses, normalize_audio
from annotator.brain import verify_equation_pair, verify_solution_with_sympy
from annotator.checkers.plan_checker import _deterministic_plan_audit
from annotator.checkers.sync_checker import verify_and_align_sync
from annotator.config import get_settings
from annotator.ink.diagrams import render_diagram_spec
from annotator.ink.math_layout import layout_math_expression
from annotator.ink.solver import resolve_scene_layout
from annotator.layout import analyze_slide_layout
from annotator.planner import _ensure_all_segments_covered, _keep_needed_diagrams, _split_long_math_events, snap_plan_to_words
from annotator.renderer import render_snapshot, render_video_mp4
from annotator.schema import (
    AnnotationEvent,
    AnnotationPlan,
    BBox,
    BrainSolution,
    BrainStep,
    ColorPalette,
    DiagramPrimitive,
    DiagramSpec,
    SlideLayout,
    TranscriptSegment,
    VerifiedTranscript,
    WordToken,
)
from annotator.web import app


@pytest.fixture(scope="session")
def sample_media(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    tmp_path = tmp_path_factory.mktemp("fixture-media")
    sample_img = tmp_path / "sample.png"
    slide = np.full((720, 1280, 3), 255, dtype=np.uint8)
    for text, y in [("Find the distance between A (1, 2) and B (4, 6).", 105),
                    ("A. 3 units", 175), ("B. 4 units", 225),
                    ("C. 5 units", 275), ("D. 7 units", 325)]:
        cv2.putText(slide, text, (35, y), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (0, 0, 0), 2)
    assert cv2.imwrite(str(sample_img), slide)
    sample_audio = tmp_path / "sample.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        "aevalsrc=0.12*sin(2*PI*440*t)*lt(mod(t\\,4)\\,2):s=16000:d=71",
        str(sample_audio)], check=True)
    return sample_img, sample_audio


@pytest.mark.parametrize("output_height", [720, 1080])
def test_matplotlib_diagram_gate_and_timed_overlay(tmp_path: Path, output_height: int) -> None:
    layout = SlideLayout(
        width=640, height=400,
        work_zone=BBox(x1=20, y1=40, x2=310, y2=340),
        diagram_zone=BBox(x1=330, y1=40, x2=620, y2=340),
    )
    slide = tmp_path / "slide.png"
    assert cv2.imwrite(str(slide), np.full((400, 640, 3), 255, dtype=np.uint8))
    spec = DiagramSpec(primitives=[DiagramPrimitive(kind="circle", x=0.5, y=0.5)])
    event = AnnotationEvent(id="diagram", action="draw_diagram", start_time=2, end_time=3,
                            diagram=spec, is_proactive_diagram=True)
    note = AnnotationEvent(id="note", action="write_text", start_time=0, end_time=2, text="Find the area")
    segment = TranscriptSegment(id=0, text="Find the area", start=2, end=3)
    transcript = VerifiedTranscript(full_text=segment.text, duration_sec=4, segments=[segment])
    settings = get_settings(enable_proactive_diagrams=True, output_fps=15,
                            output_height=output_height, use_videotoolbox=False)
    brain = BrainSolution(problem_summary="Find the area", final_answer_text="Area", final_answer_latex="A")

    assert _keep_needed_diagrams([note, event], transcript, brain, settings) == [note]
    drawing = segment.model_copy(update={"intent": "draw_diagram"})
    spoken_plan = transcript.model_copy(update={"segments": [drawing]})
    assert _keep_needed_diagrams([note, event], spoken_plan, brain, settings) == [note, event]
    selected = brain.model_copy(update={"proactive_diagram": spec})
    assert _keep_needed_diagrams([note], transcript, selected, settings)[1].diagram == spec

    events = _keep_needed_diagrams([note, event], transcript, selected, settings)
    scene = resolve_scene_layout(layout, AnnotationPlan(total_duration=4, events=events))
    assert len(scene.diagrams) == 1
    assert scene.strokes and {s.event_id for s in scene.strokes} == {note.id}
    before = cv2.imread(str(render_snapshot(slide, scene, 1, tmp_path / "before.png")))
    after = cv2.imread(str(render_snapshot(slide, scene, 2, tmp_path / "after.png")))
    assert np.all(before[:, 330:] == 255)
    assert np.any(after[:, 330:] < 200)
    assert np.count_nonzero(before[:, :310] < 200) < np.count_nonzero(after[:, :310] < 200)

    audio = tmp_path / "silent.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                    "-t", "4", str(audio)], check=True)
    video = render_video_mp4(slide, audio, scene, 4, tmp_path / "timed.mp4", settings)
    capture = cv2.VideoCapture(str(video))
    output_width = output_height * 16 // 9
    scale = output_height / layout.height
    slide_left = round((output_width - layout.width * scale) / 2)
    diagram_slice = slice(slide_left + round(330 * scale), slide_left + round(620 * scale))
    try:
        for frame_index, expected in [(15, False), (33, True)]:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            assert ok
            assert frame.shape == (output_height, output_width, 3)
            assert np.all(frame[:, :slide_left - 4] < 10)
            assert bool(np.any(frame[:, diagram_slice] < 200)) == expected
    finally:
        capture.release()


def test_sympy_brain_and_sign_detection() -> None:
    sol = BrainSolution(
        problem_summary="Distance between A(1,2) and (4,6)",
        subject="math",
        correct_option="C",
        final_answer_text="5 units",
        final_answer_latex="d = 5",
        steps=[
            BrainStep(step_number=1, description="Formula", latex=r"d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}"),
            BrainStep(step_number=2, description="Substitute", latex=r"d=\sqrt{(4-1)^2+(6-2)^2}", sympy_check_expr="Eq(sqrt((4-1)**2 + (6-2)**2), 5)"),
            BrainStep(step_number=3, description="Simplify", latex=r"\sqrt{3^2+4^2}=\sqrt{25}", sympy_check_expr="Eq(sqrt(3**2 + 4**2), sqrt(25))"),
        ],
    )
    ok, details = verify_solution_with_sympy(sol)
    assert ok, details

    # Sign flip check: (4 + 1)^2 + (6 - 2)^2 != 25
    sign_ok, _ = verify_equation_pair("(4+1)**2 + (6-2)**2", "25")
    assert not sign_ok


def test_math_layout_unicode_and_2d_boxes() -> None:
    exprs = [
        r"d = \sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2}",
        r"v = \frac{ds}{dt} \Rightarrow 12t - 3t^2 = 0",
        r"\boxed{t = 4}",
        r"F = mg\sin\theta \pm \Delta x \approx \pi r^2",
    ]
    for ex in exprs:
        strokes, bbox = layout_math_expression(ex, 50.0, 200.0, 28.0, "#161925", 2.4)
        assert len(strokes) >= 3
        assert bbox.width > 20.0 and bbox.height > 10.0


def test_rough_diagrams_all_categories(sample_media: tuple[Path, Path]) -> None:
    sample_img, _ = sample_media
    palette = ColorPalette()
    zone = analyze_slide_layout(sample_img).diagram_zone

    # 1. Coordinate Geometry + Right Triangle
    coord_spec = DiagramSpec(
        title="Distance on XY Plane",
        primitives=[
            DiagramPrimitive(kind="axes", coord_space="data", x_range=[-0.5, 5.5], y_range=[-0.5, 7.5], show_grid=True),
            DiagramPrimitive(kind="point", coord_space="data", x=1, y=2, label="A(1,2)", label_pos="left", color_role="accent"),
            DiagramPrimitive(kind="point", coord_space="data", x=4, y=6, label="B(4,6)", label_pos="top_right", color_role="accent"),
            DiagramPrimitive(kind="dashed_line", coord_space="data", x1=1, y1=2, x2=4, y2=2, label="dx=3", label_pos="bottom", color_role="muted"),
            DiagramPrimitive(kind="dashed_line", coord_space="data", x1=4, y1=2, x2=4, y2=6, label="dy=4", label_pos="right", color_role="muted"),
            DiagramPrimitive(kind="right_angle", coord_space="data", x=4, y=2, color_role="muted"),
            DiagramPrimitive(kind="segment", coord_space="data", x1=1, y1=2, x2=4, y2=6, label="d=5", label_pos="top", color_role="formula"),
        ],
    )
    st1, b1 = render_diagram_spec(coord_spec, zone, palette)
    assert len(st1) > 15 and b1.width > 80

    # 2. Function Plot + Shaded Area
    plot_spec = DiagramSpec(
        primitives=[
            DiagramPrimitive(kind="axes", coord_space="data", x_range=[0, 5], y_range=[-10, 16], x_label="t", y_label="v"),
            DiagramPrimitive(kind="plot_curve", coord_space="data", expr="12*t - 3*t**2", x_range=[0, 4.5], label="v(t)"),
            DiagramPrimitive(kind="shaded_area", coord_space="data", expr="12*t - 3*t**2", x_range=[0, 4]),
        ]
    )
    st2, _ = render_diagram_spec(plot_spec, zone, palette)
    assert len(st2) > 10

    # 3. Physics & Data Charts
    phys_spec = DiagramSpec(
        primitives=[
            DiagramPrimitive(kind="incline", angle_deg=30, label="30°"),
            DiagramPrimitive(kind="block", x=0.52, y=0.52, w=0.14, h=0.1, angle_deg=-30, label="m"),
            DiagramPrimitive(kind="vector", x1=0.52, y1=0.52, x2=0.52, y2=0.78, label="mg", color_role="accent"),
            DiagramPrimitive(kind="bar_chart", categories=["A", "B", "C"], values=[3, 4, 5]),
        ]
    )
    st3, _ = render_diagram_spec(phys_spec, zone, palette)
    assert len(st3) > 10


def test_sample_audio_normalization_and_end_to_end_render(tmp_path: Path, sample_media: tuple[Path, Path]) -> None:
    sample_img, sample_audio = sample_media
    layout = analyze_slide_layout(sample_img)
    role_map = {el.role: el for el in layout.elements}
    assert "option_A" in role_map and "option_C" in role_map
    assert layout.diagram_zone.x2 > layout.width * 0.90

    master_wav, asr_wav, dur = normalize_audio(sample_audio, tmp_path)
    assert 70.0 < dur < 72.0
    pauses = detect_pauses(asr_wav)
    assert len(pauses) >= 1

    # Verify master_wav start_time == 0 (MP3 23ms delay stripped)
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(master_wav)],
        check=True,
        capture_output=True,
        text=True,
    )
    fmt = json.loads(probe.stdout)["format"]
    assert abs(float(fmt.get("start_time", 0.0))) < 0.001

    # Build a representative plan for the synthetic 71-second fixture.
    q_el = next(e for e in layout.elements if e.role == "question_text")
    plan = AnnotationPlan(
        summary="Distance between A(1,2) and (4,6)",
        total_duration=dur,
        events=[
            AnnotationEvent(id="e1", action="underline", start_time=4.0, end_time=7.5, target_element_id=q_el.id, target_phrase="A (1, 2)", color_role="accent"),
            AnnotationEvent(id="e2", action="underline", start_time=7.6, end_time=9.5, target_element_id=q_el.id, target_phrase="(4, 6)", color_role="accent"),
            AnnotationEvent(
                id="e3",
                action="draw_diagram",
                start_time=10.0,
                end_time=17.5,
                is_proactive_diagram=True,
                placement_hint="diagram_zone",
                diagram=DiagramSpec(
                    title="Coordinate View",
                    primitives=[
                        DiagramPrimitive(kind="axes", coord_space="data", x_range=[-0.5, 5.5], y_range=[-0.5, 7.5], show_grid=True),
                        DiagramPrimitive(kind="point", coord_space="data", x=1, y=2, label="A(1,2)", label_pos="left", color_role="accent"),
                        DiagramPrimitive(kind="point", coord_space="data", x=4, y=6, label="B(4,6)", label_pos="top_right", color_role="accent"),
                        DiagramPrimitive(kind="dashed_line", coord_space="data", x1=1, y1=2, x2=4, y2=2, label="3", label_pos="bottom", color_role="muted"),
                        DiagramPrimitive(kind="dashed_line", coord_space="data", x1=4, y1=2, x2=4, y2=6, label="4", label_pos="right", color_role="muted"),
                        DiagramPrimitive(kind="right_angle", coord_space="data", x=4, y=2, color_role="muted"),
                        DiagramPrimitive(kind="segment", coord_space="data", x1=1, y1=2, x2=4, y2=6, label="d", label_pos="top", color_role="formula"),
                    ],
                ),
            ),
            AnnotationEvent(id="e4", action="write_math", start_time=18.0, end_time=25.5, latex=r"d = \sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2}", color_role="formula"),
            AnnotationEvent(id="e5", action="side_note", start_time=26.5, end_time=31.0, latex=r"\text{3D: } + (z_2 - z_1)^2", placement_hint="margin_note", color_role="formula"),
            AnnotationEvent(id="e6", action="write_math", start_time=32.5, end_time=43.0, latex=r"= \sqrt{(4 - 1)^2 + (6 - 2)^2}", color_role="primary"),
            AnnotationEvent(id="e7", action="write_math", start_time=44.0, end_time=50.0, latex=r"= \sqrt{3^2 + 4^2}", color_role="primary"),
            AnnotationEvent(id="e8", action="write_math", start_time=50.5, end_time=56.5, latex=r"= \sqrt{9 + 16} = \sqrt{25}", color_role="primary"),
            AnnotationEvent(id="e9", action="write_math", start_time=57.0, end_time=63.0, latex=r"\Rightarrow \boxed{d = 5\text{ units}}", color_role="success"),
            AnnotationEvent(id="e10", action="checkmark", start_time=64.0, end_time=67.5, target_element_id="opt_C", color_role="success"),
        ],
    )

    scene = resolve_scene_layout(layout, plan)
    assert not scene.layout_warnings, f"Layout warnings: {scene.layout_warnings}"

    # Verify sync checker & render final 100% snapshot + full MP4 into scratch for visual inspection
    tr = VerifiedTranscript(full_text="test", duration_sec=dur, words=[WordToken(id=0, text="d", start=18.0, end=18.3)], pauses=pauses)
    settings = get_settings(output_fps=15, use_videotoolbox=False)
    plan, scene, sync_res = verify_and_align_sync(plan, scene, tr, settings)
    assert sync_res.passed

    snap_path = render_snapshot(sample_img, scene, dur, tmp_path / "sample1_final_preview.png")
    assert snap_path.exists()

    mp4_path = render_video_mp4(sample_img, master_wav, scene, dur, tmp_path / "sample1_smoke.mp4", settings)
    assert mp4_path.exists() and mp4_path.stat().st_size > 100_000


def test_web_api_health_and_validation() -> None:
    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 200
    assert 'name="output_height"' in r.text
    h = client.get("/api/health")
    assert h.status_code == 200 and h.json()["ok"] is True
    assert h.json()["output_height"] in (720, 1080)
    response = client.post("/api/jobs", data={"output_height": "480"},
                           files={"slide": ("slide.png", b""), "audio": ("audio.wav", b"")})
    assert response.status_code == 422


def test_energy_word_subdivision_and_inline_baseline_and_gates(tmp_path: Path, sample_media: tuple[Path, Path]) -> None:
    sample_img, sample_audio = sample_media
    _, asr_wav, _ = normalize_audio(sample_audio, tmp_path)
    chunk_text = "Hello students find the distance between the points A one two and four six"
    sub_words = _subdivide_chunk_by_energy(asr_wav, 0.0, 12.0, chunk_text)
    assert len(sub_words) == len(chunk_text.split())
    assert all(w["end"] > w["start"] for w in sub_words)
    assert all((w["end"] - w["start"]) < 3.0 for w in sub_words)

    # Test inline_right term-by-term baseline alignment
    layout = analyze_slide_layout(sample_img)
    terms = ["x^2", "+ x", "- 2x", "- 2", "= x^2", "+ 3x", "- x", "- 3"]
    events = [
        AnnotationEvent(
            id=f"t_{i}",
            action="write_math",
            start_time=10.0 + i * 2.0,
            end_time=11.5 + i * 2.0,
            latex=term,
            placement_hint="next_row" if i == 0 else "inline_right",
        )
        for i, term in enumerate(terms)
    ]
    plan = AnnotationPlan(total_duration=40.0, events=events)
    scene = resolve_scene_layout(layout, plan)
    assert not scene.layout_warnings
    # First 4 inline terms should sit on the same row (similar y1..y2)
    b0 = scene.event_boxes["t_0"]
    b1 = scene.event_boxes["t_1"]
    assert abs(b0.y2 - b1.y2) < 12.0 and b1.x1 > b0.x2

    # Clause coverage catches skipped steps. Sync reports static narration separately.
    tr = VerifiedTranscript(
        full_text="expand and simplify",
        duration_sec=40.0,
        segments=[
            TranscriptSegment(id=0, text="expand LHS", start=10.0, end=14.0, intent="calculate_step"),
            TranscriptSegment(id=1, text="skip this step completely", start=30.0, end=38.0, intent="calculate_step"),
        ],
    )
    brain = BrainSolution(
        problem_summary="test",
        final_answer_text="done",
        final_answer_latex="done",
    )
    issues, stats = _deterministic_plan_audit(plan, layout, brain, tr, enable_proactive_diagrams=False)
    assert stats["skipped_clauses"] == 1
    assert any("Skipped spoken math/conclusion step" in iss for iss in issues)

    _, _, sync_res = verify_and_align_sync(plan, scene, tr, get_settings())
    assert sync_res.details["dead_air_windows"] == 1
    assert sync_res.details["pacing_notes"]
    assert sync_res.passed


def test_1_to_1_clause_coverage_and_anti_lumping(sample_media: tuple[Path, Path]) -> None:
    sample_img, _ = sample_media
    layout = analyze_slide_layout(sample_img)
    words = [
        WordToken(id=i, text=f"w{i}", start=i * 0.8, end=(i + 1) * 0.8)
        for i in range(30)
    ]
    segments = [
        TranscriptSegment(id=0, text="Read the distance question", start=0.0, end=3.2, word_start_id=0, word_end_id=3, intent="read_question"),
        TranscriptSegment(id=1, text="d = sqrt(9 + 16)", start=4.0, end=12.0, word_start_id=5, word_end_id=14, intent="calculate_step"),
        TranscriptSegment(id=2, text="Option C is 5 units", start=13.6, end=18.4, word_start_id=17, word_end_id=22, intent="conclude_answer"),
    ]
    tr = VerifiedTranscript(full_text="test full", duration_sec=24.0, segments=segments, words=words)
    brain = BrainSolution(
        problem_summary="Distance formula",
        correct_option="C",
        final_answer_text="5",
        final_answer_latex="d = 5",
        steps=[
            BrainStep(step_number=1, description="calculate", latex=r"d = \sqrt{9 + 16}"),
            BrainStep(step_number=2, description="result", latex=r"d = 5"),
        ],
    )

    # Deliberately supply an incomplete/lumped LLM output (missing Seg 0 & Seg 2, lumped 8s Seg 1)
    partial_events = [
        AnnotationEvent(
            id="ev_lumped",
            action="write_math",
            start_time=4.0,
            end_time=12.0,
            anchor_word_start_id=5,
            anchor_word_end_id=14,
            latex=r"d = \sqrt{9 + 16} = \sqrt{25} = 5",
        )
    ]
    covered = _ensure_all_segments_covered(partial_events, layout, tr, brain)
    split = _split_long_math_events(covered, tr)
    final_plan = snap_plan_to_words(AnnotationPlan(total_duration=24.0, events=split), tr)

    # Check that ALL 3 segments are now covered, lumped math was split, and checkmark was added
    assert len(final_plan.events) >= 5
    for seg in segments:
        assert any(
            not (ev.end_time < seg.start - 0.5 or ev.start_time > seg.end + 0.5)
            for ev in final_plan.events
        ), f"Segment {seg.id} left uncovered!"

    issues, stats = _deterministic_plan_audit(final_plan, layout, brain, tr, enable_proactive_diagrams=False)
    assert stats["skipped_clauses"] == 0, f"Unexpected skipped clauses: {issues}"
    scene = resolve_scene_layout(layout, final_plan)
    _, _, sync_res = verify_and_align_sync(final_plan, scene, tr, get_settings())
    assert sync_res.details["dead_air_windows"] == 0
    assert sync_res.passed


def test_fractions_no_vertical_overlap_and_multicolumn_and_auto_erase(tmp_path: Path, sample_media: tuple[Path, Path]) -> None:
    sample_img, _ = sample_media
    layout = analyze_slide_layout(sample_img)

    # 1. Test tall inline_right fractions do NOT overlap subsequent rows
    frac_events = []
    for i in range(5):
        t0 = i * 4.0
        frac_events.append(
            AnnotationEvent(
                id=f"lhs_{i}",
                action="write_math",
                start_time=t0,
                end_time=t0 + 1.5,
                latex=r"\tan(A+B) =",
                placement_hint="next_row",
            )
        )
        frac_events.append(
            AnnotationEvent(
                id=f"rhs_{i}",
                action="write_math",
                start_time=t0 + 1.6,
                end_time=t0 + 3.8,
                latex=r"\frac{1/2 + 1/3}{1 - (1/2)(1/3)}",
                placement_hint="inline_right",
            )
        )
    frac_plan = AnnotationPlan(total_duration=22.0, events=frac_events)
    frac_scene = resolve_scene_layout(layout, frac_plan)
    assert not frac_scene.layout_warnings
    for i in range(4):
        b_cur = frac_scene.event_boxes[f"rhs_{i}"]
        b_next = frac_scene.event_boxes[f"lhs_{i + 1}"]
        # If on the same column, next row top must sit strictly below previous fraction bottom
        if abs(b_cur.x1 - b_next.x1) < 250.0:
            assert b_next.y1 > b_cur.y2, f"Fraction row {i} overlapped row {i+1}: {b_cur} vs {b_next}"

    # 2. Test long solution triggers multi-column spillover AND board auto-erase
    many_events = [
        AnnotationEvent(
            id=f"step_{k}",
            action="write_math",
            start_time=k * 1.5,
            end_time=(k + 1) * 1.5,
            latex=rf"x_{{{k}}} = \frac{{{k}+1}}{{{k}+2}}",
            placement_hint="next_row",
        )
        for k in range(32)
    ]
    many_plan = AnnotationPlan(total_duration=50.0, events=many_events)
    many_scene = resolve_scene_layout(layout, many_plan)
    # Multi-column: must use at least 2 distinct x-column starts
    x_starts = {round(many_scene.event_boxes[f"step_{k}"].x1, -1) for k in range(32)}
    assert len(x_starts) >= 2, f"Expected multi-column layout, got x_starts={x_starts}"
    # Auto-erase: early strokes should get erase_time before later steps restart
    erased = [s for s in many_scene.strokes if s.erase_time is not None]
    assert len(erased) > 0, "Expected auto-erase on overflowing columns!"
    snap_after = render_snapshot(sample_img, many_scene, 49.0, tmp_path / "after_erase.png")
    assert snap_after.exists()



