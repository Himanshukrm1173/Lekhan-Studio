from dataclasses import replace
import wave

import cv2
import numpy as np
import pytest

from annotator.checkers.encoded import audit_encoded_ink
from annotator.ink.glyphs import InkStroke
from annotator.ink.solver import ResolvedScene
from annotator.renderer import render_video_mp4
from annotator.config import Settings
from annotator.schema import AnnotationEvent, AnnotationPlan


@pytest.mark.parametrize("shift", [0, -0.5, 0.5, None])
def test_encoded_checks_actual_visible_timing(tmp_path, shift):
    img = tmp_path / "slide.png"
    cv2.imwrite(str(img), np.full((180, 320, 3), 255, dtype=np.uint8))
    wav = tmp_path / "audio.wav"
    with wave.open(str(wav), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(bytes(64000))
    event = AnnotationEvent(id="write", action="write_math", latex="x=7", start_time=.65, end_time=1.1)
    plan = AnnotationPlan(total_duration=2, events=[event])
    stroke = InkStroke([(32, 45), (68, 45), (80, 66)], "#101010", 2.8,
                       start_time=.65, end_time=1.1, event_id="write")
    good = ResolvedScene([stroke])
    rendered = replace(good, strokes=[] if shift is None else [
        replace(stroke, start_time=stroke.start_time+shift, end_time=stroke.end_time+shift)])
    out = tmp_path / "video.mp4"
    render_video_mp4(img, wav, rendered, 2, out,
                     Settings(output_fps=15, use_videotoolbox=False, enable_pen_cursor=False))
    issues, verified = audit_encoded_ink(out, img, plan, good, 150)
    assert (not issues, verified) == ((True, 1) if shift == 0 else (False, 0)), issues


def test_spoken_formula_cannot_pass_on_highlighting_alone():
    from annotator.checkers.evidence import audit_plan_evidence
    from annotator.schema import BrainSolution, TranscriptSegment, VerifiedTranscript, WordToken

    t = VerifiedTranscript(full_text="x equals seven", duration_sec=2, words=[
        WordToken(id=0, text="x", start=.3, end=.4, source="sarvam"),
        WordToken(id=1, text="equals", start=.4, end=.65, source="sarvam"),
        WordToken(id=2, text="seven", start=.65, end=.9, source="sarvam"),
    ], segments=[TranscriptSegment(id=0, text="x equals seven", start=.3, end=.9,
                                   intent="state_formula", word_start_id=0, word_end_id=2)])
    brain = BrainSolution(problem_summary="Example", final_answer_text="7", final_answer_latex="7")
    event = AnnotationEvent(id="step", action="highlight", start_time=.3, end_time=.9,
                            anchor_word_start_id=0, anchor_word_end_id=2, spoken_quote="x equals seven")
    plan = AnnotationPlan(total_duration=2, events=[event])
    assert audit_plan_evidence(plan, brain, t)
    event = event.model_copy(update={"action": "write_math", "latex": "x=7"})
    assert not audit_plan_evidence(plan.model_copy(update={"events": [event]}), brain, t)


def test_combination_label_places_indices_above_and_below_left():
    from annotator.ink.math_layout import layout_math_expression

    strokes, _ = layout_math_expression(r"\prescript{8}{5}{C}", 0, 0, 32, "#111111", 2)
    top, middle, bottom = [layout_math_expression(tex, 0, 0, 32, "#111111", 2)[0]
                           for tex in ("8", "C", "5")]
    assert len(strokes) == len(top) + len(middle) + len(bottom)
    a = [p for s in strokes[:len(top)] for p in s.points]
    b = [p for s in strokes[len(top):len(top)+len(middle)] for p in s.points]
    c = [p for s in strokes[-len(bottom):] for p in s.points]
    assert max(x for x, _ in a+c) < max(x for x, _ in b)
    assert min(y for _, y in a) < min(y for _, y in b)
    assert max(y for _, y in b) < max(y for _, y in c)


def test_cube_root_retains_visible_index():
    from annotator.ink.math_layout import layout_math_expression
    root, plain = layout_math_expression(r"\sqrt{x}", 0, 0, 30, "#111111", 2)
    cube, indexed = layout_math_expression(r"\sqrt[3]{x}", 0, 0, 30, "#111111", 2)
    assert len(cube) > len(root) and indexed.x2 > plain.x2
    assert min(x for x, _ in cube[0].points) < min(x for x, _ in cube[len(cube)-len(root)].points)


def test_unparseable_work_is_not_reported_verified():
    from annotator.brain import verify_solution_with_sympy
    from annotator.schema import BrainSolution, BrainStep
    b = BrainSolution(
        problem_summary="Draft", final_answer_text="5", final_answer_latex="5",
        steps=[BrainStep(step_number=1, description="Broken calculation", latex="2+3=5",
                         sympy_check_expr="Eq(2+3, 5) / ... )")],
    )
    passed, details = verify_solution_with_sympy(b)
    assert not passed and "unparseable" in details


def test_spoken_fraction_form_is_preserved():
    from annotator.checkers.evidence import _fraction_was_written_as_decimal
    assert _fraction_was_written_as_decimal("seven by two", "3.5")
    assert _fraction_was_written_as_decimal("The answer is one over twenty seven.", "a=0.037")
    assert not _fraction_was_written_as_decimal("seven by two", r"\frac{7}{2}")
    assert not _fraction_was_written_as_decimal("one by two x", "0.5x")
    assert not _fraction_was_written_as_decimal("three point five", "3.5")
