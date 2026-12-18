"""Keep the sign-pattern lesson anchored to speech, including factor cancellation."""
import pytest

from annotator.checkers.spoken_steps import _same_written_math, SpokenStep, audit_spoken_steps
from annotator.factors import cancellable_factor
from annotator.gap_plan import plan_sign_gaps, solve_sign_gaps
from annotator.ink.solver import resolve_scene_layout
from annotator.schema import BBox, SlideElement, SlideLayout, VerifiedTranscript, WordToken


def _lesson(removal=True):
    box = BBox(x1=30, y1=90, x2=1130, y2=760)
    question = SlideElement(id="q", role="question_text", bbox=BBox(x1=20, y1=5, x2=900, y2=65),
                            text="7 positive and 5 negative numbers in a row so that no 2 negative signs occur together")
    layout = SlideLayout(width=1200, height=800, work_zone=box, diagram_zone=box, elements=[question])
    text = ("7 positive signs then I write 1 2 3 4 5 6 7 8 choosing 5 places out of 8 "
            "8C5 8 into 7 into 6 divided by 3 into 2 into 1 8C5 is equal to 8C3 "
            "nCr this is also equal to nC n minus r 3 2s are 6 "
            + ("चला गया " if removal else "") + "56 different ways 8 C 5")
    words = [WordToken(id=i, text=w, start=i*.35, end=i*.35+.3, source="sarvam")
             for i, w in enumerate(text.split())]
    return layout, VerifiedTranscript(full_text=text, words=words, duration_sec=words[-1].end + .5)


def test_sign_patterns_and_distinct_numbers_are_not_confused():
    layout, transcript = _lesson()
    solution = solve_sign_gaps(layout)
    assert "56 sign patterns" in solution.final_answer_text
    assert "33,868,800" in solution.final_answer_text
    assert _same_written_math(r"\prescript{8}{5}{C}", "8C_5")
    assert _same_written_math(r"\prescript{8}{5}{C}", "8C5")
    assert not _same_written_math(r"\prescript{8}{5}{C}", "5C_8")
    assert not plan_sign_gaps(layout, transcript.model_copy(update={"words": []}))


def test_cancellation_uses_the_actual_factor_and_denominator():
    layout, transcript = _lesson()
    plan = plan_sign_gaps(layout, transcript)
    cut, = [e for e in plan.events if e.action == "strikethrough"]
    scene = resolve_scene_layout(layout, plan)
    lines = [s.bbox() for s in scene.strokes if s.event_id == cut.id]
    assert len(lines) == 2 and lines[0].y2 < lines[1].y1
    assert lines[0].width < lines[1].width / 3
    for stroke in scene.strokes:
        if stroke.event_id != cut.from_event_id or stroke.fraction_part != "numerator":
            continue
        assert lines[0].intersects(stroke.bbox()) == (stroke.math_glyph == "6")
    step = SpokenStep(label="cancel", first_word_id=cut.anchor_word_start_id,
                      last_word_id=cut.anchor_word_end_id, quote="6", kind="strike", visible="6")
    assert not audit_spoken_steps(plan, [(step, cut.start_time, cut.end_time)], .22)[0]
    assert not any(e.action == "strikethrough" for e in plan_sign_gaps(*_lesson(False)).events)


@pytest.mark.parametrize("expr", [r"\frac{6+7}{3\times2}", r"\frac{6\times6}{3\times2}",
                                  r"\frac{6}{5}", r"x=\frac{6}{6}", r"\frac{16}{6}"])
def test_ambiguous_or_unequal_factors_are_never_struck(expr):
    assert not cancellable_factor(expr, "6")
