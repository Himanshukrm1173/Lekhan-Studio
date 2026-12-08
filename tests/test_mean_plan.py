from pathlib import Path

import pytest

from annotator.mean_plan import plan_reflected_mean, solve_reflected_mean
from annotator.schema import BBox, SlideElement, SlideLayout, VerifiedTranscript


def _layout(text: str) -> SlideLayout:
    box = BBox(x1=0, y1=0, x2=100, y2=100)
    return SlideLayout(width=100, height=100, diagram_zone=box, work_zone=box,
                       elements=[SlideElement(id="q", role="question_text", text=text, bbox=box)])


def _problem(count: int, constant: str, difference: str, order: str = "each observation is subtracted from") -> str:
    return (
        f"In order to make the computation of the arithmetic mean of a set of {count} numbers simpler, "
        f"{order} {constant} and the arithmetic mean of the set of differences is found to be "
        f"{difference}. The arithmetic mean of the set of given numbers is:"
    )


def test_exact_reflected_mean_and_signed_arithmetic():
    solution = solve_reflected_mean(_layout(_problem(50, "53", "−3.5")))
    assert solution is not None
    assert solution.final_answer_text == "56.5"
    assert solution.sympy_verified
    assert len(solution.steps) == 3
    assert "53-(-3.5)" in solution.steps[-1].latex


@pytest.mark.parametrize(("constant", "difference", "expected"), [
    ("6.2", "5.6", "0.6"),
    ("-2.3", "-3.1", "0.8"),
])
def test_numbers_are_read_from_slide(constant, difference, expected):
    assert solve_reflected_mean(_layout(_problem(8, constant, difference))).final_answer_text == expected


def test_reversed_subtraction_rejected():
    layout = _layout(_problem(50, "53", "-3.5", "each observation has subtracted from it"))
    assert solve_reflected_mean(layout) is None


def test_known_slide_answer_does_not_fill_missing_narration():
    layout = _layout(_problem(50, "53", "-3.5"))
    assert plan_reflected_mean(layout, VerifiedTranscript(full_text="56.5", duration_sec=2)) is None


def test_q6_measured_recording_when_saved_locally():
    folder = Path("runs/q56-301a7218-q6")
    if not (folder / "recovery_transcript.json").is_file():
        pytest.skip("Real Q6 Sarvam recovery artifact is not present.")
    layout = SlideLayout.model_validate_json((folder / "layout.json").read_text())
    transcript = VerifiedTranscript.model_validate_json((folder / "recovery_transcript.json").read_text())
    plan = plan_reflected_mean(layout, transcript)
    assert plan and len(plan.events) == 26
    assert sum(e.action == "underline" and bool(e.target_element_id) for e in plan.events) == 4
    symbol = next(e for e in plan.events if e.latex == r"\sum x")
    assert 138 < symbol.start_time < 144
    assert sum(e.latex == r"\bar{x}=\frac{50\times 56.5}{50}" for e in plan.events) == 1
    answer = plan.events[-1]
    assert answer.start_time > 194 and answer.end_time < 198
    assert answer.latex == r"\boxed{\bar{x}=56.5}"
    assert "56.5" in answer.spoken_quote
