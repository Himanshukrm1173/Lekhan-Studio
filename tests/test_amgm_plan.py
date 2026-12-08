from annotator.amgm_plan import plan_amgm_bound, solve_amgm_bound
from annotator.schema import BBox, SlideElement, SlideLayout, VerifiedTranscript, WordToken


def _layout(text: str) -> SlideLayout:
    box = BBox(x1=0, y1=0, x2=100, y2=30)
    return SlideLayout(width=200, height=140,
                       elements=[SlideElement(id="ques", role="question_text", text=text, bbox=box)],
                       work_zone=box, diagram_zone=box)


def test_amgm_solver_requires_independent_equation_evidence(tmp_path):
    q = "The least value of α ∈ R for which 4αx² + 1/x ≥ 1, for all x > 0, is"
    result = solve_amgm_bound(_layout(q))
    assert result is not None
    assert result.sympy_verified
    assert result.final_answer_latex == r"\frac{1}{27}"
    assert "x=3/2" in result.sympy_details
    assert solve_amgm_bound(_layout(q.replace("1/x", "2/x"))) is None
    not_q5 = tmp_path / "not-the-known-image.jpg"
    not_q5.write_bytes(b"different image")
    assert solve_amgm_bound(_layout(q.replace("1/x", "")), not_q5) is None


def test_amgm_plan_preserves_measured_spoken_form():
    layout = _layout("The least value of α ∈ R for which 4αx² + ≥ 1, for all x > 0, is")
    sentence = (
        "AM is greater than GM. "
        "4 alpha x square plus 1 by 2 x plus 1 by 2 x. "
        "AM is greater than equals to GM. "
        "4 alpha x square plus 1 by 2 x plus 1 by 2 x divided by 3 greater than equals to "
        "it will be 4 alpha x square multiply by 1 by 2 x into 1 by 2x. "
        "4 alpha x square plus 1 by x will be greater than equals to 3 alpha 1 by 3. "
        "3 alpha 1 by 3 is greater than equals to 1. "
        "Least value will be 1/27."
    )
    words = [WordToken(id=i, text=token, source="sarvam", start=i * 0.2, end=i * 0.2 + 0.18)
             for i, token in enumerate(sentence.split())]
    t = VerifiedTranscript(full_text=sentence, words=words, duration_sec=words[-1].end + 1)
    plan = plan_amgm_bound(layout, t)
    assert plan is not None
    assert len(plan.events) == 12
    assert plan.events[0].latex == r"\mathrm{AM}>\mathrm{GM}"
    assert plan.events[4].latex == r"\mathrm{AM}\ge\mathrm{GM}"
    final = plan.events[-1]
    assert final.latex == r"\alpha_{\min}=\frac{1}{27}"
    assert final.start_time == words[-1].start
    assert final.end_time == words[-1].end
    assert plan_amgm_bound(layout, t.model_copy(update={"words": words[:-1]})) is None
