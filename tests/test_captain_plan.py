from annotator.captain_plan import audit_captain_selection, plan_captain_selection, solve_captain_selection
from annotator.schema import AnnotationEvent, BBox, SlideElement, SlideLayout, VerifiedTranscript, WordToken


def _layout(caption="A debate club consists of 6 girls and 4 boys. A team of 4 members is selected, including the selection of a captain from among these 4 members. At most one boy."):
    box = BBox(x1=0, y1=0, x2=100, y2=30)
    return SlideLayout(width=200, height=140, elements=[
        SlideElement(id="question", role="question_text", text=caption, bbox=box),
        SlideElement(id="option_a", role="option_A", text="(A) 380", bbox=box),
    ], work_zone=box, diagram_zone=box)


_SPEECH = (
    "Job 1 is to select four members of a team and job 2 is to select the captain. The team has to include at most one boy. Four girls zero boys or three girls and one boy. "
    "6 C 4 into 4C0. 6C3 into 4C1. "
    "6C4 plus 6C3 into four. "
    "6C4 can also be will be written as 6 into 5 into 4 into 3 by 4 into 3 into 2 into 1 "
    "plus 6 into 5 into 4 by 3 into 2 into 1 into 4. "
    "Cancel 4. Cancel 6. 15 plus. Cancel 6. 20 into 4 80. "
    "95 possible teams. selecting the captain is select one of the four members. That is 4 ways. Total number of ways is equal to 4 into 95 is equal to 380. The answer is A."
)


def _transcript(speech=_SPEECH):
    words = [WordToken(id=i, text=w, source="sarvam", start=i*0.28, end=i*0.28+0.25)
             for i, w in enumerate(speech.split())]
    return VerifiedTranscript(full_text=speech, duration_sec=words[-1].end+1, words=words)


def test_independent_captain_solver_requires_complete_compatible_slide():
    ans = solve_captain_selection(_layout())
    assert ans is not None and ans.sympy_verified
    assert (ans.final_answer_text, ans.correct_option) == ("380", "A")
    assert "15+80=95" in [s.latex for s in ans.steps]
    assert solve_captain_selection(_layout("At most one boy; selection of a captain from among these 4 members.")) is None
    changed = _layout()
    changed.elements[0].text = changed.elements[0].text.replace("6 girls", "7 girls")
    assert solve_captain_selection(changed) is None


def test_narrated_factors_and_captain_reveal_are_distinct():
    t = _transcript()
    result = plan_captain_selection(_layout(), t)
    assert result is not None and not audit_captain_selection(result)
    events = {e.id: e for e in result.events}
    assert events["captain_choose_zero"].latex == r"\prescript{6}{4}{C}\times\prescript{4}{0}{C}"
    assert r"\frac" in events["captain_fraction_zero"].latex
    assert events["captain_cancel_four"].text == "Cancel 4"
    assert events["captain_team_total"].text == "95 teams"
    late = events["captain_answer_a"]
    assert late.start_time > events["captain_final_product"].end_time
    assert t.words[late.anchor_word_start_id].text == "A."
    assert len([e for e in result.events if e.target_element_id]) == 1
    premature = AnnotationEvent(id="incorrect", action="highlight", target_element_id=late.target_element_id,
                                 start_time=0, end_time=1)
    assert any("early" in s for s in audit_captain_selection(result.model_copy(update={"events": [premature, *result.events]})))


def test_missing_working_or_wrong_option_abstains():
    assert plan_captain_selection(_layout(), _transcript(_SPEECH.replace("4C1", "4C2"))) is None
    assert plan_captain_selection(_layout(), _transcript(_SPEECH.replace("answer is A", "answer is B"))) is None
    plan = plan_captain_selection(_layout(), _transcript())
    no_fraction = [e for e in plan.events if e.id != "captain_fraction_zero"]
    assert any("fraction_zero" in s for s in audit_captain_selection(plan.model_copy(update={"events": no_fraction})))
