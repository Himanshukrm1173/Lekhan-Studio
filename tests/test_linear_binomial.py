from annotator.algebra_plan import solve_linear_binomial
from annotator.schema import BBox, SlideElement, SlideLayout


def layout(formula, heading="Check whether the following are quadratic equations"):
    box = BBox(x1=0, y1=0, x2=100, y2=25)
    return SlideLayout(width=200, height=160, work_zone=box, diagram_zone=box, elements=[
        SlideElement(id="heading", role="question_text", text=heading, bbox=box),
        SlideElement(id="formula", role="question_formula", text=formula, bbox=box),
    ])


def test_q8_linear_equation_solves_exactly():
    solved = solve_linear_binomial(layout("(iii)(x-2)(x+1)=(x-1)(x+3)"))
    assert solved is not None and solved.sympy_verified
    assert solved.final_answer_text == "Linear, not quadratic."
    assert solved.steps[-1].latex == r"x=\frac{1}{3}"


def test_binomial_solver_abstains_outside_supported_case():
    assert solve_linear_binomial(layout("(x-2)(x+1)=(x-1)(x+0)")) is None
    assert solve_linear_binomial(layout("(x-2)(x+1)=2(x-1)(x+3)")) is None
    assert solve_linear_binomial(layout("(x-2)(x+1)=(x-1)(x+3)", "Find the area")) is None


def test_q8_keeps_both_relocated_square_terms_until_spoken_cancellation():
    from annotator.algebra_plan import audit_relocated_terms, plan_linear_cancellation
    from annotator.schema import VerifiedTranscript, WordToken

    speech = (
        "check whether the following are quadratic equations standard form ax² "
        "plus में b x plus में c equal में 0 where a not equal to 0 "
        "solve करते हैं x square x को plus 1 तो plus x minus 2 को x "
        "तो minus 2 x तो -2 equal में x को x से multiply "
        "तो x square x को 3 से plus में 3x -1 को x से करेंगे तो x -1 को 3 से तो -3 right "
        "थोड़ा आगे solve तो x square plus x minus 2x minus x minus 2 equal में x square plus "
        "3x minus x plus में 2x minus में 3 "
        "x square और x square को इधर लेके आएँगे तो minus x square minus x plus 2x "
        "को इधर side लेके आएँगे तो minus 2x -2 यहाँ पे पहले से ही है "
        "and -3 को इधर लेके आएँगे तो +3 equal में 0 हो जाएगा "
        "x square and x square cancel हो जाएगा -3x हो गया +1 हो जाएगा equal में 0 "
        "therefore it is not a quadratic equation"
    )
    words = [WordToken(id=i, text=w, source="sarvam", start=i*0.28, end=i*0.28+0.23)
             for i, w in enumerate(speech.split())]
    t = VerifiedTranscript(full_text=speech, words=words, duration_sec=words[-1].end+1)
    plan = plan_linear_cancellation(layout("(iii)(x-2)(x+1)=(x-1)(x+3)"), t)
    assert plan is not None
    ev = {e.id: e for e in plan.events}
    assert ev["algebra_move_left_sq"].latex == "x^2"
    assert ev["algebra_move_right_sq"].latex == "-x^2"
    assert ev["algebra_move_c"].latex == "+3"
    assert ev["algebra_move_zero"].latex == "=0"
    cuts = [e for e in plan.events if e.action == "strikethrough"]
    assert {e.from_event_id for e in cuts} == {"algebra_move_left_sq", "algebra_move_right_sq"}
    assert all(e.start_time > ev[e.from_event_id].end_time for e in cuts)
    assert all(words[e.anchor_word_start_id].text == "cancel" for e in cuts)

    # The operand -1 is spoken earlier, but the result at this cue is only x.
    assert ev["algebra_rhs_x"].action == "side_note"
    assert ev["algebra_rhs_x"].text == "Audio: x"
    assert ev["algebra_rhs_x"].latex == ""
    assert ev["algebra_rhs_x"].spoken_quote == "x"
    assert "Right-hand expansion" in audit_relocated_terms(plan)[0]
    assert any(e.latex == "+2x-3" for e in plan.events)
    missing = plan.model_copy(update={"events": [e for e in plan.events if e.id != "algebra_move_right_sq"]})
    assert any("-x^2" in issue for issue in audit_relocated_terms(missing))

    # Contrast an actually stated sign, not "minus" borrowed from the operand.
    signed_speech = speech.replace("करेंगे तो x -1", "करेंगे तो minus x -1")
    signed_words = [WordToken(id=i, text=w, source="sarvam", start=i*0.28, end=i*0.28+0.23)
                    for i, w in enumerate(signed_speech.split())]
    signed_t = VerifiedTranscript(full_text=signed_speech, words=signed_words,
                                  duration_sec=signed_words[-1].end+1)
    signed = plan_linear_cancellation(layout("(iii)(x-2)(x+1)=(x-1)(x+3)"), signed_t)
    assert signed is not None
    signed_result = next(e for e in signed.events if e.id == "algebra_rhs_x")
    assert signed_result.latex == "-x"
    assert signed_result.spoken_quote == "minus x"
    assert not audit_relocated_terms(signed)
