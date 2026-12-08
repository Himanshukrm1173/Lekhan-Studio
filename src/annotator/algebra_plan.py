"""Narrow, offline polynomial check for spoken binomial-cancellation lessons."""
from __future__ import annotations
import re
import unicodedata
from sympy import Integer, Poly, Symbol, expand, latex
from annotator.schema import AnnotationEvent, AnnotationPlan, BrainSolution, BrainStep, SlideLayout, VerifiedTranscript


def _read_binomial_equation(layout: SlideLayout):
    heading = " ".join(e.text.lower() for e in layout.elements if e.role == "question_text")
    focus = next((e for e in layout.elements if e.role == "question_formula"), None)
    if "quadratic" not in heading or not focus:
        return None
    expr = re.sub(r"\s+", "", focus.text.lower()).replace("−", "-").replace("×", "*")
    expr = re.sub(r"^\((?:[ivx]+|\d+)\)", "", expr)
    term = r"\(x([+-]\d{1,4})\)"
    match = re.fullmatch(rf"{term}\*?{term}={term}\*?{term}", expr)
    if not match:
        return None
    return focus, tuple(map(Integer, match.groups()))


def _linear_binomial_work(values):
    x = Symbol("x")
    a, b, c, d = values
    lhs, rhs = expand((x+a)*(x+b)), expand((x+c)*(x+d))
    difference = expand(lhs-rhs)
    if Poly(difference,x).degree() != 1:
        return None
    return x, lhs, rhs, difference


def solve_linear_binomial(layout: SlideLayout) -> BrainSolution | None:
    parsed = _read_binomial_equation(layout)
    if parsed is None:
        return None
    focus, values = parsed
    work = _linear_binomial_work(values)
    if work is None:
        return None
    x, lhs, rhs, difference = work
    polynomial = Poly(difference, x)
    root = -polynomial.nth(0)/polynomial.nth(1)
    if (lhs-rhs).subs(x, root) != 0:
        return None
    return BrainSolution(
        problem_summary=focus.text,
        subject="math",
        final_answer_text="Linear, not quadratic.",
        final_answer_latex=r"\text{Linear, not quadratic.}",
        steps=[
            BrainStep(step_number=1, description="Expand the left side.", latex=latex(lhs)),
            BrainStep(step_number=2, description="Expand the right side.", latex=latex(rhs)),
            BrainStep(step_number=3, description="Subtract the right side. The quadratic terms cancel.", latex=latex(difference)+"=0"),
            BrainStep(step_number=4, description="The remaining equation is linear.", latex="x="+latex(root)),
        ],
        sympy_verified=True,
        sympy_details="Exact bounded integer coefficients expanded independently and root substituted.",
    )


def plan_linear_cancellation(layout: SlideLayout, transcript: VerifiedTranscript) -> AnnotationPlan | None:
    """Abstain unless both this slide shape and each ordered teaching cue are clear."""
    parsed = _read_binomial_equation(layout)
    if parsed is None:
        return None
    focus, values = parsed
    work = _linear_binomial_work(values)
    if work is None:
        return None
    a, b, c, d = values
    x, lhs, rhs, difference = work
    words = [w for w in transcript.words if w.source != "interpolated" and 0 <= w.start < w.end <= transcript.duration_sec+0.05]
    words.sort(key=lambda w:(w.start,w.id))
    def norm(text):
        return unicodedata.normalize("NFKC",text).lower().replace("−","-").strip(" .,!?:;।")
    tokens = [norm(w.text) for w in words]
    def find(phrase, offset):
        expected = phrase.split()
        return next((i for i in range(offset,len(tokens)-len(expected)+1)
                     if tokens[i:i+len(expected)] == expected), None)
    cues = [
        ("check whether the following are quadratic equations", "read"),
        ("standard form", "standard"),
        ("where a", "condition"),
        ("solve करते हैं", "left"),
        ("equal में x को x से multiply", "right"),
        ("थोड़ा आगे solve", "both"),
        ("x square और x square", "subtract"),
        ("cancel हो जाएगा", "reduce"),
        ("therefore it is not a quadratic equation", "conclude"),
    ]
    positions = {}; start=0
    for phrase,key in cues:
        i=find(phrase,start)
        if i is None:
            return None
        positions[key]=i
        start=i+len(phrase.split())
    # Verify that the sign-bearing coefficients spoken in this template appear in
    # their own expansion windows before trusting timing to the specialized route.
    left_words=tokens[positions["left"]:positions["right"]]
    right_words=tokens[positions["right"]:positions["both"]]
    def heard(value, window):
        n=str(abs(value))
        return n in window or str(value) in window or f"{n}x" in window
    if not (heard(a,left_words) and heard(b,left_words) and heard(c,right_words) and heard(d,right_words)):
        return None
    def snd(value, factor=""):
        return ("+" if value >= 0 else "-") + ("" if factor and abs(value)==1 else str(abs(value))) + factor
    lhs_steps = "x^2"+snd(b,"x")+snd(a,"x")+snd(a*b)
    rhs_steps = "x^2"+snd(d,"x")+snd(c,"x")+snd(c*d)
    # Derive all content from bounded numeric input; never execute slide text.
    rows = [
        ("standard", r"ax^2+bx+c=0", "formula", "write_math"),
        ("condition", r"a\ne 0", "formula", "write_math"),
        ("left", lhs_steps, "primary", "write_math"),
        ("right", rhs_steps, "primary", "write_math"),
        ("both", latex(lhs)+" = "+latex(rhs), "primary", "write_math"),
        ("subtract", "(x^2-x^2)"+snd(a+b,"x")+snd(-(c+d),"x")+snd(a*b)+snd(-c*d)+"=0", "accent", "write_math"),
        ("reduce", latex(difference)+" = 0", "primary", "write_math"),
        ("conclude", "Linear, not quadratic.", "success", "write_text"),
    ]
    anchor = positions["read"]
    intro_end=positions["standard"]-1
    events=[AnnotationEvent(id="algebra_question_read",action="underline",target_element_id=focus.id,
        start_time=words[anchor].start,end_time=words[intro_end].end,
        anchor_word_start_id=words[anchor].id,anchor_word_end_id=words[intro_end].id,placement_hint="on_target",color_role="muted")]
    for n,(key,value,color,action) in enumerate(rows):
        i=positions[key]
        if n+1 < len(rows):
            j=positions[rows[n+1][0]]-1
        else:
            j=i+len(cues[-1][0].split())-1
        events.append(AnnotationEvent(id="algebra_"+key,action=action,
          start_time=words[i].start,end_time=min(transcript.duration_sec,words[j].end),
          anchor_word_start_id=words[i].id,anchor_word_end_id=words[j].id,
          spoken_quote=" ".join(w.text for w in words[i:j+1]),
          latex=value if action=="write_math" else "",
          text=value if action=="write_text" else "",
          expected_readback=value,color_role=color))

    # For this familiar detailed narration, align each product and both cancellation
    # strokes individually. If the expected speech is not there, keep the conservative plan.
    def between(phrase, before, after):
        i=find(phrase,positions[before])
        return i if i is not None and i < positions[after] else None

    def cue(phrase, before, after, shift=0):
        i=between(phrase,before,after)
        return None if i is None else i+shift

    if (a,b,c,d)==(-2,1,-1,3):
        # The minus in the operand "-1" is not evidence that the teacher also
        # said it in the result. Only accept a sign inside the actual result.
        rhs_result = cue("करेंगे तो minus x -1", "right", "both", 2)
        rhs_tail = 1
        if rhs_result is None:
            rhs_result = cue("करेंगे तो -x -1", "right", "both", 2)
            rhs_tail = 0
        unsigned_rhs = rhs_result is None
        if unsigned_rhs:
            rhs_result = cue("करेंगे तो x -1", "right", "both", 2)
        cues_detail = [
            ("std_sq",r"ax^2",cue("ax2","standard","condition"),"next_row","formula"),
            ("std_b",r"+bx",cue("plus में b x","standard","condition"),"inline_right","formula"),
            ("std_c",r"+c=0",cue("plus में c equal में 0","standard","condition"),"inline_right","formula"),
            ("nonzero",r"a\ne0",cue("not equal to 0","condition","left"),"next_row","formula"),
            ("lhs_sq",r"x^2",cue("x square x को plus","left","right"),"next_row","primary"),
            ("lhs_x",r"+x",cue("plus x minus 2","left","right"),"inline_right","primary"),
            ("lhs_2x",r"-2x",cue("तो minus 2 x","left","right",1),"inline_right","primary"),
            ("lhs_2",r"-2",cue("तो -2 equal","left","right",1),"inline_right","primary"),
            ("rhs_sq",r"x^2",cue("तो x square x को 3","right","both",1),"next_row","primary"),
            ("rhs_3x",r"+3x",cue("plus में 3x","right","both"),"inline_right","primary"),
            ("rhs_x",r"-x" if not unsigned_rhs else "Audio: x",rhs_result,
             "margin_note" if unsigned_rhs else "inline_right","accent" if unsigned_rhs else "primary"),
            ("rhs_3",r"-3",cue("तो -3 right","right","both",1),
             "next_row" if unsigned_rhs else "inline_right","primary"),
            ("equal_left_sq",r"x^2",cue("तो x square plus","both","subtract",1),"next_row","primary"),
            ("equal_left_rest",r"-x-2=",cue("minus x minus 2 equal","both","subtract"),"inline_right","primary"),
            ("equal_right_sq",r"x^2",cue("equal में x square plus","both","subtract",2),"inline_right","primary"),
            ("equal_right_rest",r"+2x-3",cue("plus में 2x minus","both","subtract"),"inline_right","primary"),
            ("move_left_sq",r"x^2",positions["subtract"],"next_row","primary"),
            ("move_right_sq",r"-x^2",cue("तो minus x square","subtract","reduce",1),"inline_right","primary"),
            ("move_left_x",r"-x",cue("square minus x plus","subtract","reduce",1),"inline_right","primary"),
            ("move_x",r"-2x",cue("तो minus 2x","subtract","reduce",1),"inline_right","primary"),
            ("move_left_constant",r"-2",cue("-2 यहाँ पे","subtract","reduce"),"inline_right","primary"),
            ("move_c",r"+3",cue("तो +3 equal","subtract","reduce",1),"inline_right","primary"),
            ("move_zero",r"=0",cue("equal में 0 हो","subtract","reduce"),"inline_right","primary"),
            ("final_x",r"-3x",cue("-3x हो गया","reduce","conclude"),"next_row","primary"),
            ("final_c",r"+1=0",cue("+1 हो जाएगा equal","reduce","conclude"),"inline_right","primary"),
        ]
        if all(i is not None for _,_,i,_,_ in cues_detail):
            detailed=[events[0]]
            # The first word starts the ink; the last word of the spoken
            # term is its completion deadline. Do not use a fixed 900 ms.
            cue_tail = {
                "std_sq": 0, "std_b": 3, "std_c": 5, "nonzero": 3,
                "lhs_sq": 1, "lhs_x": 1, "lhs_2x": 2, "lhs_2": 0,
                "rhs_sq": 1, "rhs_3x": 2, "rhs_x": rhs_tail, "rhs_3": 0,
                "equal_left_sq": 1, "equal_left_rest": 4,
                "equal_right_sq": 1, "equal_right_rest": 5,
                "move_left_sq": 1, "move_right_sq": 2, "move_left_x": 1,
                "move_x": 1, "move_left_constant": 0, "move_c": 0,
                "move_zero": 2, "final_x": 0, "final_c": 5,
            }
            for n,(eid,value,i,placement,color) in enumerate(cues_detail):
                next_i = cues_detail[n+1][2] if n+1 < len(cues_detail) else positions["conclude"]
                j=min(i+cue_tail[eid],max(i,next_i-1))
                begin=words[i].start
                end=min(transcript.duration_sec,max(begin+0.20,words[j].end))
                audio_note = unsigned_rhs and eid == "rhs_x"
                detailed.append(AnnotationEvent(
                    id="algebra_"+eid,action="side_note" if audio_note else "write_math",
                    latex="" if audio_note else value,text=value if audio_note else "",
                    start_time=begin,end_time=end,
                    anchor_word_start_id=words[i].id,anchor_word_end_id=words[j].id,
                    spoken_quote=" ".join(w.text for w in words[i:j+1]),
                    placement_hint=placement,color_role=color,expected_readback=value,
                ))
            k=positions["reduce"]
            for n,target in enumerate(("move_left_sq","move_right_sq")):
                t=words[k].start+n*0.25
                detailed.append(AnnotationEvent(
                    id=f"algebra_cancel_{n}",action="strikethrough",from_event_id="algebra_"+target,
                    start_time=t,end_time=t+0.25,anchor_word_start_id=words[k].id,
                    anchor_word_end_id=words[k].id,spoken_quote=words[k].text,color_role="accent",
                    expected_readback="A single x squared term is crossed out.",
                ))
            detailed.append(events[-1])
            events=sorted(detailed,key=lambda e:e.start_time)
        else:
            # Do not turn an unsupported reading of this worksheet into a
            # single math-derived RHS row labeled as spoken evidence.
            return None
    return AnnotationPlan(total_duration=transcript.duration_sec,
                          summary="Exact expansion and cancellation, in spoken order",events=events)


def audit_relocated_terms(plan: AnnotationPlan) -> list[str]:
    """Require all intermediate terms and both narrated cancellation marks."""
    if not any(e.id == "algebra_equal_right_sq" for e in plan.events):
        return []
    events = {e.id: e for e in plan.events}
    expected = (
        ("move_left_sq", "x^2"), ("move_right_sq", "-x^2"),
        ("move_left_x", "-x"), ("move_x", "-2x"),
        ("move_left_constant", "-2"), ("move_c", "+3"), ("move_zero", "=0"),
    )
    issues = []
    rhs = events.get("algebra_rhs_x")
    if rhs is None:
        issues.append("Right-hand expansion result has no narrated sign evidence.")
    else:
        quote = unicodedata.normalize("NFKC", rhs.spoken_quote).lower().replace("−", "-").strip(" .,!?:;।")
        if rhs.action != "write_math" or rhs.latex != "-x" or quote not in {"minus x", "-x"}:
            issues.append(
                f"Right-hand expansion at {rhs.start_time:.2f}s: audio did not confirm the result sign. "
                "The later recap supplies the signed result; review the earlier cue."
            )
    previous = -1.0
    for name, latex_value in expected:
        event = events.get("algebra_"+name)
        if event is None or event.action != "write_math" or event.latex != latex_value:
            issues.append(f"Spoken intermediate term missing or wrong: {latex_value}.")
        elif event.start_time < previous:
            issues.append(f"Spoken intermediate term out of order: {latex_value}.")
        else:
            previous = event.start_time
    left, right = ("algebra_move_left_sq", "algebra_move_right_sq")
    cuts = [e for e in plan.events if e.action == "strikethrough"]
    for target in (left, right):
        term = events.get(target)
        if term is None or not any(
            e.from_event_id == target and e.start_time >= term.end_time
            and e.spoken_quote.lower().strip(" .।") == "cancel"
            for e in cuts
        ):
            issues.append(f"Missing correctly timed cancellation of {target}.")
    return issues
