"""Offline regression: preserve each explicitly spoken distance operation."""
import pytest

from annotator.checkers.spoken_steps import SpokenChecklist, SpokenStep, audit_spoken_steps, checklist_windows, with_measured_distance_context
from annotator.pipeline import _plan_point_distance
from annotator.schema import BBox, SlideElement, SlideLayout, VerifiedTranscript, WordToken, TranscriptSegment


@pytest.mark.parametrize("x2,y2,dx,dy,xx,yy,total,result", [
    (4,6,3,4,9,16,25,5),
    (6,14,5,12,25,144,169,13),
])
def test_distance_plan_preserves_spoken_operations(x2,y2,dx,dy,xx,yy,total,result):
    layout = SlideLayout(
        width=1280, height=720,
        elements=[SlideElement(id="question", role="question_text",
                              text=f"Find the distance between the points A (1, 2) and B ({x2}, {y2}).",
                              bbox=BBox(x1=20,y1=20,x2=550,y2=90))],
        work_zone=BBox(x1=20,y1=100,x2=1250,y2=710),
        diagram_zone=BBox(x1=900,y1=100,x2=1250,y2=710),
    )
    clauses = [
        ("under root of x2 minus x1 whole square plus y2 minus y1 whole square",
         r"\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}"),
        ("if there is z coordinate we will also write", None),
        ("plus z2 minus z1 whole square", r"+(z_2-z_1)^2"),
        (f"{x2} minus 1 whole square", rf"({x2}-1)^2"),
        (f"{y2} minus 2 whole square", rf"({y2}-2)^2"),
        (f"under root of {dx} square plus {dy} square", rf"\sqrt{{{dx}^2+{dy}^2}}"),
        (f"under root of {xx} plus {yy}", rf"\sqrt{{{xx}+{yy}}}"),
        (f"under root {total}", rf"\sqrt{{{total}}}"),
        (f"d is equal to {result} units", f"d={result}"),
    ]
    words, steps = [], []
    for i,(quote,visible) in enumerate(clauses):
        first=len(words)
        # The independent matcher requires exact measured boundaries.
        text=quote.split()
        if i in (5,6,7):
            text=text[1:]
        if i==8:
            text=text[:-1]
        full=quote.split()
        for value in full:
            j=len(words)
            words.append(WordToken(id=j,text=value,start=j*.45,end=j*.45+.40,source="sarvam"))
        if visible:
            offset=1 if i in (5,6,7) else 0
            tail=1 if i==8 else 0
            steps.append(SpokenStep(label=f"operation {i}",first_word_id=first+offset,
                                    last_word_id=len(words)-1-tail,quote=" ".join(text),kind="math",visible=visible))
    tr=VerifiedTranscript(full_text=" ".join(w.text for w in words),duration_sec=words[-1].end+1,words=words)
    plan=_plan_point_distance(layout,tr)
    assert plan is not None
    windows,issues=checklist_windows(SpokenChecklist(steps=steps),tr)
    assert not issues
    missing,matched,issues=audit_spoken_steps(plan,windows,.22)
    assert not missing and not issues and len(matched)==8
    assert len([e for e in plan.events if e.action=="write_math"])==8
    assert _plan_point_distance(layout,tr.model_copy(update={"words":words[:-2]})) is None


def test_distance_spoken_lead_ins_are_not_new_operations_and_values_are_written():
    layout=SlideLayout(width=1280,height=720,
        elements=[SlideElement(id="q",role="question_text",text="Find the distance between the points A (1, 2) and (4, 6).",
                              bbox=BBox(x1=20,y1=20,x2=550,y2=90)),
                  SlideElement(id="opt_C",role="option_C",text="C. 5 units",bbox=BBox(x1=20,y1=100,x2=150,y2=140))],
        work_zone=BBox(x1=200,y1=150,x2=1250,y2=710),
        diagram_zone=BBox(x1=900,y1=150,x2=1250,y2=710))
    parts=[
        ("We know that distance between two points is given as","state_formula",None,0,0),
        ("under root of x2 minus x1 whole square plus y2 minus y1 whole square","state_formula",r"\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}",0,0),
        ("if there is z coordinate we will also write","explain_concept",None,0,0),
        ("plus z2 minus z1 whole square","explain_concept",r"+(z_2-z_1)^2",0,0),
        ("So doing this calculation we","substitute_values",None,0,0),
        ("will get x2 as 4","substitute_values",None,0,0),
        ("4 minus 1 whole square","substitute_values",r"(4-1)^2",0,0),
        ("plus y2 is 6 so we will","substitute_values",None,0,0),
        ("6 minus 2 whole square","substitute_values",r"(6-2)^2",0,0),
        ("So D comes out to be under","calculate_step",None,0,0),
        ("root of 3 square plus 4 square","calculate_step",r"\sqrt{3^2+4^2}",0,0),
        ("under root of 9 plus 16","calculate_step",r"\sqrt{9+16}",1,0),
        ("under root 25","calculate_step",r"\sqrt{25}",1,0),
        ("So the answer will be","conclude_answer",None,0,0),
        ("D is equal to 5 units","conclude_answer","d=5",0,1),
        ("Okay So option number C will be the answer","conclude_answer",None,0,0),
    ]
    words=[]; segments=[]; steps=[]
    for i,(text,intent,visible,off,tail) in enumerate(parts):
        a=len(words)
        for token in text.split():
            j=len(words)
            words.append(WordToken(id=j,text=token,source="sarvam",start=j*.35,end=j*.35+.32))
        b=len(words)-1
        segments.append(TranscriptSegment(id=i,text=text,start=words[a].start,end=words[b].end,word_start_id=a,word_end_id=b,intent=intent))
        if visible:
            steps.append(SpokenStep(label=f"step {i}",first_word_id=a+off,last_word_id=b-tail,
                                    quote=" ".join(w.text for w in words[a+off:b-tail+1]),kind="math",visible=visible))
    tr=VerifiedTranscript(full_text=" ".join(w.text for w in words),words=words,segments=segments,duration_sec=words[-1].end+1)
    extracted=SpokenChecklist(steps=steps)
    assert checklist_windows(extracted,tr)[1]  # missing facts and disconnected lead-ins are caught
    c=with_measured_distance_context(extracted,tr)
    windows,flags=checklist_windows(c,tr)
    assert not flags
    plan=_plan_point_distance(layout,tr)
    assert plan is not None
    miss,matched,issues=audit_spoken_steps(plan,windows,.22)
    assert not miss and not issues and len(matched)==11
    # An unfamiliar arithmetic clause is not suppressed.
    bogus=segments[4].model_copy(update={"text":"subtract seven from three"})
    bad=tr.model_copy(update={"segments":[bogus if x.id==bogus.id else x for x in segments]})
    assert checklist_windows(with_measured_distance_context(extracted,bad),bad)[1]
