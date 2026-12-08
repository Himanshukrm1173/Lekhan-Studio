from annotator.checkers.listening_checker import _patch_in_target, _RelistenPatchOut
from annotator.checkers.coverage import transcript_for_planning, covers_written_clause
from annotator.planner import _explicit_option, _filter_option_events
from annotator.schema import AnnotationEvent, BrainSolution, TranscriptSegment, VerifiedTranscript, WordToken


def test_article_cannot_reveal_answer_and_mentions_only_allow_neutral_highlight():
    assert _explicit_option("select four members of a team") is None
    assert _explicit_option("the answer is a number") is None
    assert _explicit_option("a team with one boy; option B") == "B"
    brain = BrainSolution(problem_summary="Example", correct_option="A", final_answer_text="380", final_answer_latex="380")
    texts = ["select four members of a team", "read option A", "380. So the answer is A."]
    transcript = VerifiedTranscript(full_text=" ".join(texts), duration_sec=12, segments=[
        TranscriptSegment(id=i, text=t, start=i*4, end=i*4+3, intent="explain_concept")
        for i,t in enumerate(texts)
    ])
    def event(i, action):
        return AnnotationEvent(id=str(i), action=action, target_element_id="opt_A",
                               start_time=i*4+1,end_time=i*4+2,color_role="success")
    events = _filter_option_events([event(0,"highlight"), event(1,"highlight"), event(1,"checkmark"), event(2,"checkmark")],transcript,brain)
    assert [(e.id,e.action,e.color_role) for e in events] == [
        ("1","highlight","muted"),("2","checkmark","success")
    ]


def test_raw_acoustic_combination_is_math_and_highlight_is_not_coverage():
    words = [WordToken(id=i,text=w,source="sarvam",start=i*.5,end=(i+1)*.5)
             for i,w in enumerate("6C4 into 4C0".split())]
    t = VerifiedTranscript(full_text="",duration_sec=2,words=words)
    t,_,_ = transcript_for_planning(t)
    seg = t.segments[0]
    assert seg.intent == "calculate_step"
    highlight = AnnotationEvent(id="h",action="highlight",start_time=0,end_time=1.5)
    assert not covers_written_clause(highlight,seg)


def test_relisten_rejects_padding_and_wrong_segment():
    good = _RelistenPatchOut(segment_id=3,repaired_text="minus x",confidence=.99,clip_start=2,clip_end=3)
    assert _patch_in_target(good,3,1.5,4.5)
    assert not _patch_in_target(good.model_copy(update={"clip_start":1.0}),3,1.5,4.5)
    assert not _patch_in_target(good,4,1.5,4.5)
    assert not _patch_in_target(good.model_copy(update={"clip_end":None}),3,1.5,4.5)
