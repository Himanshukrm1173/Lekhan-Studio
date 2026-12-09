from annotator.checkers.coverage import covers_written_clause
from annotator.checkers.evidence import audit_plan_evidence
from annotator.checkers.spoken_steps import (
    SpokenChecklist, SpokenStep, audit_spoken_steps, checklist_windows, merge_spoken_repairs,
)
from annotator.schema import (
    AnnotationEvent, AnnotationPlan, BrainSolution, TranscriptSegment, VerifiedTranscript, WordToken,
)


def _case(quote, visible, kind="math", occurrences=1):
    words = [WordToken(id=i, text=text, start=2 + i * .4, end=2 + (i+1)*.4, source="sarvam")
             for i, text in enumerate(quote.split())]
    end = words[-1].end
    t = VerifiedTranscript(full_text=quote, duration_sec=8, words=words,
                           segments=[TranscriptSegment(id=0, start=2, end=end, text=quote, intent="calculate_step")])
    row = SpokenStep(label="Intermediate working", first_word_id=0, last_word_id=words[-1].id,
                     quote=quote, kind=kind, visible=visible, occurrences=occurrences)
    return t, row, (row, 2, end)


def _ink(eid, value, window, **kwargs):
    row, start, end = window
    data = dict(id=eid, action="write_math", start_time=start, end_time=end, latex=value,
                anchor_word_start_id=row.first_word_id, anchor_word_end_id=row.last_word_id, spoken_quote=row.quote)
    return AnnotationEvent(**(data | kwargs))


def _plan(*events):
    return AnnotationPlan(total_duration=8, events=list(events))


def test_q8_final_answer_cannot_replace_expansion():
    t, row, win = _case("expand x squared minus x minus two", r"x^2-x-2")
    b = BrainSolution(problem_summary="Expand", subject="math", final_answer_text="linear", final_answer_latex="3x=1")
    skipped = _ink("wrong", "3x=1", win)
    assert covers_written_clause(skipped, t.segments[0])
    assert audit_plan_evidence(_plan(skipped), b, t) == []  # reproduces the old false pass
    windows, issues = checklist_windows(SpokenChecklist(steps=[row]), t)
    assert not issues
    assert audit_spoken_steps(_plan(skipped), windows, .22)[0] == [0]
    assert audit_spoken_steps(_plan(_ink("expansion", r"x^2-x-2", win)), windows, .22)[0] == []


def test_compound_math_can_be_written_term_by_term_but_cannot_drop_a_term():
    _, _, w = _case("x squared minus x minus two", "x^2-x-2")
    events = [_ink("a", "x²", w, end_time=2.7),
              _ink("b", "-x", w, start_time=2.7, end_time=3.4, placement_hint="inline_right"),
              _ink("c", "-2", w, start_time=3.4, placement_hint="inline_right")]
    assert audit_spoken_steps(_plan(*events), [w], .22)[0] == []
    assert audit_spoken_steps(_plan(*events[:2]), [w], .22)[0] == [0]


def test_fraction_notation_and_timing():
    _, _, w = _case("seven over two", "7/2")
    assert audit_spoken_steps(_plan(_ink("a", r"\boxed{\frac{7}{2}}", w)), [w], .22)[0] == []
    for shown in ("3.5", "-7/2", "17/2"):
        assert audit_spoken_steps(_plan(_ink("wrong", shown, w)), [w], .22)[0] == [0]
    assert audit_spoken_steps(_plan(_ink("late", "7/2", w, start_time=4, end_time=4.3)), [w], .22)[0] == [0]


def test_written_conclusion_is_not_satisfied_by_a_highlight_or_opposite_meaning():
    _, _, w = _case("linear not quadratic", "not quadratic", "text")
    for action, value in (("highlight", "not quadratic"), ("write_text", "quadratic")):
        assert audit_spoken_steps(_plan(_ink("a", "", w, action=action, text=value)), [w], .22)[0] == [0]
    assert audit_spoken_steps(_plan(_ink("a", "", w, action="write_text", text="Linear, not quadratic")), [w], .22)[0] == []


def test_cancellation_needs_both_visible_strikes_on_distinct_terms():
    t, row, w = _case("cancel both x squared terms", "x^2", "strike", 2)
    left = _ink("left", "x^2", w, start_time=.2, end_time=.5)
    right = _ink("right", "x^2", w, start_time=1, end_time=1.5)
    lcut = _ink("lcut", "", w, action="strikethrough", from_event_id="left")
    duplicate = _ink("rdup", "", w, action="strikethrough", from_event_id="left")
    rcut = _ink("rcut", "", w, action="strikethrough", from_event_id="right")
    assert audit_spoken_steps(_plan(left, right, lcut, duplicate), [w], .22)[0] == [0]
    assert audit_spoken_steps(_plan(left, right, lcut, rcut), [w], .22)[0] == []
    wrong = row.model_copy(update={"kind":"math"})
    assert any("Cancellation" in i for i in checklist_windows(SpokenChecklist(steps=[wrong]), t)[1])


def test_independent_checklist_rejects_guessed_quote_and_empty_coverage():
    t, row, _ = _case("minus three times four", "-3*4")
    invented = row.model_copy(update={"quote":"plus three times four"})
    wins, issues = checklist_windows(SpokenChecklist(steps=[invented]), t)
    assert not wins and len(issues) == 2
    wins, issues = checklist_windows(SpokenChecklist(steps=[]), t)
    assert not wins and issues


def test_targeted_repair_only_fills_empty_spoken_window():
    _, _, w = _case("speed equals distance over time", "v=d/t")
    before = _ink("unchanged", "10m", w, start_time=.3, end_time=.9)
    repaired = _ink("new", r"v=\frac{d}{t}", w)
    candidate = _plan(_ink("changed", "5", w, start_time=.3, end_time=.9), repaired)
    after = merge_spoken_repairs(_plan(before), candidate, [w], .22)
    assert after.events[0] == before
    assert audit_spoken_steps(after, [w], .22)[0] == []
    mismatch = _ink("contradictory", "v=t/d", w)
    assert merge_spoken_repairs(_plan(before, mismatch), candidate, [w], .22) == _plan(before, mismatch)



def test_repair_links_cancellation_to_existing_ink_not_candidate_ids():
    _, _, w = _case("cancel both x squared terms", "x^2", "strike", 2)
    old = [_ink("old1", "x^2", w, start_time=.2, end_time=.5),
           _ink("old2", "x^2", w, start_time=1, end_time=1.5)]
    new = [e.model_copy(update={"id":f"new{i}"}) for i,e in enumerate(old)]
    cuts = [_ink(f"cut{i}", "", w, action="strikethrough", from_event_id=e.id) for i,e in enumerate(new)]
    result = merge_spoken_repairs(_plan(*old), _plan(*new,*cuts), [w], .22)
    assert result.events[:2] == old
    assert [e.from_event_id for e in result.events[2:]] == ["old1", "old2"]
    assert audit_spoken_steps(result, [w], .22)[0] == []


def test_composite_fraction_rejects_wrong_grouping():
    _, _, w = _case("x plus one all over two", r"\frac{x+1}{2}")
    assert audit_spoken_steps(_plan(_ink("wrong", "x+1/2", w)), [w], .22)[0] == [0]
    assert audit_spoken_steps(_plan(_ink("right", "(x+1)/2", w)), [w], .22)[0] == []


def test_positive_conclusion_cannot_match_negated_text():
    _, _, w = _case("is quadratic", "quadratic", "text")
    assert audit_spoken_steps(_plan(_ink("wrong", "", w, action="write_text", text="not quadratic")), [w], .22)[0] == [0]

def test_pipeline_does_not_report_success_when_only_final_answer_is_drawn(tmp_path, monkeypatch):
    from annotator import pipeline
    from annotator.config import Settings
    from annotator.schema import BBox, CheckerResult, SlideLayout

    transcript, step, window = _case("expand x squared minus x minus two", "x^2-x-2")
    good = _plan(_ink("original", "x^2-x-2", window))
    bad = _plan(_ink("shortcut", "3x=1", window))
    brief = BrainSolution(problem_summary="Expand", subject="math", final_answer_text="linear",
                         final_answer_latex="3x=1", sympy_verified=True)
    gate = CheckerResult(checker_name="fixture", score=1.0, passed=True)
    box = BBox(x1=0, y1=0, x2=100, y2=100)
    layout = SlideLayout(width=100,height=100,work_zone=box,diagram_zone=box)
    monkeypatch.setattr(pipeline,"build_spoken_checklist", lambda *a: SpokenChecklist(steps=[step]))
    monkeypatch.setattr(pipeline,"generate_annotation_plan", lambda **k: good)
    monkeypatch.setattr(pipeline,"verify_stylus_readback", lambda **k: (k["plan"], object(), gate, []))
    monkeypatch.setattr(pipeline,"verify_and_align_sync",lambda p,s,*a:(p,s,gate))
    monkeypatch.setattr(pipeline,"audit_visible_ink",lambda *a:[])
    monkeypatch.setattr(pipeline,"audit_encoded_ink",lambda *a:([],1))
    monkeypatch.setattr(pipeline,"render_video_mp4",lambda **k: k["output_mp4"].touch())
    for recorded, passed in ((bad,False),(good,True)):
        monkeypatch.setattr(pipeline,"plan_and_verify",lambda **k: (recorded,gate))
        out=pipeline.finish_annotation_export(
            run_dir=tmp_path,final_mp4=tmp_path/"example.mp4",local_img=tmp_path/"slide.png",
            master_wav=tmp_path/"sound.wav",duration_sec=8,layout=layout,layout_debug=tmp_path/"layout.png",
            brain=brief,transcript=transcript,listening_check=gate,settings=Settings(_env_file=None),notify=None)
        assert out.report.passed_all_gates is passed
        assert out.report.plan_check.passed is passed
        assert out.report.sync_check.passed
        assert bool(out.report.timing_diagnostics["spoken_step_issues"]) is not passed

    def unavailable(**kwargs):
        raise RuntimeError("provider response was truncated")
    monkeypatch.setattr(pipeline,"verify_stylus_readback",unavailable)
    monkeypatch.setattr(pipeline,"resolve_scene_layout",lambda *a: object())
    out = pipeline.finish_annotation_export(
        run_dir=tmp_path,final_mp4=tmp_path/"preview.mp4",local_img=tmp_path/"slide.png",
        master_wav=tmp_path/"sound.wav",duration_sec=8,layout=layout,layout_debug=tmp_path/"layout.png",
        brain=brief,transcript=transcript,listening_check=gate,settings=Settings(_env_file=None),notify=None)
    assert out.output_mp4.is_file()
    assert not out.report.passed_all_gates
    assert not out.report.readback_check.passed
    assert "preview, not a verified export" in out.report.readback_check.issues[0]

    from google.genai.errors import ServerError

    def planner_unavailable(**kwargs):
        raise ServerError(503, {"error": {"message": "Unavailable"}})

    monkeypatch.setattr(pipeline, "plan_and_verify", planner_unavailable)
    out = pipeline.finish_annotation_export(
        run_dir=tmp_path, final_mp4=tmp_path/"speech-preview.mp4", local_img=tmp_path/"slide.png",
        master_wav=tmp_path/"sound.wav", duration_sec=8, layout=layout, layout_debug=tmp_path/"layout.png",
        brain=brief, transcript=transcript, listening_check=gate, settings=Settings(_env_file=None), notify=None,
    )
    assert out.output_mp4.is_file()
    assert out.plan.events[0].latex == "x^2-x-2"
    assert not out.report.plan_check.passed
    assert not out.report.passed_all_gates


def test_checker2_retains_its_candidate_on_provider_failure(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from google.genai.errors import ServerError

    from annotator.checkers import plan_checker
    from annotator.config import Settings
    from annotator.schema import BBox, SlideLayout

    transcript, _, window = _case("expand x squared minus x minus two", "x^2-x-2")
    plan = _plan(_ink("working", "x^2-x-2", window))
    brief = BrainSolution(problem_summary="Expand", final_answer_text="", final_answer_latex="")
    box = BBox(x1=0, y1=0, x2=100, y2=100)
    layout = SlideLayout(width=100, height=100, work_zone=box, diagram_zone=box)

    def provider_unavailable(*args, **kwargs):
        raise ServerError(503, {"error": {"message": "Unavailable"}})

    for failed_call in ("audit", "repair"):
        monkeypatch.setattr(
            plan_checker, "generate_annotation_plan",
            lambda **kw: provider_unavailable() if kw["repair_feedback"] else plan,
        )
        monkeypatch.setattr(
            plan_checker, "generate_with_fallback",
            provider_unavailable if failed_call == "audit" else
            lambda *a, **kw: SimpleNamespace(text='{"plan_score":0.8,"passed":false,"repair_instructions":"Review working"}'),
        )
        kept, report = plan_checker.plan_and_verify(
            tmp_path/"slide.png", None, layout, transcript, brief, Settings(_env_file=None),
        )
        assert kept == plan
        assert not report.passed
        assert report.details["provider_unavailable"]
