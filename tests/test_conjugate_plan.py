import json
from types import SimpleNamespace

import pytest

from annotator.checkers.spoken_steps import SpokenChecklist, SpokenStep, audit_spoken_steps, checklist_windows
from annotator.conjugate_plan import plan_conjugate_quadratic, solve_conjugate_quadratic, with_measured_cancellations
from annotator.ink.solver import resolve_scene_layout
from annotator.schema import BBox, SlideElement, SlideLayout, VerifiedTranscript, WordToken


def _fixture():
    prompt = "Form a quadratic equation with real coefficients whose one root is 4 − 3i."
    question = BBox(x1=10, y1=10, x2=780, y2=55)
    work = BBox(x1=10, y1=90, x2=1250, y2=690)
    layout = SlideLayout(
        width=1280, height=720, work_zone=work, diagram_zone=work,
        elements=[SlideElement(id="question", role="question_text", text=prompt, bbox=question)],
    )
    narration = (
        "4 minus 3i conjugate 4 plus 3i sum alpha plus beta 4 plus 3i plus 4 minus 3i "
        "3i से 3i cancel alpha plus beta 8 product alpha into beta 4 minus 3i into 4 plus 3i "
        "4 ka square minus 3i ka whole square 16 minus 9 into i square i square is minus 1 "
        "16 plus 1 equal to 17 x square minus 8x plus 17 equal to 0"
    )
    words = [WordToken(id=i, text=text, start=i*.40, end=(i+1)*.40, source="sarvam")
             for i, text in enumerate(narration.split())]
    return layout, VerifiedTranscript(duration_sec=words[-1].end + 1, full_text=narration, words=words)


def test_conjugate_plan_matches_separate_terms_without_certifying_wrong_audio():
    layout, transcript = _fixture()
    solution = solve_conjugate_quadratic(layout)
    assert solution is not None and solution.final_answer_latex == "x^2-8x+25=0"
    plan = plan_conjugate_quadratic(layout, transcript)
    assert plan is not None
    events = {e.id: e for e in plan.events}
    expected = [
        ("sum_first", "imag_first", "math", "4+3i"),
        ("sum_second", "imag_second", "math", "+4-3i"),
        ("cancel_first", "cancel_first", "strike", "3i"),
        ("cancel_second", "cancel_second", "strike", "3i"),
        ("answer", "answer", "math", "x^2-8x+17=0"),
    ]
    checklist = []
    for first_name, last_name, kind, visible in expected:
        first = events["conjugate_" + first_name]
        last = events["conjugate_" + last_name]
        a, b = first.anchor_word_start_id, last.anchor_word_end_id
        checklist.append(SpokenStep(label=first_name, first_word_id=a, last_word_id=b,
                                    quote=" ".join(w.text for w in transcript.words[a:b+1]),
                                    kind=kind, visible=visible))
    windows, issues = checklist_windows(SpokenChecklist(steps=checklist), transcript)
    assert not issues
    missing, matches, _ = audit_spoken_steps(plan, windows, 0.22)
    assert missing == [4]
    assert len(matches) == 4
    assert events["conjugate_answer"].was_autocorrected
    assert events["conjugate_product_value"].latex == r"\text{Correction: }16+9=25"
    assert events["conjugate_unit_identity"].spoken_quote == "i square"
    assert events["conjugate_unit_squared"].placement_hint == "inline_right"
    assert events["conjugate_cancel_first"].from_event_id == "conjugate_imag_first"
    assert events["conjugate_cancel_second"].from_event_id == "conjugate_imag_second"
    scene = resolve_scene_layout(layout, plan)
    for strike, target, neighbor in (("cancel_first", "imag_first", "sum_first"),
                                     ("cancel_second", "imag_second", "sum_second")):
        strokes = {key: [s.bbox() for s in scene.strokes if s.event_id == "conjugate_" + key]
                   for key in (strike, target, neighbor)}
        assert strokes[strike] and strokes[target] and strokes[neighbor]
        assert any(b.intersects(t) for b in strokes[strike] for t in strokes[target])
        assert not any(b.intersects(n) for b in strokes[strike] for n in strokes[neighbor])

    # Never reuse the last-written row for a strike with no valid target.
    for unsafe_target in (None, "conjugate_given"):
        bad_events = [e.model_copy(update={"from_event_id": unsafe_target}) if e.id == "conjugate_cancel_first" else e
                      for e in plan.events]
        scene = resolve_scene_layout(layout, plan.model_copy(update={"events": bad_events}))
        assert not any(s.event_id == "conjugate_cancel_first" for s in scene.strokes)


def test_quote_recovery_requires_the_same_words_near_the_original_anchor():
    _, transcript = _fixture()
    index = next(i for i, w in enumerate(transcript.words) if w.text == "conjugate")
    step = SpokenStep(label="Conjugate root", first_word_id=index, last_word_id=index+2,
                      quote="4 plus 3i", kind="math", visible="4+3i")
    windows, issues = checklist_windows(SpokenChecklist(steps=[step]), transcript)
    assert not issues
    assert windows[0][0].first_word_id == index+1
    assert windows[0][0].last_word_id == index+3
    wrong = step.model_copy(update={"quote": "4 minus 3i"})
    assert not checklist_windows(SpokenChecklist(steps=[wrong]), transcript)[0]


def test_measured_cancellation_survives_a_bad_checklist_quote():
    layout, transcript = _fixture()
    cancel = next(i for i, w in enumerate(transcript.words) if w.text == "से") - 1
    bad = SpokenStep(label="Cancel", first_word_id=cancel, last_word_id=cancel+3,
                     quote="cancel the imaginary parts", kind="strike", visible="3i", occurrences=2)
    romanized = bad.model_copy(update={"quote": "3i se 3i cancel"})
    assert checklist_windows(SpokenChecklist(steps=[romanized]), transcript)[0]
    fixed = with_measured_cancellations(SpokenChecklist(steps=[bad]), layout, transcript)
    windows, issues = checklist_windows(fixed, transcript)
    assert not issues and len(windows) == 2
    plan = plan_conjugate_quadratic(layout, transcript)
    missing, matched, _ = audit_spoken_steps(plan, windows, 0.22)
    assert not missing
    assert [ids[0] for ids in matched.values()] == ["conjugate_cancel_first", "conjugate_cancel_second"]


@pytest.mark.parametrize("defect", ["", "100%: the boxed equation is clipped"])
def test_readback_scores_the_corrected_board_and_still_rejects_visible_defects(tmp_path, monkeypatch, defect):
    from annotator.checkers import readback_checker
    from annotator.config import Settings

    layout, transcript = _fixture()
    brain = solve_conjugate_quadratic(layout)
    plan = plan_conjugate_quadratic(layout, transcript)

    def vision_response(client, model, *, contents, config):
        prompt = contents[-1]
        assert len(contents) == 5
        assert brain.final_answer_latex in prompt
        assert "plus 17 equal to 0" not in prompt
        assert "correction label" in prompt
        return SimpleNamespace(text=json.dumps({
            "readback_score": 1,
            "per_snapshot_readback": ["roots", "sum", "product", brain.final_answer_latex],
            "visual_defects": [defect] if defect else [],
        }))

    monkeypatch.setattr(readback_checker, "make_genai_client", lambda _: None)
    monkeypatch.setattr(readback_checker, "render_snapshot", lambda *args: None)
    monkeypatch.setattr(readback_checker, "_image_part", lambda path: path)
    monkeypatch.setattr(readback_checker, "generate_with_fallback", vision_response)
    _, _, result, _ = readback_checker.verify_stylus_readback(
        tmp_path / "slide.png", None, layout, transcript, brain, plan, tmp_path,
        Settings(_env_file=None, max_checker_retries=1),
    )
    assert result.passed is (not defect)
    assert result.issues == ([defect] if defect else [])
