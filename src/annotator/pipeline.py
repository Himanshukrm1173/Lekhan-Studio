"""End-to-end Automated Annotation Pipeline orchestrator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import httpx
from google.genai import errors

from annotator.algebra_plan import audit_relocated_terms, plan_linear_cancellation, solve_linear_binomial
from annotator.asr import extract_acoustic_ear, normalize_audio
from annotator.brain import _solve_ocr_point_distance, solve_slide_independently
from annotator.checkers.coverage import transcript_for_planning
from annotator.checkers.encoded import audit_encoded_ink
from annotator.checkers.evidence import audit_plan_evidence, audit_visible_ink
from annotator.checkers.listening_checker import listen_and_verify
from annotator.checkers.plan_checker import plan_and_verify
from annotator.checkers.spoken_steps import (
    SpokenChecklist, audit_spoken_steps, build_spoken_checklist, checklist_windows,
    merge_spoken_repairs, preview_from_spoken_steps, with_measured_distance_context,
)
from annotator.checkers.readback_checker import verify_stylus_readback
from annotator.checkers.sync_checker import verify_and_align_sync
from annotator.config import Settings
from annotator.conjugate_plan import plan_conjugate_quadratic, solve_conjugate_quadratic, with_measured_cancellations
from annotator.ink.solver import resolve_scene_layout
from annotator.gap_plan import plan_sign_gaps, solve_sign_gaps
from annotator.layout import analyze_slide_layout, render_layout_debug
from annotator.llm import IncompleteModelResponse, ProviderUnavailableError, is_retryable_provider_error
from annotator.planner import generate_annotation_plan
from annotator.renderer import render_video_mp4
from annotator.schema import (
    AnnotationEvent,
    AnnotationPlan,
    CheckerResult,
    BrainSolution,
    SlideLayout,
    VerificationReport,
    VerifiedTranscript,
)


ProgressCallback = Optional[Callable[[str, float, str], None]]


class IncompleteLessonError(RuntimeError):
    """A lesson has no written working and cannot produce an export."""
    def __init__(self, issues):
        self.issues = list(issues)
        super().__init__("The math worksheet has no written solution in its annotation plan. No video was exported.")


@dataclass
class PipelineResult:
    run_id: str
    run_dir: Path
    output_mp4: Path
    layout: SlideLayout
    brain: BrainSolution
    transcript: VerifiedTranscript
    plan: AnnotationPlan
    report: VerificationReport


def _has_written_solution(plan: AnnotationPlan) -> bool:
    """A highlights-only math worksheet is not a completed solution video."""
    return any(event.action in {"write_math", "write_text"} and (event.latex.strip() or event.text.strip())
               for event in plan.events)


def _plan_point_distance(layout: SlideLayout, transcript: VerifiedTranscript) -> AnnotationPlan | None:
    """Use observed arithmetic phrases, never guessed timing, for a narrow worksheet type."""
    import re
    solution = _solve_ocr_point_distance(layout)
    if solution is None or len(solution.steps) != 3:
        return None
    words = sorted((w for w in transcript.words if w.source != "interpolated" and w.end > w.start), key=lambda w: w.start)
    tokens = [re.sub(r"^[^\w+-]+|[^\w]+$", "", w.text.lower()) for w in words]
    normalized = {"one": "1", "two": "2", "three": "3", "four": "4",
                  "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "zero": "0"}
    tokens = [normalized.get(t, t) for t in tokens]

    def find(sequence: list[str], start: int) -> int | None:
        return next((i for i in range(start, len(tokens)-len(sequence)+1)
                     if tokens[i:i+len(sequence)] == sequence), None)

    step_pairs = [re.search(r"=\s*(\d+)-\((\d+)\)\s*=\s*(\d+)$", step.latex)
                  for step in solution.steps[:2]]
    # Abstain rather than inferring unmatched, negative, decimal, or non-integer utterances.
    if not all(step_pairs):
        return None
    step_x, step_y = step_pairs
    result = re.fullmatch(r"(\d+) units", solution.final_answer_text)
    if not result:
        return None
    events = []
    x_squared, y_squared = int(step_x[3])**2, int(step_y[3])**2
    # End cues correspond to the spoken term; optional lead cues start the ink
    # while the teacher introduces that calculation, not after the phrase.
    cues = [
        (["under", "root", "of", "x2", "minus", "x1", "whole", "square",
          "plus", "y2", "minus", "y1", "whole", "square"], solution.key_formulas[0], None),
        ([step_x[1], "minus", step_x[2], "whole", "square"], rf"({step_x[1]} - {step_x[2]})^2", None),
        ([step_y[1], "minus", step_y[2], "whole", "square"], rf"({step_y[1]} - {step_y[2]})^2", None),
        (["root", "of", step_x[3], "square", "plus", step_y[3], "square"],
         rf"d = \sqrt{{{step_x[3]}^2 + {step_y[3]}^2}}", None),
        (["root", "of", str(x_squared), "plus", str(y_squared)],
         rf"= \sqrt{{{x_squared} + {y_squared}}}", None),
        (["root", str(x_squared+y_squared)], rf"= \sqrt{{{x_squared+y_squared}}}", None),
        (["d", "is", "equal", "to", result[1]], solution.final_answer_latex, None),
    ]
    z_term = ["plus", "z2", "minus", "z1", "whole", "square"]
    first_formula = find(cues[0][0], 0)
    if first_formula is not None:
        after_formula = first_formula + len(cues[0][0])
        z_index = find(z_term, after_formula)
        x_index = find(cues[1][0], after_formula)
        if z_index is not None and x_index is not None and z_index < x_index:
            cues.insert(1, (
                z_term,
                r"+ (z_2 - z_1)^2",
                None,
            ))
    # Coordinate assignments are separate spoken facts, not interchangeable
    # with the following squared substitutions.
    for coordinate, value, connector in (("x2", step_x[1], "as"), ("y2", step_y[1], "is")):
        substitution = [value, "minus", step_x[2] if coordinate == "x2" else step_y[2], "whole", "square"]
        assignment = [coordinate, connector, value]
        pos = find(assignment, 0)
        sub_pos = find(substitution, pos + len(assignment)) if pos is not None else None
        if pos is not None and sub_pos is not None and pos < sub_pos:
            index=next(i for i,(phrase,_,_) in enumerate(cues) if phrase==substitution)
            cues.insert(index,(assignment, rf"{coordinate[0]}_2 = {value}", None))
    cursor = 0
    for n, (phrase, latex, lead) in enumerate(cues, 1):
        i = find(phrase, cursor)
        if i is None:
            return None
        j = i + len(phrase) - 1
        lead_index = find(lead, cursor) if lead else None
        if lead_index is not None and lead_index <= i and words[i].start - words[lead_index].start < 15:
            i = lead_index
        start, end = words[i].start, words[j].end
        if end > transcript.duration_sec or end - start < 0.25:
            return None
        # Keep the spoken 3D aside distinct from the 2D calculation. The
        # label is anchored to the teacher's own introduction, and the
        # term is written only when it is spoken.
        is_z_aside = phrase == z_term
        if is_z_aside:
            label_start = find(["if", "there", "is", "z", "coordinate"], cursor)
            if label_start is None or label_start + 4 >= i:
                return None
            label_end = i - 1
            events.append(AnnotationEvent(
                id="distance_3d_aside_label", action="write_text",
                text="3D: add inside root", start_time=words[label_start].start,
                end_time=words[label_end].end,
                anchor_word_start_id=words[label_start].id,
                anchor_word_end_id=words[label_end].id,
                spoken_quote=" ".join(w.text for w in words[label_start:label_end+1]),
                color_role="muted",
            ))
        events.append(AnnotationEvent(
            id=f"distance_work_{n}", action="write_math", latex=latex,
            start_time=start, end_time=end, anchor_word_start_id=words[i].id,
            anchor_word_end_id=words[j].id, spoken_quote=" ".join(w.text for w in words[i:j+1]),
            color_role="success" if n == len(cues) else ("formula" if n == 1 else "muted" if is_z_aside else "primary"),
            placement_hint="inline_right" if is_z_aside else "next_row",
            expected_readback=latex,
        ))
        cursor = j + 1
    option = solution.correct_option
    if option:
        option_element = next((el for el in layout.elements if el.role == f"option_{option}"), None)
        i = find(["option", "number", option.lower()], cursor)
        if i is not None and option_element:
            end = words[i+2].end
            if end <= transcript.duration_sec:
                events.append(AnnotationEvent(
                    id="distance_option_conclusion", action="write_text",
                    text=f"Option {option}", start_time=words[i].start, end_time=end,
                    anchor_word_start_id=words[i].id, anchor_word_end_id=words[i+2].id,
                    spoken_quote=" ".join(w.text for w in words[i:i+3]),
                    color_role="success", expected_readback=f"Option {option}",
                ))
                events.append(AnnotationEvent(
                    id="distance_correct_option", action="checkmark",
                    start_time=words[i].start, end_time=end, anchor_word_start_id=words[i].id,
                    anchor_word_end_id=words[i+2].id, target_element_id=option_element.id,
                    spoken_quote=" ".join(w.text for w in words[i:i+3]), color_role="success",
                    placement_hint="on_target", expected_readback=f"Check option {option}",
                ))
    # Neutral marks track each visible part of the question as it is read.
    # They never reveal the correct option before its spoken conclusion.
    intro = []
    def add_intro(event_id, el, first, last, color):
        if el is None or first is None or last is None or not 0 <= first <= last < len(words):
            return
        intro.append(AnnotationEvent(
            id=event_id, action="underline", target_element_id=el.id,
            start_time=words[first].start, end_time=min(transcript.duration_sec, words[last].end),
            anchor_word_start_id=words[first].id, anchor_word_end_id=words[last].id,
            placement_hint="on_target", color_role=color,
            spoken_quote=" ".join(w.text for w in words[first:last+1]),
        ))
    question_el = next((el for el in layout.elements if el.role == "question_text"), None)
    first_math = next((i for i,w in enumerate(words) if w.start >= events[0].start_time), len(words))
    question_at = find(["find", "the", "distance"], 0)
    options_at = find(["options", "are"], 0)
    if question_at is not None and options_at is not None and question_at < options_at < first_math:
        add_intro("distance_question_read", question_el, question_at, options_at-1, "muted")
        index = options_at + 2
        for letter in "ABCD":
            el = next((el for el in layout.elements if el.role == f"option_{letter}"),None)
            if el is None:
                continue
            shown = re.fullmatch(rf"(?:\({letter.lower()}\)|{letter.lower()}[.):])?([0-9]+)units?",
                                 re.sub(r"\s+", "", el.text.lower()))
            if not shown:
                continue
            i = find([shown[1], "units"], index)
            if i is None or i >= first_math:
                continue
            add_intro(f"distance_option_{letter}_read", el, i, i+1, "muted")
            index = i+2
    return AnnotationPlan(summary="Exact distance derivation anchored to observed narration",
                          total_duration=transcript.duration_sec, events=intro + events)


def run_pipeline(
    image_path: Path,
    audio_path: Path,
    output_mp4: Optional[Path],
    settings: Settings,
    run_id: Optional[str] = None,
    progress_cb: ProgressCallback = None,
) -> PipelineResult:
    """Execute full 5-stage + 4-checker Automated Annotation Pipeline."""
    rid = run_id or uuid.uuid4().hex[:10]
    run_dir = settings.runs_dir / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    final_mp4 = output_mp4 or (run_dir / "annotated_output.mp4")

    def notify(stage: str, pct: float, msg: str) -> None:
        if progress_cb:
            progress_cb(stage, pct, msg)

    # Copy input references into run_dir for reproducibility
    local_img = run_dir / f"slide{image_path.suffix.lower() or '.jpg'}"
    if image_path.resolve() != local_img.resolve():
        shutil.copy2(image_path, local_img)

    # Stage 1A Prep + Stage 2 Layout Analysis in parallel
    notify("audio", 8.0, "Normalizing audio & analyzing slide OCR safe zones in parallel...")
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_audio_norm = pool.submit(normalize_audio, audio_path, run_dir)
        fut_layout = pool.submit(analyze_slide_layout, local_img)
        master_wav, asr_wav, duration_sec = fut_audio_norm.result()
        layout = fut_layout.result()

    layout_debug = render_layout_debug(local_img, layout, run_dir / "layout_debug.png")
    (run_dir / "layout.json").write_text(layout.model_dump_json(indent=2), encoding="utf-8")

    from annotator.amgm_plan import solve_amgm_bound
    from annotator.captain_plan import solve_captain_selection
    from annotator.mean_plan import solve_reflected_mean
    supported_solution = (solve_sign_gaps(layout) or solve_reflected_mean(layout) or solve_amgm_bound(layout, local_img)
                          or solve_linear_binomial(layout) or solve_captain_selection(layout, local_img)
                          or solve_conjugate_quadratic(layout))

    # Stage 1A Acoustic Ear + Stage 2.5 STEM Brain in parallel
    notify("brain", 22.0, "Running acoustic word ASR & independent SymPy STEM Brain in parallel...")
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_ear = pool.submit(extract_acoustic_ear, asr_wav, settings)
        fut_brain = (
            pool.submit(solve_slide_independently, local_img, layout, settings)
            if supported_solution is None else None
        )
        acoustic_ear = fut_ear.result()
        brain = supported_solution if fut_brain is None else fut_brain.result()

    (run_dir / "brain_solution.json").write_text(brain.model_dump_json(indent=2), encoding="utf-8")

    # Stage 1B + AI Checker 1: Dual-Ear Multimodal Listening & Slice Re-Listen
    measured_words = sum(w.source in {"sarvam", "mlx_whisper"} and w.end > w.start
                         for w in acoustic_ear.get("words", []))
    notify("checker1", 44.0, f"{measured_words} timed words. Checking the audio against the transcript...")
    transcript, listening_check = listen_and_verify(
        master_wav=master_wav,
        image_path=local_img,
        layout=layout,
        acoustic_ear=acoustic_ear,
        duration_sec=duration_sec,
        work_dir=run_dir,
        settings=settings,
    )
    if listening_check.details.get("independent_audio_verified") is False:
        notify("checker1", 53.0, "Independent listener unavailable. Continuing with timed speech for review.")
    (run_dir / "verified_transcript.json").write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
    transcript, covered, eligible = transcript_for_planning(transcript)
    coverage_details = {"acoustic_words_covered": covered, "acoustic_words_eligible": eligible}
    if not eligible or covered / eligible < 0.85:
        reason = (
            f"Only {covered}/{eligible} timed acoustic words were represented; "
            "the planner used raw acoustic clauses. Review wording and alignment."
            if eligible else "There were no reliable acoustic word timestamps to check."
        )
        listening_check = listening_check.model_copy(update={
            "passed": False, "score": min(listening_check.score, 0.84),
            "issues": [*listening_check.issues, reason],
            "details": {**listening_check.details, **coverage_details},
        })
        (run_dir / "planning_transcript.json").write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
    else:
        listening_check = listening_check.model_copy(update={
            "details": {**listening_check.details, **coverage_details}
        })

    return finish_annotation_export(
        run_dir=run_dir, final_mp4=final_mp4, local_img=local_img, master_wav=master_wav,
        duration_sec=duration_sec, layout=layout, layout_debug=layout_debug, brain=brain,
        transcript=transcript, listening_check=listening_check, settings=settings, notify=notify,
    )


def finish_annotation_export(
    *, run_dir: Path, final_mp4: Path, local_img: Path, master_wav: Path, duration_sec: float,
    layout: SlideLayout, layout_debug: Path, brain: BrainSolution,
    transcript: VerifiedTranscript, listening_check: CheckerResult, settings: Settings,
    notify: ProgressCallback, run_blind_readback: bool = True,
) -> PipelineResult:
    """Plan and export against an existing measured transcript (no ASR replay)."""
    from annotator.amgm_plan import plan_amgm_bound
    from annotator.mean_plan import plan_reflected_mean
    from annotator.captain_plan import plan_captain_selection, audit_captain_selection

    rid = run_dir.name
    notify = notify or (lambda stage, pct, msg: None)
    # Stage 3 + AI Checker 2: Intelligent Stylus Planner & SymPy Sign/Coverage Gate
    notify("checker2", 58.0, "Choreographing strokes/diagrams & verifying math signs (AI Checker 2)...")
    # Independent of both the worksheet type and the plan's own event list.
    checklist = (build_spoken_checklist(transcript, settings) if run_blind_readback else
                 SpokenChecklist(steps=[], uncertainties=["This replay did not run the independent spoken-step checklist."]))
    conjugate_plan = plan_conjugate_quadratic(layout, transcript)
    if conjugate_plan is not None:
        checklist = with_measured_cancellations(checklist, layout, transcript)
    distance_plan = _plan_point_distance(layout, transcript)
    if distance_plan is not None:
        checklist = with_measured_distance_context(checklist, transcript)
    windows, checklist_issues = checklist_windows(checklist, transcript)
    if brain.subject == "math" and not windows:
        checklist_issues.append("No independently verified math steps available for this lesson.")
    (run_dir / "spoken_step_checklist.json").write_text(checklist.model_dump_json(indent=2), encoding="utf-8")
    tolerance = max(.22, settings.max_sync_drift_ms / 1000 + .07)
    sign_plan = plan_sign_gaps(layout, transcript)
    amgm_plan = plan_amgm_bound(layout, transcript) if sign_plan is None else None
    captain_plan = plan_captain_selection(layout, transcript, local_img)
    plan = (
        sign_plan or distance_plan or plan_linear_cancellation(layout, transcript)
        or amgm_plan or plan_reflected_mean(layout, transcript) or captain_plan or conjugate_plan
    )
    used_deterministic_plan = plan is not None
    if plan is None:
        if not run_blind_readback:
            raise RuntimeError("No supported word-anchored plan for this replay; export needs review.")
        try:
            plan, plan_check = plan_and_verify(
                image_path=local_img,
                layout_debug_path=layout_debug,
                layout=layout,
                transcript=transcript,
                brain=brain,
                settings=settings,
            )
        except (errors.ClientError, errors.ServerError, httpx.TransportError, ProviderUnavailableError, IncompleteModelResponse) as exc:
            if not is_retryable_provider_error(exc):
                raise
            plan = preview_from_spoken_steps(windows, transcript)
            if not _has_written_solution(plan):
                raise
            unavailable = "The planning provider was unavailable. Only independently matched speech was used."
            plan_check = CheckerResult(
                checker_name="Planning provider unavailable", score=0.0, passed=False,
                issues=[unavailable],
                details={"provider_unavailable": unavailable},
            )
    else:
        plan_check = CheckerResult(
            checker_name="Deterministic math and narration anchor check", score=1.0, passed=True,
            details={"math_source": "exact algebra / arithmetic", "timing_source": "acoustic word anchors",
                     "written_steps": sum(e.action == "write_math" for e in plan.events)},
        )

    if brain.subject == "math" and not brain.sympy_verified:
        plan_check = plan_check.model_copy(update={
            "passed": False, "score": min(plan_check.score, 0.89),
            "issues": [*plan_check.issues, "Independent solution was not verified."],
        })

    if sign_plan is not None:
        plan_check = plan_check.model_copy(update={
            "passed": False, "score": min(plan_check.score, 0.89),
            "issues": [*plan_check.issues, "Narration counts sign patterns; slide also permits a distinct-numbers interpretation."],
        })

    if conjugate_plan is plan and any(event.was_autocorrected for event in plan.events):
        plan_check = plan_check.model_copy(update={
            "passed": False, "score": min(plan_check.score, 0.89),
            "issues": [*plan_check.issues, "The verified product differs from the narration."],
        })

    if amgm_plan is not None and plan is amgm_plan and any(
        e.id.endswith("_strict_introduction") for e in plan.events
    ):
        plan_check = plan_check.model_copy(update={
            "passed": False, "score": min(plan_check.score, 0.89),
            "issues": [*plan_check.issues,
                       "Teacher first says AM > GM and later AM ≥ GM; the spoken forms were preserved."],
        })

    missing, _, issues = audit_spoken_steps(plan, windows, tolerance)
    if (missing and run_blind_readback and conjugate_plan is not plan and sign_plan is not plan
            and not plan_check.details.get("provider_unavailable")):
        try:
            proposed = generate_annotation_plan(
                image_path=local_img, layout_debug_path=layout_debug, layout=layout,
                transcript=transcript, brain=brain, settings=settings,
                repair_feedback=("Repair only the missing, explicitly spoken math listed below. "
                                 "Keep measured timestamps and notation; do not re-solve or change other steps.\n"
                                 + "\n".join(issues[:20])),
            )
            plan = merge_spoken_repairs(plan, proposed, windows, tolerance)
        except Exception as exc:
            checklist_issues.append(f"Targeted step repair was unavailable ({type(exc).__name__}).")

    # Stage 4 + AI Checker 3: Rough-Skia/Bezier Layout + Blind Stylus Vision Readback Gate
    notify("checker3", 72.0, "Synthesizing stylus ink & running Blind Vision Readback (AI Checker 3)...")
    readback_error = None
    if run_blind_readback:
        try:
            plan, scene, readback_check, readback_comparisons = verify_stylus_readback(
                image_path=local_img,
                layout_debug_path=layout_debug,
                layout=layout,
                transcript=transcript,
                brain=brain,
                plan=plan,
                work_dir=run_dir,
                settings=settings.model_copy(update={"max_checker_retries": 1}) if used_deterministic_plan else settings,
            )
        except Exception as exc:
            readback_error = type(exc).__name__
    if not run_blind_readback or readback_error:
        scene = resolve_scene_layout(layout, plan)
        readback_comparisons = []
        readback_check = CheckerResult(
            checker_name="Vision readback unavailable", passed=False, score=0.0,
            issues=[(f"Blind vision readback could not finish ({readback_error}); this is a preview, not a verified export."
                     if readback_error else
                     "Blind AI readback was not run; inspect decoded frames and semantic coverage.")],
        )

    # AI Checker 4: Acoustic Sync & Natural Pacing Gate
    notify("checker4", 82.0, "Auditing acoustic word-to-ink sync (AI Checker 4)...")
    plan, scene, sync_check = verify_and_align_sync(plan, scene, transcript, settings)
    visible_issues = audit_visible_ink(plan, scene, settings.max_sync_drift_ms)
    plan_issues = audit_plan_evidence(plan, brain, transcript, strict_coverage=not used_deterministic_plan)
    plan_issues += audit_relocated_terms(plan)
    if captain_plan is not None:
        plan_issues += audit_captain_selection(plan)
    _, matched_steps, step_issues = audit_spoken_steps(plan, windows, tolerance)
    spoken_issues = list(dict.fromkeys([*checklist_issues, *step_issues]))
    plan_issues += spoken_issues
    if plan_issues:
        plan_check = plan_check.model_copy(update={
            "passed": False, "score": min(plan_check.score, 0.89),
            "issues": list(dict.fromkeys([*plan_check.issues, *plan_issues])),
        })
    if visible_issues:
        sync_check = sync_check.model_copy(update={
            "passed": False, "score": min(sync_check.score, 0.89),
            "issues": [*sync_check.issues, *visible_issues],
        })
    (run_dir / "annotation_plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    if brain.subject == "math" and not _has_written_solution(plan):
        raise IncompleteLessonError(spoken_issues)


    autocorrections = [
        {
            "event_id": ev.id,
            "spoken_quote": ev.spoken_quote,
            "written_latex": ev.latex or ev.text,
            "reason": ev.autocorrect_reason,
        }
        for ev in plan.events
        if ev.was_autocorrected
    ]
    proactive_count = sum(1 for ev in plan.events if ev.action == "draw_diagram" and ev.is_proactive_diagram)
    overall = round(
        (listening_check.score + plan_check.score + readback_check.score + sync_check.score) / 4.0,
        4,
    )
    passed_all = (
        listening_check.passed
        and plan_check.passed
        and readback_check.passed
        and sync_check.passed
    )
    report = VerificationReport(
        run_id=rid,
        overall_score=overall,
        passed_all_gates=passed_all,
        listening_check=listening_check,
        plan_check=plan_check,
        readback_check=readback_check,
        sync_check=sync_check,
        autocorrections=autocorrections,
        proactive_diagrams_added=proactive_count,
        readback_comparisons=readback_comparisons,
        timing_diagnostics=sync_check.details,
    )

    # Stage 5: Incremental Skia Surface Cache -> FFmpeg MP4
    def render_prog(frac: float) -> None:
        notify("render", 84.0 + frac * 15.0, f"Encoding MP4 video frames ({int(frac * 100)}%)...")

    notify("render", 84.0, "Rendering video via incremental Skia surface cache & FFmpeg...")
    render_video_mp4(
        image_path=local_img,
        master_wav=master_wav,
        scene=scene,
        duration_sec=duration_sec,
        output_mp4=final_mp4,
        settings=settings,
        progress_cb=render_prog,
    )
    notify("encoded_check", 99.0, "Checking the finished MP4 against spoken ink timings...")
    try:
        encoded_issues, encoded_verified = audit_encoded_ink(
            final_mp4, local_img, plan, scene, settings.max_sync_drift_ms, transcript,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        encoded_issues, encoded_verified = [f"Could not verify encoded ink: {type(exc).__name__}."], 0
    sync_check = sync_check.model_copy(update={
        "passed": sync_check.passed and not encoded_issues,
        "score": min(sync_check.score, 0.89) if encoded_issues else sync_check.score,
        "issues": [*sync_check.issues, *encoded_issues],
        "details": {**sync_check.details, "encoded_events_verified": encoded_verified,
                    "encoded_ink_issues": encoded_issues,
                    "spoken_steps_required": len(windows),
                    "spoken_steps_matched_in_plan": len(matched_steps),
                    "spoken_step_issues": spoken_issues},
    })
    report = report.model_copy(update={
        "passed_all_gates": report.passed_all_gates and not encoded_issues,
        "overall_score": round((listening_check.score + plan_check.score +
                                readback_check.score + sync_check.score) / 4, 4),
        "sync_check": sync_check, "timing_diagnostics": sync_check.details,
    })
    (run_dir / "verification_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    notify("done", 100.0, "Export complete." if report.passed_all_gates else
           "Export needs review; one or more verification checks failed.")

    return PipelineResult(
        run_id=rid,
        run_dir=run_dir,
        output_mp4=final_mp4,
        layout=layout,
        brain=brain,
        transcript=transcript,
        plan=plan,
        report=report,
    )
