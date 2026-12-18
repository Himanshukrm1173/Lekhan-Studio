"""AI Checker 2: Transcript Coverage, SymPy Sign/Math Audit, and Planner Repair Gate."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import httpx
from google.genai import errors
from google.genai import types
from pydantic import BaseModel, Field

from annotator.brain import _safe_sympy_parse, latex_to_sympy_candidate
from annotator.checkers.coverage import MATH_INTENTS, covers_written_clause
from annotator.checkers.evidence import audit_plan_evidence
from annotator.config import Settings
from annotator.llm import IncompleteModelResponse, ProviderUnavailableError, generate_with_fallback, is_retryable_provider_error, make_genai_client
from annotator.planner import generate_annotation_plan
from annotator.schema import (
    AnnotationPlan,
    BrainSolution,
    CheckerResult,
    SlideLayout,
    VerifiedTranscript,
)


class _PlanAuditOut(BaseModel):
    plan_score: float = Field(ge=0.0, le=1.0)
    passed: bool
    missing_spoken_steps: list[str] = Field(default_factory=list)
    sign_or_math_errors: list[str] = Field(default_factory=list)
    spoiler_violations: list[str] = Field(default_factory=list)
    repair_instructions: str = ""


def _deterministic_plan_audit(
    plan: AnnotationPlan,
    layout: SlideLayout,
    brain: BrainSolution,
    transcript: VerifiedTranscript,
    enable_proactive_diagrams: bool,
) -> tuple[list[str], dict]:
    """Run deterministic structural, target-ID, option, and SymPy sign checks."""
    issues: list[str] = []
    valid_ids = {el.id for el in layout.elements}
    sympy_checked = 0
    sympy_errors = 0

    prev_non_diag_t = -0.001
    has_diagram = False
    checked_option: Optional[str] = None

    for ev in plan.events:
        if ev.end_time <= ev.start_time:
            issues.append(f"Event {ev.id} has non-positive duration ({ev.start_time}..{ev.end_time}).")
        if ev.action != "draw_diagram":
            if ev.start_time < prev_non_diag_t - 0.05:
                issues.append(f"Event {ev.id} starts out of chronological order ({ev.start_time} < {prev_non_diag_t}).")
            prev_non_diag_t = max(prev_non_diag_t, ev.start_time)
        else:
            has_diagram = True

        if ev.action in {"underline", "highlight", "circle_target", "checkmark"}:
            if ev.target_element_id and ev.target_element_id not in valid_ids:
                issues.append(f"Event {ev.id} references unknown target_element_id '{ev.target_element_id}'.")
            if ev.action == "checkmark" and ev.target_element_id and ev.target_element_id.startswith("opt_"):
                checked_option = ev.target_element_id.replace("opt_", "")

        # SymPy check on write_math equations containing explicit '='
        if ev.action == "write_math" and "=" in ev.latex and "\\Rightarrow" not in ev.latex:
            cand = latex_to_sympy_candidate(ev.latex)
            if cand.count("=") == 1:
                lhs_s, rhs_s = cand.split("=")
                # Check purely numeric equalities deterministically (e.g. \sqrt{3^2+4^2} = \sqrt{25})
                lhs_p = _safe_sympy_parse(lhs_s)
                rhs_p = _safe_sympy_parse(rhs_s)
                if lhs_p is not None and rhs_p is not None and not lhs_p.free_symbols and not rhs_p.free_symbols:
                    sympy_checked += 1
                    try:
                        import sympy as sp

                        diff = sp.simplify(lhs_p - rhs_p)
                        if diff != 0 and abs(complex(diff.evalf())) >= 1e-6:
                            sympy_errors += 1
                            issues.append(
                                f"SymPy numeric/sign mismatch in {ev.id} ('{ev.latex}'): {lhs_p} != {rhs_p}"
                            )
                    except Exception:
                        pass

    if brain.correct_option and checked_option and checked_option != brain.correct_option:
        issues.append(
            f"Checked option '{checked_option}' disagrees with Brain ground truth '{brain.correct_option}'."
        )
    if brain.correct_option and not checked_option:
        issues.append(f"Missing final checkmark/mark on winning option opt_{brain.correct_option}.")

    if enable_proactive_diagrams and brain.proactive_diagram and not has_diagram:
        issues.append("Brain synthesized a proactive diagram, but plan contains no draw_diagram event.")

    # Anti-lumping & spoken math clause-coverage checks
    for ev in plan.events:
        if ev.action == "write_math" and (ev.end_time - ev.start_time) > 8.0:
            issues.append(
                f"Event {ev.id} spans {ev.end_time - ev.start_time:.1f}s (>8s); split into term-by-term inline_right micro-steps."
            )

    math_intents = MATH_INTENTS
    skipped_clauses = 0
    for seg in transcript.segments:
        if (seg.intent in math_intents and (seg.end - seg.start) >= 1.2) or (seg.end - seg.start) >= 3.0:
            covered = any(
                covers_written_clause(ev, seg) if seg.intent in math_intents else
                ev.action != "draw_diagram"
                and min(ev.end_time, seg.end) > max(ev.start_time, seg.start)
                for ev in plan.events
            )
            if not covered:
                skipped_clauses += 1
                label = "Skipped spoken math/conclusion step" if seg.intent in math_intents else "Skipped spoken step"
                issues.append(
                    f"{label} at {seg.start:.1f}-{seg.end:.1f}s: '{seg.text[:75]}'"
                )

    stats = {
        "event_count": len(plan.events),
        "sympy_numeric_checks": sympy_checked,
        "sympy_errors": sympy_errors,
        "skipped_clauses": skipped_clauses,
        "has_diagram": has_diagram,
        "checked_option": checked_option,
    }
    return issues, stats


def plan_and_verify(
    image_path: Path,
    layout_debug_path: Optional[Path],
    layout: SlideLayout,
    transcript: VerifiedTranscript,
    brain: BrainSolution,
    settings: Settings,
) -> tuple[AnnotationPlan, CheckerResult]:
    """Generate AnnotationPlan and audit with AI Checker 2 (up to 3 iterations, Best-of-N)."""
    client = make_genai_client(settings.gemini_api_key)

    best_plan: Optional[AnnotationPlan] = None
    best_score = -1.0
    best_issues: list[str] = []
    best_stats: dict = {}
    repairs_applied: list[str] = []
    repair_feedback: Optional[str] = None
    attempts_used = 0
    unavailable = ""

    seg_dump = "\n".join(
        f"- Seg {s.id} [{s.start:.2f}-{s.end:.2f}s]: {s.text}" for s in transcript.segments
    )

    for attempt in range(1, settings.max_checker_retries + 1):
        attempts_used = attempt
        try:
            candidate = generate_annotation_plan(
                image_path=image_path,
                layout_debug_path=layout_debug_path,
                layout=layout,
                transcript=transcript,
                brain=brain,
                settings=settings,
                repair_feedback=repair_feedback,
            )
        except (errors.ClientError, errors.ServerError, httpx.TransportError, ProviderUnavailableError, IncompleteModelResponse) as exc:
            if best_plan is None or not is_retryable_provider_error(exc):
                raise
            unavailable = "The planning provider could not finish the repair. The earlier plan was kept."
            break

        det_issues, det_stats = _deterministic_plan_audit(
            candidate, layout, brain, transcript, settings.enable_proactive_diagrams
        )

        det_issues.extend(audit_plan_evidence(candidate,brain,transcript))

        events_dump = "\n".join(
            f"- {e.id} [{e.start_time:.2f}-{e.end_time:.2f}s] {e.action} "
            f"(target={e.target_element_id}, latex={e.latex!r}, text={e.text!r}, "
            f"autocorr={e.was_autocorrected}, quote={e.spoken_quote!r})"
            for e in candidate.events
        )

        audit_prompt = f"""You are AI Checker 2 (Pedagogy, Math Sign & Coverage Gate).
Compare the VERIFIED SPOKEN TRANSCRIPT and GROUND-TRUTH BRAIN SOLUTION against the planned STYLUS EVENTS.

VERIFIED SPOKEN TRANSCRIPT:
{seg_dump}

GROUND-TRUTH SOLUTION (SymPy verified={brain.sympy_verified}, option={brain.correct_option}, answer={brain.final_answer_latex}):
Sign Pitfalls: {brain.sign_pitfalls}
Steps: {[s.latex for s in brain.steps]}

PLANNED STYLUS EVENTS:
{events_dump}

DETERMINISTIC CHECKS FOUND:
{det_issues or "None"}

Audit rigorously:
1. Is EVERY spoken formula, substitution, intermediate step, side note, and final answer represented accurately?
2. Check correctness separately from narration fidelity. Flag spoken math errors or a slide/audio conflict for review; never ask the planner to rewrite the teacher. Flag equivalent but changed notation too (e.g., 7/2 rendered as 3.5).
3. Do events appear ONLY when spoken (no premature spoilers)?
4. IMPORTANT: Events with `is_proactive_diagram=True` (or `draw_diagram` matching the Brain's `proactive_diagram`) are INTENTIONAL unspoken visual diagrams — NEVER penalize or ask to remove a proactive `draw_diagram` event just because the audio did not explicitly ask to draw it!
5. Score `plan_score` (0.0 to 1.0): only >= 0.95 if deterministic issues are empty AND coverage/math/timing are crisp."""

        try:
            resp = generate_with_fallback(
                client,
                settings.gemini_flash_model,
                contents=[audit_prompt],
                fallback_models=(settings.gemini_pro_model,),
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=_PlanAuditOut,
                    temperature=0.0,
                ),
            )
        except (errors.ClientError, errors.ServerError, httpx.TransportError, ProviderUnavailableError, IncompleteModelResponse) as exc:
            if not is_retryable_provider_error(exc):
                raise
            if best_plan is None:
                best_plan, best_score, best_issues, best_stats = candidate, 0.0, det_issues, det_stats
            unavailable = "The independent plan audit was unavailable. The available plan was kept."
            break
        audit = _PlanAuditOut.model_validate_json(resp.text)

        # Penalize score strictly if deterministic SymPy or missing-target checks failed
        score = float(audit.plan_score)
        if det_issues:
            score = min(score, max(0.4, 0.90 - 0.1 * len(det_issues)))

        all_issues = (
            det_issues
            + audit.missing_spoken_steps
            + audit.sign_or_math_errors
            + audit.spoiler_violations
        )

        if (not all_issues and score >= settings.min_checker_score) or score > best_score:
            best_score = score
            best_plan = candidate
            best_issues = all_issues
            best_stats = det_stats

        if score >= settings.min_checker_score and not all_issues:
            break

        if attempt < settings.max_checker_retries:
            repair_feedback = "\n".join(all_issues + ([audit.repair_instructions] if audit.repair_instructions else []))
            repairs_applied.append(f"Attempt {attempt} (score={score:.2f}) -> repairing: {repair_feedback[:220]}")

    assert best_plan is not None
    if unavailable:
        best_issues = [*best_issues, unavailable]
        best_stats = {**best_stats, "provider_unavailable": unavailable}
    checker_result = CheckerResult(
        checker_name="AI Checker 2 — SymPy Math, Sign & Plan Coverage Gate",
        attempt=attempts_used,
        score=round(best_score, 4),
        passed=best_score >= settings.min_checker_score and not best_issues,
        issues=best_issues,
        repairs_applied=repairs_applied,
        details=best_stats,
    )
    return best_plan, checker_result
