"""AI Checker 3: Closed-Loop Blind Stylus Vision Readback & Reflow Gate."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from annotator.config import Settings
from annotator.ink.solver import ResolvedScene, resolve_scene_layout
from annotator.llm import generate_with_fallback, make_genai_client
from annotator.planner import generate_annotation_plan
from annotator.renderer import render_snapshot
from annotator.schema import (
    AnnotationPlan,
    BrainSolution,
    CheckerResult,
    ReadbackComparison,
    SlideLayout,
    VerifiedTranscript,
)


class _BlindReadbackOut(BaseModel):
    readback_score: float = Field(ge=0.0, le=1.0)
    per_snapshot_readback: list[str] = Field(
        description="What the AI actually reads from the rendered stylus ink & diagrams in each snapshot image (25%, 50%, 75%, 100%)."
    )
    visual_defects: list[str] = Field(default_factory=list)
    math_or_sign_mismatches: list[str] = Field(default_factory=list)
    recommended_action: str = Field(
        default="pass",
        description="One of: pass | rescale_down | replan_steps",
    )
    repair_instructions: str = ""


def _image_part(p: Path) -> types.Part:
    """Resize snapshot to <=960px JPEG in memory for fast Gemini Vision upload."""
    import io
    from PIL import Image

    with Image.open(p) as im:
        im = im.convert("RGB")
        if max(im.size) > 960:
            im.thumbnail((960, 960))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=82)
        return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")


def verify_stylus_readback(
    image_path: Path,
    layout_debug_path: Optional[Path],
    layout: SlideLayout,
    transcript: VerifiedTranscript,
    brain: BrainSolution,
    plan: AnnotationPlan,
    work_dir: Path,
    settings: Settings,
) -> tuple[AnnotationPlan, ResolvedScene, CheckerResult, list[ReadbackComparison]]:
    """Render snapshots and run AI Checker 3 (Blind Vision Readback vs Audio & Brain, max 3x)."""
    client = make_genai_client(settings.gemini_api_key)
    dur = max(1.0, plan.total_duration)
    fracs = [0.25, 0.50, 0.75, 1.0]

    best_plan = plan
    best_scene = resolve_scene_layout(layout, plan, base_scale=1.0)
    best_score = -1.0
    best_comparisons: list[ReadbackComparison] = []
    best_issues: list[str] = []
    repairs_applied: list[str] = []
    attempts_used = 0
    current_scale = 1.0

    for attempt in range(1, settings.max_checker_retries + 1):
        attempts_used = attempt
        scene = resolve_scene_layout(layout, plan, base_scale=current_scale)
        snap_paths: list[Path] = []
        snap_times: list[float] = []
        for idx, frac in enumerate(fracs):
            t_sec = round(dur * frac, 2)
            sp = work_dir / f"readback_att{attempt}_{int(frac*100)}.png"
            render_snapshot(image_path, scene, t_sec, sp)
            snap_paths.append(sp)
            snap_times.append(t_sec)

        # IMPORTANT: Do NOT give the Blind Readback Checker the Planner JSON!
        # It must inspect ONLY the rendered stylus pixels & compare against the verified transcript + ground truth!
        prompt = f"""You are AI Checker 3 (Blind Stylus Vision Readback Auditor).
You are looking at 4 progressive snapshots (at 25%, 50%, 75%, and 100% of the video) showing what the stylus ACTUALLY drew onto the slide.
You are NOT given the planner JSON — read strictly from the rendered handwritten ink, underlines, diagrams, boxes, and checkmarks!

VERIFIED AUDIO TRANSCRIPT SUMMARY:
{transcript.full_text}

INDEPENDENT STEM GROUND TRUTH:
- Answer: {brain.final_answer_text} ({brain.final_answer_latex})
- Option: {brain.correct_option}
- Sign Pitfalls: {brain.sign_pitfalls}

DETERMINISTIC SPATIAL WARNINGS:
{scene.layout_warnings or "None"}

TASK:
1. In `per_snapshot_readback`, read back aloud what is visibly written/drawn by the stylus in each of the 4 images (equations, numbers, + / - signs, diagrams/axes/points/labels, underlines, checkmarks).
2. Check for `visual_defects`: overlapping equations, unreadable superscripts/radicals, clipped edges, text colliding with the question text or PW logo, or messy diagram labels.
3. Check for `math_or_sign_mismatches`: any discrepancy between what the stylus visibly wrote vs. what was spoken & mathematically true (e.g. missing minus sign, wrong digit, missing proactive diagram, wrong checked option).
4. Score `readback_score` (0.0 to 1.0): only >= 0.95 if handwriting + diagrams are crisp, legible, overlap-free, and faithfully capture the spoken + verified solution!
5. Set `recommended_action`:
   - `pass` if `readback_score >= 0.95`
   - `rescale_down` if content is legible & mathematically right, just cramped/overlapping/clipping
   - `replan_steps` if equations/diagrams/signs themselves are wrong or missing."""

        contents: list = [_image_part(p) for p in snap_paths] + [prompt]
        resp = generate_with_fallback(
            client,
            settings.gemini_flash_model,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_BlindReadbackOut,
                temperature=0.0,
            ),
        )
        rb = _BlindReadbackOut.model_validate_json(resp.text)

        score = float(rb.readback_score)
        if scene.layout_warnings:
            score = min(score, 0.89)

        all_issues = list(scene.layout_warnings) + rb.visual_defects + rb.math_or_sign_mismatches
        if all_issues:
            score = min(score, 0.89)
        comparisons: list[ReadbackComparison] = []
        for idx, frac in enumerate(fracs):
            expected_ev = [
                e.expected_readback or e.latex or e.text or e.action
                for e in plan.events
                if e.start_time <= snap_times[idx]
            ]
            rb_txt = rb.per_snapshot_readback[idx] if idx < len(rb.per_snapshot_readback) else ""
            comparisons.append(
                ReadbackComparison(
                    snapshot_label=f"{int(frac * 100)}%",
                    time_sec=snap_times[idx],
                    stylus_readback_text=rb_txt,
                    expected_summary="; ".join(expected_ev[-4:]),
                    match_score=score,
                    visual_defects=rb.visual_defects if idx == len(fracs) - 1 else [],
                )
            )

        if score > best_score:
            best_score = score
            best_plan = plan
            best_scene = scene
            best_comparisons = comparisons
            best_issues = all_issues

        if score >= settings.min_checker_score and not all_issues:
            break

        if attempt == settings.max_checker_retries:
            break

        if rb.recommended_action == "rescale_down" or scene.layout_warnings:
            current_scale *= 0.86
            repairs_applied.append(f"Attempt {attempt} (score={score:.2f}): spatial reflow scale -> {current_scale:.2f}")
        else:
            repairs_applied.append(f"Attempt {attempt} (score={score:.2f}): replanning -> {rb.repair_instructions[:180]}")
            plan = generate_annotation_plan(
                image_path=image_path,
                layout_debug_path=layout_debug_path,
                layout=layout,
                transcript=transcript,
                brain=brain,
                settings=settings,
                repair_feedback=f"BLIND STYLUS READBACK ISSUES:\n{'; '.join(all_issues)}\n{rb.repair_instructions}",
            )

    checker_result = CheckerResult(
        checker_name="AI Checker 3 — Blind Stylus Vision Readback Gate",
        attempt=attempts_used,
        score=round(best_score, 4),
        passed=best_score >= settings.min_checker_score and not best_issues,
        issues=best_issues,
        repairs_applied=repairs_applied,
        details={
            "scale_used": round(best_scene.scale_used, 3),
            "total_strokes": len(best_scene.strokes),
        },
    )
    return best_plan, best_scene, checker_result, best_comparisons
