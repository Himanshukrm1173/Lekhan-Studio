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


def _readback_prompt(brain: BrainSolution) -> str:
    return f"""Audit the visible stylus ink in four chronological snapshots at 25%, 50%, 75%, and 100%.
The snapshots are cumulative. A partially written expression in an earlier snapshot is expected.

INDEPENDENT STEM SOLUTION
- Final answer: {brain.final_answer_text} ({brain.final_answer_latex})
- Correct option, if any: {brain.correct_option}
- Sign pitfalls: {brain.sign_pitfalls}

1. In per_snapshot_readback transcribe the equations, signs, and diagram labels you can actually see.
   Distinguish rendered ink from the original slide. Use the reference solution only after reading the images.
2. Report overlap, clipping, illegible notation, or ink obscuring the question as visual_defects.
   A short strike intentionally crossing a cancelled term is valid mathematical notation.
3. Report incorrect visible math, a wrong option, or a missing final answer as math_or_sign_mismatches.
   Judge a legible correction by its visible mathematics. A correction label is valid annotation.
4. Give a score of at least 0.95 only when the finished board is readable and mathematically correct.
   Localize defects to the snapshot and visible region. Recommend rescale_down for spatial defects,
   replan_steps for incorrect or missing content, or pass when there are no defects."""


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
    """Read rendered snapshots against the independent solution."""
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

        contents: list = [_image_part(p) for p in snap_paths] + [_readback_prompt(brain)]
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
