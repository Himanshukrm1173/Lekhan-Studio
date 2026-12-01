"""End-to-end Automated Annotation Pipeline orchestrator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from annotator.asr import extract_acoustic_ear, normalize_audio
from annotator.brain import solve_slide_independently
from annotator.checkers.listening_checker import listen_and_verify
from annotator.checkers.plan_checker import plan_and_verify
from annotator.checkers.readback_checker import verify_stylus_readback
from annotator.checkers.sync_checker import verify_and_align_sync
from annotator.config import Settings
from annotator.layout import analyze_slide_layout, render_layout_debug
from annotator.renderer import render_video_mp4
from annotator.schema import (
    AnnotationPlan,
    BrainSolution,
    SlideLayout,
    VerificationReport,
    VerifiedTranscript,
)


ProgressCallback = Optional[Callable[[str, float, str], None]]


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

    # Stage 1A Acoustic Ear + Stage 2.5 STEM Brain in parallel
    notify("brain", 22.0, "Running acoustic word ASR & independent SymPy STEM Brain in parallel...")
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_ear = pool.submit(extract_acoustic_ear, asr_wav, settings)
        fut_brain = pool.submit(solve_slide_independently, local_img, layout, settings)
        acoustic_ear = fut_ear.result()
        brain = fut_brain.result()

    (run_dir / "brain_solution.json").write_text(brain.model_dump_json(indent=2), encoding="utf-8")

    # Stage 1B + AI Checker 1: Dual-Ear Multimodal Listening & Slice Re-Listen
    notify("checker1", 44.0, "Running Dual-Ear Hinglish Listening & AI Checker 1...")
    transcript, listening_check = listen_and_verify(
        master_wav=master_wav,
        image_path=local_img,
        layout=layout,
        acoustic_ear=acoustic_ear,
        duration_sec=duration_sec,
        work_dir=run_dir,
        settings=settings,
    )
    (run_dir / "verified_transcript.json").write_text(transcript.model_dump_json(indent=2), encoding="utf-8")

    # Stage 3 + AI Checker 2: Intelligent Stylus Planner & SymPy Sign/Coverage Gate
    notify("checker2", 58.0, "Choreographing strokes/diagrams & verifying math signs (AI Checker 2)...")
    plan, plan_check = plan_and_verify(
        image_path=local_img,
        layout_debug_path=layout_debug,
        layout=layout,
        transcript=transcript,
        brain=brain,
        settings=settings,
    )

    # Stage 4 + AI Checker 3: Rough-Skia/Bezier Layout + Blind Stylus Vision Readback Gate
    notify("checker3", 72.0, "Synthesizing stylus ink & running Blind Vision Readback (AI Checker 3)...")
    plan, scene, readback_check, readback_comparisons = verify_stylus_readback(
        image_path=local_img,
        layout_debug_path=layout_debug,
        layout=layout,
        transcript=transcript,
        brain=brain,
        plan=plan,
        work_dir=run_dir,
        settings=settings,
    )

    # AI Checker 4: Acoustic Sync & Natural Pacing Gate
    notify("checker4", 82.0, "Auditing acoustic word-to-stroke sync & pause pacing (AI Checker 4)...")
    plan, scene, sync_check = verify_and_align_sync(plan, scene, transcript, settings)
    (run_dir / "annotation_plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")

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
    (run_dir / "verification_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")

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
    notify("done", 100.0, f"Completed! Output saved to {final_mp4}")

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
