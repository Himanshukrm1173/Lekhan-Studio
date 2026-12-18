"""Streamlit web interface for the Automated Stylus Annotation System."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
import uuid
from pathlib import Path
from typing import Optional

# Ensure Streamlit uses local workspace config and disables external metrics
_WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
os.environ.setdefault("STREAMLIT_CONFIG_DIR", str(_WORKSPACE_ROOT / ".streamlit"))
os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

import streamlit as st
from PIL import Image, ImageOps

from annotator.config import get_settings
from annotator.layout import NoWritingAreaError
from annotator.pipeline import IncompleteLessonError, PipelineResult, run_pipeline
from annotator.schema import VerificationReport

LOG = logging.getLogger(__name__)


def prepare_slide(data: bytes) -> bytes:
    """Decode the entire slide before preview, preserving correctly oriented JPEGs."""
    with Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as source:
        source.load()
        if source.format == "JPEG" and source.getexif().get(274, 1) == 1:
            return data
        rgba = ImageOps.exif_transpose(source).convert("RGBA")
        board = Image.new("RGB", rgba.size, "white")
        board.paste(rgba, mask=rgba.getchannel("A"))
        output = io.BytesIO()
        board.save(output, format="JPEG", quality=97)
        return output.getvalue()


def has_audio_samples(path: Path) -> bool:
    """Check for decodable audio, including the audio track of a MOV upload."""
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
         "-t", "0.2", "-ac", "1", "-ar", "8000", "-f", "s16le", "pipe:1"],
        capture_output=True, timeout=15,
    )
    return result.returncode == 0 and bool(result.stdout)


def hosted_failure_detail(exc: Exception) -> str:
    """Identify the failing code path without disclosing provider responses or uploads."""
    detail = type(exc).__name__
    status = getattr(exc, "code", None)
    if isinstance(status, int) and 400 <= status <= 599:
        detail += f" HTTP {status}"
    for frame in reversed(traceback.extract_tb(exc.__traceback__)):
        path = Path(frame.filename)
        if "annotator" in path.parts and path.name != "streamlit_app.py":
            return f"{detail} ({path.stem}.{frame.name})"
    return detail


def get_available_sample_run(runs_dir: Path = Path("runs")) -> Optional[dict]:
    """Find the most recent complete sample in the supplied directory."""
    if not runs_dir.exists():
        return None
    for folder in sorted(runs_dir.iterdir(), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True):
        if not folder.is_dir() or folder.name.startswith(("_", ".")):
            continue
        # Check for image and audio
        img = None
        for cand in ["upload_slide.jpeg", "upload_slide.jpg", "slide.jpeg", "slide.jpg"]:
            if (folder / cand).exists():
                img = folder / cand
                break
        aud = None
        for cand in ["upload_audio.mp3", "master_sync.wav", "asr_16k.wav"]:
            if (folder / cand).exists():
                aud = folder / cand
                break
        if img and aud:
            return {"dir": folder, "image": img, "audio": aud}
    return None


def share_sample(run_dir: Path, shared_dir: Path) -> None:
    """Publish only the slide and audio the visitor explicitly shared."""
    shared_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=shared_dir) as scratch:
        staged = Path(scratch)
        shutil.copyfile(run_dir / "slide.jpg", staged / "slide.jpg")
        shutil.copyfile(run_dir / "master_sync.wav", staged / "master_sync.wav")
        staged.rename(shared_dir / uuid.uuid4().hex)


def init_session():
    if "pipeline_result" not in st.session_state:
        st.session_state["pipeline_result"] = None
    if "sample_loaded" not in st.session_state:
        st.session_state["sample_loaded"] = False


def main(*, hosted: bool = False):
    # Page configuration
    st.set_page_config(
        page_title="Lekhan Studio",
        page_icon="✍️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Custom CSS for polished typography & clean spacing
    st.markdown(
        """
        <style>
        .main-title {
            font-size: 2.2rem;
            font-weight: 700;
            margin-bottom: 0.2rem;
            color: #1E293B;
        }
        .main-subtitle {
            font-size: 1.05rem;
            color: #64748B;
            margin-bottom: 1.5rem;
        }
        .status-badge {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 0.85rem;
            font-weight: 600;
        }
        .badge-pass { background-color: #DCFCE7; color: #166534; }
        .badge-warn { background-color: #FEF3C7; color: #92400E; }
        .badge-fail { background-color: #FEE2E2; color: #991B1B; }
        .card-box {
            background: rgba(30, 41, 59, 0.88);
            color: #F8FAFC;
            border: 1px solid #334155;
            border-radius: 10px;
            padding: 16px;
            margin-bottom: 15px;
        }
        .card-box h4 {
            color: #F8FAFC !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    init_session()
    base_settings = get_settings()
    shared_samples_dir = _WORKSPACE_ROOT / "runs" / "_shared_samples"
    custom_gemini = None

    # Sidebar: Configuration & Controls
    with st.sidebar:
        st.title("⚙️ Engine Controls")

        # API Keys & Engine Status
        gemini_ok = bool(base_settings.gemini_api_key or os.getenv("GEMINI_API_KEY"))
        sarvam_ok = bool(base_settings.sarvam_api_key or os.getenv("SARVAM_API_KEY"))

        st.subheader("🔑 API Key Status")
        gem_badge = '<span class="status-badge badge-pass">Ready</span>' if gemini_ok else '<span class="status-badge badge-fail">Missing</span>'
        sar_badge = '<span class="status-badge badge-pass">Ready</span>' if sarvam_ok else '<span class="status-badge badge-warn">Optional</span>'

        col_k1, col_k2 = st.columns(2)
        with col_k1:
            st.markdown(f"**Gemini:** {gem_badge}", unsafe_allow_html=True)
        with col_k2:
            st.markdown(f"**Sarvam:** {sar_badge}", unsafe_allow_html=True)

        if hosted and not (base_settings.has_generation_provider and sarvam_ok):
            st.info("Video generation is unavailable until the owner configures Sarvam and either Gemini or NVIDIA.")
        elif not gemini_ok and base_settings.has_generation_provider:
            st.info("NVIDIA is available for generation.")
        elif not hosted and not gemini_ok:
            custom_gemini = st.text_input("Enter Gemini API Key", type="password")

        st.divider()

        # Models & ASR
        st.subheader("🧠 Models & Speech")
        gemini_model = st.selectbox(
            "Gemini Intelligence Model",
            options=list(dict.fromkeys([base_settings.gemini_flash_model, base_settings.gemini_pro_model])),
            index=0,
            help="Flash-Lite handles routine work. Flash is available for harder repair passes.",
        )

        whisper_engine = st.radio(
            "Speech Recognition",
            options=(["Sarvam Saaras:v4 (Cloud)"] if hosted else
                     ["Sarvam Saaras:v4 (Cloud)", "Local MLX Whisper (On-Device)"]),
            index=0 if hosted or sarvam_ok else 1,
            help="Sarvam AI handles conversational Hinglish with code-switching. Local MLX Whisper runs entirely on Apple Silicon.",
        )

        st.divider()

        # Intelligence & Verification Toggles
        st.subheader("🛡️ STEM Brain & Guardrails")
        enable_brain = st.checkbox(
            "SymPy Algebraic Verification",
            value=True,
            help="Checks equations with Python SymPy to autocorrect teacher slip-of-the-tongue sign errors (+/-).",
        )
        enable_diagrams = st.checkbox(
            "Proactive Diagram Synthesis",
            value=base_settings.enable_proactive_diagrams,
            help="Draws Rough.js-style geometric diagrams and physics setups even if teacher doesn't explicitly dictate lines.",
        )
        enable_pen_cursor = st.checkbox(
            "Animated Stylus Cursor",
            value=base_settings.enable_pen_cursor,
            help="Renders realistic pen tip dot hovering during writing.",
        )

        st.divider()

        # Render Quality & Speed
        st.subheader("🎬 Video Render Quality")
        output_height = st.selectbox(
            "Output Resolution",
            options=[720, 1080],
            index=0 if base_settings.output_height == 720 else 1,
            format_func=lambda height: f"{height}p",
            help="720p renders fewer pixels per frame. Choose 1080p for more detail.",
        )
        fps = st.select_slider("Target Framerate (FPS)", options=[15, 24, 30, 60], value=30)
        max_drift = st.slider(
            "Max Allowed Audio Sync Drift (ms)",
            min_value=50,
            max_value=300,
            value=150,
            step=25,
            help="AI Checker 4 re-times strokes if visual ink lags behind teacher's spoken audio.",
        )

    # Header
    st.markdown('<div class="main-title">✍️ Lekhan Studio</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="main-subtitle">Synchronized handwritten math, rough diagrams, and STEM Brain autocorrection from static slides + audio.</div>',
        unsafe_allow_html=True,
    )

    # 1-Click Sample Preloader
    sample_info = get_available_sample_run(shared_samples_dir) if hosted else get_available_sample_run()
    col_head1, col_head2 = st.columns([3, 1])
    with col_head2:
        if sample_info and st.button("📂 Load Recent Test Sample", help="Quickly populates the input with the latest test question"):
            st.session_state["sample_loaded"] = True
            st.rerun()

    # Input Section: Slide + Audio
    col_left, col_right = st.columns(2)

    slide_bytes = None
    with col_left:
        st.markdown("### 1. Question Slide Image")
        uploaded_image = st.file_uploader(
            "Upload Slide Image (JPEG, PNG, WebP)",
            type=["png", "jpg", "jpeg", "webp"],
            key="slide_uploader",
        )
        if not uploaded_image and st.session_state.get("sample_loaded") and sample_info:
            st.info(f"Loaded sample image from: `{sample_info['image'].name}`")
            st.image(str(sample_info["image"]), caption="Test Slide Preview", width="stretch")
        elif uploaded_image:
            try:
                slide_bytes = prepare_slide(uploaded_image.getvalue())
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                st.error("Could not read the slide. Upload a complete JPEG, PNG or WebP image.")
            else:
                st.image(slide_bytes, caption="Uploaded Slide Preview", width="stretch")
        else:
            st.caption("Upload a slide containing a question, diagram, or formula.")

    with col_right:
        st.markdown("### 2. Teacher Audio Narration")
        uploaded_audio = st.file_uploader(
            "Upload Teacher Narration (MP3, MPEG, WAV, M4A, MOV, AAC)",
            type=["mp3", "mpeg", "wav", "m4a", "mov", "aac"],
            key="audio_uploader",
        )
        if not uploaded_audio and st.session_state.get("sample_loaded") and sample_info:
            st.info(f"Loaded sample audio from: `{sample_info['audio'].name}`")
            st.audio(str(sample_info["audio"]))
        elif uploaded_audio:
            if uploaded_audio.size:
                st.audio(uploaded_audio, format=uploaded_audio.type or "audio/mpeg")
            else:
                st.error("The audio file is empty. Upload a recording with narration.")
        else:
            st.caption("Upload teacher's spoken audio explaining the solution in Hinglish, Hindi, or English.")

    st.markdown("<br>", unsafe_allow_html=True)

    publish_as_sample = False
    if hosted and uploaded_image and uploaded_audio:
        publish_as_sample = st.checkbox(
            "Share this upload as a sample",
            value=False,
            key="share_sample_" + hashlib.sha256(uploaded_image.getbuffer()).hexdigest()
                + hashlib.sha256(uploaded_audio.getbuffer()).hexdigest(),
            help="If checked, this slide and audio may be shown to anyone who opens the app. "
                 "Only share files you have permission to publish.",
        )

    # Generate Button
    use_sample = bool(st.session_state.get("sample_loaded") and sample_info)
    slide_ready = bool(slide_bytes) if uploaded_image is not None else use_sample
    audio_ready = bool(uploaded_audio.size) if uploaded_audio is not None else use_sample
    run_ready = slide_ready and audio_ready
    if hosted:
        run_ready = run_ready and base_settings.has_generation_provider and sarvam_ok
    btn_generate = st.button(
        "🚀 Generate Synchronized Annotation Video",
        type="primary",
        disabled=not run_ready,
        width="stretch",
    )

    if btn_generate:
        # Prepare working input files
        if hosted:
            if "hosted_workspace" not in st.session_state:
                st.session_state["hosted_workspace"] = tempfile.TemporaryDirectory(prefix="lekhan-session-")
            runs_dir = Path(st.session_state["hosted_workspace"].name)
        else:
            runs_dir = Path("runs")
        rid = uuid.uuid4().hex[:10]
        stage_dir = runs_dir / f"web_{rid}"
        stage_dir.mkdir(parents=True, exist_ok=True)

        input_img_path = stage_dir / "input_slide.jpg"
        input_aud_path = stage_dir / "input_audio.wav"

        if slide_bytes is not None:
            input_img_path.write_bytes(slide_bytes)
        elif sample_info:
            shutil.copy2(sample_info["image"], input_img_path)

        if uploaded_audio:
            input_aud_path.write_bytes(uploaded_audio.getbuffer())
            try:
                valid_audio = has_audio_samples(input_aud_path)
            except (OSError, subprocess.TimeoutExpired):
                st.error("Could not start the audio check. Verify that FFmpeg is installed and try again.")
                return
            if not valid_audio:
                st.session_state["pipeline_result"] = None
                st.error("No playable audio track found. Re-export the narration as MP3 or WAV and upload it again.")
                return
        elif sample_info:
            shutil.copy2(sample_info["audio"], input_aud_path)

        # Runtime Settings
        active_settings = get_settings(
            gemini_api_key=custom_gemini,
            runs_dir=runs_dir if hosted else None,
            gemini_flash_model=gemini_model,
            gemini_pro_model=base_settings.gemini_pro_model,
            enable_local_mlx_whisper=(whisper_engine == "Local MLX Whisper (On-Device)"),
            enable_proactive_diagrams=enable_diagrams,
            enable_pen_cursor=enable_pen_cursor,
            output_fps=fps,
            output_height=output_height,
            max_sync_drift_ms=float(max_drift),
        )

        if active_settings.enable_local_mlx_whisper:
            active_settings = active_settings.model_copy(update={"sarvam_api_key": ""})

        # Progress UI
        progress_bar = st.progress(0, text="Initializing Pipeline...")
        status_box = st.status("🎬 Executing Annotation Pipeline...", expanded=True)
        last_stage = "initialization"

        def on_progress(stage: str, pct: float, msg: str):
            nonlocal last_stage
            last_stage = stage
            progress_bar.progress(int(pct), text=f"[{stage.upper()}] {msg}")
            status_box.write(f"• **{stage.capitalize()}** ({int(pct)}%): {msg}")

        try:
            with status_box:
                st.write("Starting multi-stage verification pipeline...")
                result = run_pipeline(
                    image_path=input_img_path,
                    audio_path=input_aud_path,
                    output_mp4=stage_dir / "final_annotated_video.mp4",
                    settings=active_settings,
                    run_id=f"web_{rid}",
                    progress_cb=on_progress,
                )
                label = ("✅ Annotation Video Rendered Successfully!" if result.report.passed_all_gates
                         else "⚠️ Needs review: video rendered, but not all checks passed.")
                status_box.update(label=label, state="complete", expanded=False)

            st.session_state["pipeline_result"] = result
            if publish_as_sample:
                try:
                    share_sample(result.run_dir, shared_samples_dir)
                    st.success("Your slide and audio are now available as a shared recent sample.")
                except OSError:
                    st.warning("The video is ready, but the shared sample could not be saved.")
            if result.report.passed_all_gates:
                st.balloons()
        except NoWritingAreaError as exc:
            st.session_state["pipeline_result"] = None
            status_box.update(label="Slide needs more writing space", state="error")
            st.warning(str(exc))
        except IncompleteLessonError as exc:
            st.session_state["pipeline_result"] = None
            status_box.update(label="Needs review: no written solution", state="error")
            st.warning("The lesson has no written working. No video was exported.")
            for issue in exc.issues[:20]:
                st.text(issue)
        except Exception as exc:
            st.session_state["pipeline_result"] = None
            if hosted:
                detail = hosted_failure_detail(exc)
                LOG.error("Run web_%s failed in %s: %s", rid, last_stage, detail)
                status_box.update(label="Video generation failed", state="error")
                if last_stage == "checker1":
                    st.error("Listening failed before a usable transcript was available. Check the audio track and retry.")
                else:
                    st.error(f"The video could not be generated during {last_stage}.")
                st.caption(f"Run ID: web_{rid} · Diagnostic: {detail}")
            else:
                status_box.update(label=f"❌ Pipeline Failed: {exc}", state="error")
                st.error(f"Error during video generation: {exc}")
                st.exception(exc)

    # Render Results Section
    result: Optional[PipelineResult] = st.session_state.get("pipeline_result")
    if result and result.output_mp4.exists():
        st.divider()
        st.subheader("🎥 Annotated Output Video & Quality Dashboard")

        col_vid, col_stats = st.columns([3, 2])

        with col_vid:
            st.video(str(result.output_mp4))
            with open(result.output_mp4, "rb") as vf:
                st.download_button(
                    label="⬇️ Download Annotated Video (.mp4)",
                    data=vf,
                    file_name=f"annotated_solution_{result.run_id}.mp4",
                    mime="video/mp4",
                    width="stretch",
                )
            st.download_button(
                label="Download verification report (.json)",
                data=result.report.model_dump_json(indent=2),
                file_name=f"verification_{result.run_id}.json",
                mime="application/json",
                on_click="ignore",
            )

        with col_stats:
            status_badge_html = '<span class="status-badge badge-pass">PASSED ALL GATES</span>' if result.report.passed_all_gates else '<span class="status-badge badge-warn">FLAGGED FOR REVIEW</span>'
            st.markdown(
                f"""
                <div class="card-box">
                    <h4 style="margin-top:0;">📊 Execution Summary</h4>
                    <p><b>Run ID:</b> <code>{result.run_id}</code></p>
                    <p><b>Overall Verification Score:</b> <b>{result.report.overall_score * 100:.1f}%</b></p>
                    <p><b>Pipeline Status:</b> {status_badge_html}</p>
                    <p><b>Autocorrections Applied:</b> {len(result.report.autocorrections)}</p>
                    <p><b>Proactive Diagrams Drawn:</b> {result.report.proactive_diagrams_added}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            diagnostics = result.report.timing_diagnostics
            spoken_issues = diagnostics.get("spoken_step_issues", [])
            plan_provider_issue = result.report.plan_check.details.get("provider_unavailable")
            if plan_provider_issue:
                st.warning(plan_provider_issue)
            if result.report.readback_check.checker_name == "Vision readback unavailable":
                for issue in result.report.readback_check.issues:
                    st.text(issue)
            if spoken_issues:
                st.warning("Spoken steps need review. This export is a preview, not a verified lesson.")
                for issue in spoken_issues[:20]:
                    st.text(issue)
            if diagnostics.get("spoken_steps_required"):
                st.caption(f"Spoken steps matched in plan: {diagnostics['spoken_steps_matched_in_plan']}"
                           f"/{diagnostics['spoken_steps_required']}.")

            # Verification Gate Badges
            rep = result.report
            b_listen = "badge-pass" if rep.listening_check.passed else "badge-fail"
            b_plan = "badge-pass" if rep.plan_check.passed else "badge-fail"
            b_read = "badge-pass" if rep.readback_check.passed else "badge-fail"
            b_sync = "badge-pass" if rep.sync_check.passed else "badge-fail"

            st.markdown(
                f"""
                <div style="display:flex; flex-wrap:wrap; gap:8px;">
                    <span class="status-badge {b_listen}">Gate 1: Listening ({rep.listening_check.score*100:.0f}%)</span>
                    <span class="status-badge {b_plan}">Gate 2: Math Plan ({rep.plan_check.score*100:.0f}%)</span>
                    <span class="status-badge {b_read}">Gate 3: Vision Readback ({rep.readback_check.score*100:.0f}%)</span>
                    <span class="status-badge {b_sync}">Gate 4: Sync Alignment ({rep.sync_check.score*100:.0f}%)</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("Verification details"):
                for label, gate in (("Listening", rep.listening_check), ("Math Plan", rep.plan_check),
                                    ("Vision Readback", rep.readback_check), ("Sync Alignment", rep.sync_check)):
                    if gate.issues:
                        st.markdown(f"**{label}**")
                        for issue in gate.issues:
                            st.text(issue)
                if diagnostics.get("pacing_notes"):
                    st.markdown("**Pacing notes**")
                    for note in diagnostics["pacing_notes"]:
                        st.text(note)

        # Detailed Inspection Tabs
        tab_math, tab_transcript, tab_plan, tab_readback, tab_layout = st.tabs(
            [
                "📐 STEM Brain & Math",
                "🎙️ Spoken Transcript",
                "⏱️ Annotation Timeline",
                "👁️ Vision Readback Snapshots",
                "🔍 Slide Layout & Safe Zones",
            ]
        )

        with tab_math:
            st.markdown("#### 🧠 Independent STEM Brain Solution")
            st.markdown(f"**Question Identified:** {result.brain.problem_summary}")
            st.markdown(f"**Final Answer:** `{result.brain.final_answer_text}`")
            if result.brain.final_answer_latex:
                st.latex(result.brain.final_answer_latex)

            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.markdown("##### Independent Solution Steps")
                for step in result.brain.steps:
                    st.markdown(f"**Step {step.step_number}:** {step.description}")
                    if step.latex:
                        st.latex(step.latex)
                if result.brain.sympy_verified:
                    st.caption(f"✅ SymPy Verified Valid ({result.brain.sympy_details})")

            with col_m2:
                st.markdown("##### Autocorrections & Sign Pitfalls")
                if result.report.autocorrections:
                    for ac in result.report.autocorrections:
                        st.warning(
                            f"**Spoken:** \"{ac['spoken_quote']}\" → **Written:** `${ac['written_latex']}$`\n\n*Reason:* {ac['reason']}"
                        )
                else:
                    st.info("No spoken teacher slip-of-tongue sign errors detected.")

                if result.brain.sign_pitfalls:
                    st.markdown("##### Watched Pitfalls")
                    for p in result.brain.sign_pitfalls:
                        st.markdown(f"- ⚠️ {p}")

        with tab_transcript:
            st.markdown("#### 🎙️ Dual-Ear Multimodal Verified Transcript")
            st.markdown(f"**Language Mix:** `{result.transcript.language_mix}`")
            st.markdown(f"**Clean Spoken Text:**\n> {result.transcript.full_text}")

            st.markdown("##### Word-Level Timestamps")
            words_data = [
                {
                    "ID": w.id,
                    "Word": w.text,
                    "Start (s)": f"{w.start:.3f}",
                    "End (s)": f"{w.end:.3f}",
                    "Duration (ms)": f"{int((w.end - w.start) * 1000)}",
                    "Confidence": f"{w.confidence:.2f}",
                }
                for w in result.transcript.words
            ]
            st.dataframe(words_data, height=300, width="stretch")

        with tab_plan:
            st.markdown("#### ⏱️ Choreographed Stylus Stroke Timeline")
            plan_data = [
                {
                    "Time (s)": f"{ev.start_time:.2f} - {ev.end_time:.2f}",
                    "Action": ev.action,
                    "Content": ev.latex or ev.text or (ev.diagram.title if ev.diagram else "") or ev.target_phrase or "",
                    "Target / Placement": ev.target_element_id or ev.placement_hint,
                    "Spoken Cue": ev.spoken_quote or "",
                    "Autocorrected": "Yes ⚠️" if ev.was_autocorrected else "No",
                }
                for ev in result.plan.events
            ]
            st.dataframe(plan_data, height=350, width="stretch")

        with tab_readback:
            st.markdown("#### 👁️ Blind Stylus Vision Readback (AI Checker 3)")
            st.markdown(
                "The system captures visual snapshots of the slide at 25%, 50%, 75%, and 100% video timestamps and asks a blind vision agent to read what is written to ensure zero illegibility or spatial collision."
            )

            cols = st.columns(4)
            pcts = [25, 50, 75, 100]
            for col, pct in zip(cols, pcts):
                with col:
                    st.markdown(f"**Progress Snapshot ({pct}%)**")
                    snap_path = result.run_dir / f"readback_att1_{pct}.png"
                    if not snap_path.exists():
                        for att in [3, 2, 1]:
                            alt = result.run_dir / f"readback_att{att}_{pct}.png"
                            if alt.exists():
                                snap_path = alt
                                break
                    if snap_path.exists():
                        st.image(str(snap_path), caption=f"T = {pct}%", width="stretch")
                    else:
                        st.caption("Snapshot not saved.")

        with tab_layout:
            st.markdown("#### 🔍 Slide OCR & Watermark Safe Zones")
            debug_img = result.run_dir / "layout_debug.png"
            if debug_img.exists():
                st.image(
                    str(debug_img),
                    caption="Writing area in purple, diagram area in orange, detected text in blue and options in green",
                    width="stretch",
                )
            col_l1, col_l2 = st.columns(2)
            with col_l1:
                st.markdown(f"**Slide Resolution:** {result.layout.width} × {result.layout.height}")
                wz = result.layout.work_zone
                dz = result.layout.diagram_zone
                st.markdown(f"**Work Zone:** `({wz.x1:.0f}, {wz.y1:.0f}) → ({wz.x2:.0f}, {wz.y2:.0f})`")
                st.markdown(f"**Diagram Zone:** `({dz.x1:.0f}, {dz.y1:.0f}) → ({dz.x2:.0f}, {dz.y2:.0f})`")
            with col_l2:
                st.markdown(f"**Detected Elements:** {len(result.layout.elements)}")
                for el in result.layout.elements[:12]:
                    st.markdown(f"- `{el.id}` (**{el.role}**): {el.text[:55]}")


def run_app():
    """Entry point for CLI command 'annotate-streamlit'."""
    from streamlit.web import cli as stcli

    script_path = str(Path(__file__).resolve())
    sys.argv = ["streamlit", "run", script_path] + sys.argv[1:]
    sys.exit(stcli.main())


if __name__ == "__main__":
    if st.runtime.exists():
        main()
    else:
        run_app()
