"""Command-line entrypoint for the Automated Annotation System."""

from __future__ import annotations

import argparse
from pathlib import Path

from annotator.config import OutputHeight, get_settings
from annotator.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="annotate",
        description="Automated Annotation System: static slide + audio narration -> synced stylus MP4.",
    )
    parser.add_argument("--image", required=True, type=Path, help="Input static question slide image (.jpg/.png)")
    parser.add_argument("--audio", required=True, type=Path, help="Input teacher narration audio (.mpeg/.mp3/.wav/.mov)")
    parser.add_argument("--output", required=True, type=Path, help="Output annotated video path (.mp4)")
    parser.add_argument("--gemini-key", default=None, help="Override GEMINI_API_KEY")
    parser.add_argument("--sarvam-key", default=None, help="Override SARVAM_API_KEY (optional)")
    parser.add_argument("--fps", type=int, default=None, help="Video frame rate (default: 30)")
    parser.add_argument("--resolution", type=int, choices=list(OutputHeight), help="Video resolution in pixels high (default: 720)")
    parser.add_argument("--run-id", default=None, help="Optional run ID for checkpoint folder under runs/")
    parser.add_argument("--no-local-asr", action="store_true", help="Disable local mlx-whisper acoustic ASR")
    parser.add_argument("--no-proactive-diagrams", action="store_true", help="Disable unspoken proactive diagram drawing")
    parser.add_argument("--no-pen-cursor", action="store_true", help="Hide moving stylus pen-tip dot")

    args = parser.parse_args()
    settings = get_settings(
        gemini_api_key=args.gemini_key,
        sarvam_api_key=args.sarvam_key,
        output_fps=args.fps,
        output_height=args.resolution,
        enable_local_mlx_whisper=False if args.no_local_asr else None,
        enable_proactive_diagrams=False if args.no_proactive_diagrams else None,
        enable_pen_cursor=False if args.no_pen_cursor else None,
    )

    def on_progress(stage: str, pct: float, msg: str) -> None:
        print(f"[{pct:5.1f}%] ({stage}) {msg}", flush=True)

    res = run_pipeline(
        image_path=args.image,
        audio_path=args.audio,
        output_mp4=args.output,
        settings=settings,
        run_id=args.run_id,
        progress_cb=on_progress,
    )

    r = res.report
    print("\n=== VERIFICATION REPORT ===")
    print(f"Overall Accuracy Score : {r.overall_score * 100:.1f}% (All Gates Passed: {r.passed_all_gates})")
    print(f"1. Listening Gate      : {r.listening_check.score * 100:.1f}% (attempts={r.listening_check.attempt})")
    print(f"2. SymPy & Plan Gate   : {r.plan_check.score * 100:.1f}% (attempts={r.plan_check.attempt})")
    print(f"3. Blind Readback Gate : {r.readback_check.score * 100:.1f}% (attempts={r.readback_check.attempt})")
    print(f"4. Acoustic Sync Gate  : {r.sync_check.score * 100:.1f}% (max_drift={r.timing_diagnostics.get('max_drift_ms', 0)} ms)")
    print(f"Autocorrections Applied: {len(r.autocorrections)}")
    print(f"Proactive Diagrams     : {r.proactive_diagrams_added}")
    print(f"Final Video Saved To   : {res.output_mp4}")


if __name__ == "__main__":
    main()
