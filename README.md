# Lekhan Studio
https://lekhan-studio.streamlit.app/

Automated educational whiteboard annotation pipeline that converts any **static question slide image** and **teacher audio narration** (English, Hindi, Hinglish, and Indian English accents) into a synced, natural stylus-annotated **`.mp4` video**.

## Key Capabilities
- **Dual-Ear Hinglish ASR + AI Checker 1**: Combines zero-offset 48 kHz master audio normalization, local Apple Silicon `stable-ts[mlx]` (`large-v3-turbo`, VAD) / optional Sarvam AI `saaras:v4`, and **Gemini 2.5 Pro** listening directly to audio + slide OCR with zoomed audio-slice re-listening.
- **Stage 2.5 STEM Domain Intelligence ("Brain")**: Independently solves the slide question using **`SymPy` + `SciPy` + Gemini 2.5 Pro** (+ conditional Google Search grounding), verifies `+`/`−` signs, autocorrects teacher slips-of-tongue, and synthesizes **proactive diagrams** even when omitted in audio.
- **AI Checker 2 (`SymPy` & Plan Coverage Gate)**: Audits step order, mathematical sign equivalence, and spoken-to-written fidelity (up to 3 loops).
- **Smooth Bezier Handwriting, 2D Math & Rough-Skia Diagrams**: Catmull-Rom smoothed single-line stylus strokes (`\frac`, `\sqrt`, `^`, `_`, `\boxed`, Greek/math symbols, `fontTools` Devanagari fallback) + 28 Rough.js-style diagram/chart primitives (`axes`, `plot_curve`, `triangle`, `incline`, `bar_chart`, etc.).
- **AI Checker 3 (Blind Stylus Vision Readback) & AI Checker 4 (Acoustic Sync)**: Renders progressive snapshots (`25%`, `50%`, `75%`, `100%`), reads back stylus pixels blind to confirm legibility & zero collisions, and locks stroke timing to acoustic words ($\le 150\text{ms}$ drift).
- **Fast M2 Video Rendering**: Incremental `skia-python` surface caching piped raw RGBA to `ffmpeg` (`h264_videotoolbox -q:v 62` / `libx264`).

## Quickstart

1. Copy `.env.example` to `.env` and add your `GEMINI_API_KEY` (and optional `SARVAM_API_KEY`):
   ```bash
   cp .env.example .env
   ```

2. Run via CLI:
   ```bash
   .venv/bin/annotate --image slide.jpg --audio narration.mpeg --output out.mp4 --resolution 720
   ```

   Choose 720p for faster rendering or 1080p for more detail. The default is 720p. Both Studio interfaces offer the same resolution choices.

3. Or launch the Streamlit Studio (Pure Python Interface):
   ```bash
   .venv/bin/annotate-streamlit
   # or: .venv/bin/streamlit run src/annotator/streamlit_app.py
   # Opens http://localhost:8501
   ```

4. Or launch the FastAPI Web Studio UI:
   ```bash
   .venv/bin/annotate-web
   # Opens http://127.0.0.1:8000
   ```

5. Run tests:
   ```bash
   .venv/bin/pytest -v
   ```
