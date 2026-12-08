"""Startup-Grade FastAPI Web Studio backend."""

from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from annotator.config import OutputHeight, get_settings
from annotator.pipeline import run_pipeline


app = FastAPI(title="Automated Annotation Studio", version="0.1.0")
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

JOBS: dict[str, dict[str, Any]] = {}


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict:
    s = get_settings()
    return {
        "ok": True,
        "has_gemini_key": bool(s.gemini_api_key),
        "has_sarvam_key": bool(s.sarvam_api_key),
        "pro_model": s.gemini_pro_model,
        "flash_model": s.gemini_flash_model,
        "output_height": s.output_height,
    }


@app.post("/api/jobs")
async def create_job(
    slide: UploadFile = File(...),
    audio: UploadFile = File(...),
    enable_proactive_diagrams: bool = Form(True),
    enable_pen_cursor: bool = Form(True),
    output_height: OutputHeight | None = Form(None),
) -> dict:
    job_id = uuid.uuid4().hex[:10]
    settings = get_settings(
        enable_proactive_diagrams=enable_proactive_diagrams,
        enable_pen_cursor=enable_pen_cursor,
        output_height=output_height,
    )
    if not settings.has_generation_provider:
        raise HTTPException(status_code=400, detail="Add GEMINI_API_KEY or NVIDIA_API_KEY to the server .env.")

    run_dir = settings.runs_dir / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    slide_ext = Path(slide.filename or "slide.jpg").suffix or ".jpg"
    audio_ext = Path(audio.filename or "audio.mpeg").suffix or ".mpeg"
    slide_path = run_dir / f"upload_slide{slide_ext}"
    audio_path = run_dir / f"upload_audio{audio_ext}"
    slide_path.write_bytes(await slide.read())
    audio_path.write_bytes(await audio.read())

    JOBS[job_id] = {
        "job_id": job_id,
        "status": "running",
        "stage": "queued",
        "percent": 0.0,
        "message": "Job queued...",
        "error": None,
        "run_dir": str(run_dir),
    }

    def worker() -> None:
        def cb(stage: str, pct: float, msg: str) -> None:
            JOBS[job_id]["stage"] = stage
            JOBS[job_id]["percent"] = round(pct, 1)
            JOBS[job_id]["message"] = msg

        try:
            res = run_pipeline(
                image_path=slide_path,
                audio_path=audio_path,
                output_mp4=run_dir / "annotated_output.mp4",
                settings=settings,
                run_id=job_id,
                progress_cb=cb,
            )
            JOBS[job_id].update(
                {
                    "status": "completed",
                    "stage": "done",
                    "percent": 100.0,
                    "message": "Video generated and verified!",
                    "video_url": f"/api/jobs/{job_id}/video",
                    "report": res.report.model_dump(),
                    "brain": res.brain.model_dump(),
                    "transcript": res.transcript.model_dump(),
                    "plan": res.plan.model_dump(),
                    "snapshots": [
                        f"/api/jobs/{job_id}/file/{p.name}"
                        for p in sorted(run_dir.glob("readback_att*_*.png"))[-4:]
                    ],
                }
            )
        except Exception as exc:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["error"] = str(exc)
            JOBS[job_id]["message"] = f"Error: {exc}"

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return JOBS[job_id]


@app.get("/api/jobs/{job_id}/video")
def get_video(job_id: str) -> FileResponse:
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    mp4 = Path(JOBS[job_id]["run_dir"]) / "annotated_output.mp4"
    if not mp4.exists():
        raise HTTPException(status_code=404, detail="Video not ready")
    return FileResponse(path=str(mp4), media_type="video/mp4", filename=f"annotated_{job_id}.mp4")


@app.get("/api/jobs/{job_id}/file/{filename}")
def get_run_file(job_id: str, filename: str) -> FileResponse:
    if job_id not in JOBS or "/" in filename or ".." in filename:
        raise HTTPException(status_code=404, detail="Invalid file")
    fp = Path(JOBS[job_id]["run_dir"]) / filename
    if not fp.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path=str(fp))


def run_server() -> None:
    uvicorn.run("annotator.web:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    run_server()
