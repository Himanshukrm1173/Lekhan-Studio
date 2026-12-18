"""Stage 1B + AI Checker 1: Multimodal Audio Listener & Dual-Ear Consensus Gate."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import subprocess
from pathlib import Path
from typing import Optional

import httpx
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

from annotator.asr import slice_audio_window
from annotator.checkers.coverage import assess_acoustic_coverage, transcript_for_planning
from annotator.config import Settings
from annotator.llm import ProviderUnavailableError, generate_with_fallback, make_genai_client
from annotator.schema import (
    CheckerResult,
    PauseInterval,
    SlideLayout,
    TranscriptSegment,
    VerifiedTranscript,
    WordToken,
)


class _GeminiTranscriptOut(BaseModel):
    language_mix: str = "hinglish"
    full_text: str
    segments: list[TranscriptSegment]
    consensus_notes: list[str] = Field(default_factory=list)


class _CheckerAuditOut(BaseModel):
    listening_score: float = Field(ge=0.0, le=1.0)
    flagged_segment_ids: list[int] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


class _RelistenPatchOut(BaseModel):
    segment_id: int
    repaired_text: str
    confidence: float = Field(ge=0.0, le=1.0)
    note: str = ""
    clip_start: float | None = None
    clip_end: float | None = None


def _patch_in_target(patch: _RelistenPatchOut, expected_id: int, clip_lo: float, clip_hi: float) -> bool:
    # Evidence in the surrounding context must never repair a different cue.
    return (patch.segment_id == expected_id and bool(patch.repaired_text.strip())
            and patch.clip_start is not None and patch.clip_end is not None
            and clip_lo <= patch.clip_start < patch.clip_end <= clip_hi)


def _format_words_compact(words: list[WordToken], max_words: int = 600) -> str:
    lines = []
    for w in words[:max_words]:
        lines.append(f"[{w.id}] {w.text} ({w.start:.2f}-{w.end:.2f}s)")
    return "\n".join(lines)


def _format_slide_ocr(layout: SlideLayout) -> str:
    return "\n".join(f"- ({el.role}) {el.text}" for el in layout.elements)


def _upload_or_bytes(client: genai.Client | None, audio_path: Path, mime_type: str = "audio/wav"):
    data = audio_path.read_bytes()
    if len(data) <= 15 * 1024 * 1024:
        return types.Part.from_bytes(data=data, mime_type=mime_type)
    if client is None:
        raise ValueError("Audio is too large for NVIDIA-only processing. Use a shorter clip or configure Gemini.")
    return client.files.upload(file=str(audio_path))


def _make_compact_mp3(master_wav: Path, work_dir: Path) -> Path:
    """Transcode master_wav to a compact ~64kbps mono MP3 (~24x smaller) for fast Gemini API upload."""
    mp3_path = work_dir / "gemini_audio.mp3"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(master_wav),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "64k",
            str(mp3_path),
        ],
        check=True,
        capture_output=True,
    )
    return mp3_path


def _image_part(image_path: Path) -> types.Part:
    suffix = image_path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    return types.Part.from_bytes(data=image_path.read_bytes(), mime_type=mime)


def listen_and_verify(
    master_wav: Path,
    image_path: Path,
    layout: SlideLayout,
    acoustic_ear: dict,
    duration_sec: float,
    work_dir: Path,
    settings: Settings,
) -> tuple[VerifiedTranscript, CheckerResult]:
    """Retain measured speech if the independent listener or its audit is unavailable."""
    try:
        return _listen_with_provider(
            master_wav, image_path, layout, acoustic_ear, duration_sec, work_dir, settings,
        )
    except (errors.APIError, httpx.HTTPError, ProviderUnavailableError, ValueError) as exc:
        # Ignore estimated tokens and invalid intervals. Never invent word times or
        # expose raw provider messages in the downloadable transcript or report.
        measured = [
            w for w in acoustic_ear.get("words", [])
            if w.source in {"sarvam", "mlx_whisper"} and w.text.strip()
            and 0 <= w.start < w.end <= duration_sec + 0.15 and w.start < duration_sec
        ]
        if not measured:
            raise
        issue = (
            f"Independent listening was unavailable ({type(exc).__name__}). "
            "Used measured speech only. Review the wording and timing."
        )
        raw = VerifiedTranscript(
            full_text="", duration_sec=duration_sec, words=measured,
            pauses=acoustic_ear.get("pauses", []), consensus_notes=[issue],
        )
        transcript, _, eligible = transcript_for_planning(raw)
        if not transcript.segments:
            raise
        return transcript, CheckerResult(
            checker_name="AI Checker 1 — Dual-Ear Listening Gate",
            score=0.0, passed=False, issues=[issue],
            details={"rebuilt_from_acoustic": True, "word_count": eligible,
                     "segment_count": len(transcript.segments), "independent_audio_verified": False},
        )


def _listen_with_provider(
    master_wav: Path,
    image_path: Path,
    layout: SlideLayout,
    acoustic_ear: dict,
    duration_sec: float,
    work_dir: Path,
    settings: Settings,
) -> tuple[VerifiedTranscript, CheckerResult]:
    """Run Ear B (Gemini 2.5 Pro raw audio + slide OCR) and AI Checker 1 (up to 3 loops)."""
    words: list[WordToken] = acoustic_ear.get("words", [])
    pauses: list[PauseInterval] = acoustic_ear.get("pauses", [])
    primary_asr = acoustic_ear.get("primary_text", "")
    secondary_asr = acoustic_ear.get("secondary_text", "")
    ear_notes: list[str] = list(acoustic_ear.get("notes", []))

    if not settings.has_generation_provider:
        raise ValueError("Add GEMINI_API_KEY or NVIDIA_API_KEY to the local .env.")

    client = make_genai_client(settings.gemini_api_key, timeout_ms=35000)
    compact_mp3 = _make_compact_mp3(master_wav, work_dir)
    audio_part = _upload_or_bytes(client, compact_mp3, "audio/mp3")
    img_part = _image_part(image_path)
    ocr_summary = _format_slide_ocr(layout)
    word_index_text = _format_words_compact(words) if words else "(No acoustic words available)"

    # Ear B: Multimodal Hinglish + Math Grounded Listener
    ear_b_prompt = f"""You are an expert STEM teacher transcription specialist fluent in English, Hindi, Hinglish, and Indian English accents.
You are given:
1. The raw audio of a teacher solving a question (duration: {duration_sec:.2f}s).
2. The static slide image + extracted slide text below.
3. Numbered acoustic word tokens from Ear A (which may mishear Hinglish words or math homophones like "60 square" instead of "6t^2", or "for" instead of "4").

SLIDE OCR CONTENT:
{ocr_summary}

EAR A RAW TRANSCRIPT:
{primary_asr}

{f"EAR A SECONDARY TRANSCRIPT: {secondary_asr}" if secondary_asr else ""}

NUMBERED ACOUSTIC WORD TIMELINE [id] word (start-end):
{word_index_text}

INSTRUCTIONS:
- Listen directly to the RAW AUDIO (or refine Ear A's numbered word timeline) while reading the slide image.
- Split `segments` into FINE-GRAINED MICRO-CLAUSES of **2 to 5 seconds each** (NEVER 15-25 second paragraphs!). Every individual spoken algebraic term, formula, substitution, transposition, cancellation ("cancel ho jayega"), or conclusion MUST be its own TranscriptSegment.
- Produce exact chronological TranscriptSegment items covering the ENTIRE audio from 0s to {duration_sec:.2f}s.
- Use the `draw_diagram` intent only when the teacher introduces or draws a new visual needed for the explanation. Use the relevant speech intent for passing references or explanations of a figure already on the slide.
- Resolve Hinglish math phrasing faithfully (keep natural Hinglish/English readable, e.g. write mathematical expressions clearly like "6t^2 - t^3", "(4 - 1)^2", "ds/dt", "under root 25").
- Do NOT "fix" a genuine mathematical slip-of-tongue made by the teacher in this transcript — transcribe literally what the teacher ACTUALLY SPOKE here (the separate STEM Brain checks correctness without changing the narration). Only fix Ear A's *ASR mishearings* vs what the teacher truly uttered.
- For EVERY segment, you MUST set `word_start_id` and `word_end_id` pointing to the matching Ear A token IDs from the numbered list above, and set start/end seconds strictly matching those word boundaries.
"""

    use_audio_in_gemini = True
    try:
        ear_b_resp = generate_with_fallback(
            client,
            settings.gemini_flash_model,
            contents=[audio_part, img_part, ear_b_prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_GeminiTranscriptOut,
                temperature=0.0,
            ),
        )
    except Exception as exc:
        if not primary_asr:
            raise
        use_audio_in_gemini = False
        ear_notes.append(f"Audio fallback to Ear A + Slide Vision grounding ({type(exc).__name__}).")
        ear_b_resp = generate_with_fallback(
            client,
            settings.gemini_flash_model,
            contents=[img_part, ear_b_prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_GeminiTranscriptOut,
                temperature=0.0,
            ),
        )
    parsed = _GeminiTranscriptOut.model_validate_json(ear_b_resp.text)

    # Re-snap segment start/end to Ear A word boundaries when valid & enforce micro-clauses (<= 4.5s)
    words_by_id = {w.id: w for w in words}
    snapped_segments: list[TranscriptSegment] = []
    for i, seg in enumerate(parsed.segments):
        s_t, e_t = seg.start, seg.end
        if seg.word_start_id in words_by_id and seg.word_end_id in words_by_id:
            ws = words_by_id[seg.word_start_id]
            we = words_by_id[seg.word_end_id]
            if we.end >= ws.start:
                s_t, e_t = ws.start, we.end
        snapped_segments.append(
            seg.model_copy(
                update={
                    "id": i,
                    "start": round(max(0.0, s_t), 3),
                    "end": round(min(duration_sec, max(s_t + 0.05, e_t)), 3),
                }
            )
        )

    # Sub-split any overly long segment (> 4.5s) into 2-4s micro-clauses aligned to word boundaries
    segments: list[TranscriptSegment] = []
    for seg in snapped_segments:
        span = seg.end - seg.start
        if span <= 4.5 or not words:
            segments.append(seg.model_copy(update={"id": len(segments)}))
            continue
        seg_words = [
            w for w in words
            if w.id >= seg.word_start_id and w.id <= seg.word_end_id
        ]
        if len(seg_words) < 6:
            segments.append(seg.model_copy(update={"id": len(segments)}))
            continue
        # Partition seg_words into chunks of ~3.0 seconds
        text_tokens = seg.text.split()
        num_chunks = max(2, min(len(seg_words) // 3, int(round(span / 3.0))))
        w_per_chunk = max(1, len(seg_words) // num_chunks)
        t_per_chunk = max(1, len(text_tokens) // num_chunks)
        for c_idx in range(num_chunks):
            w_sub = seg_words[c_idx * w_per_chunk : (len(seg_words) if c_idx == num_chunks - 1 else (c_idx + 1) * w_per_chunk)]
            t_sub = text_tokens[c_idx * t_per_chunk : (len(text_tokens) if c_idx == num_chunks - 1 else (c_idx + 1) * t_per_chunk)]
            if not w_sub:
                continue
            sub_txt = " ".join(t_sub).strip() or " ".join(w.text for w in w_sub)
            segments.append(
                seg.model_copy(
                    update={
                        "id": len(segments),
                        "text": sub_txt,
                        "start": round(w_sub[0].start, 3),
                        "end": round(max(w_sub[0].start + 0.1, w_sub[-1].end), 3),
                        "word_start_id": w_sub[0].id,
                        "word_end_id": w_sub[-1].id,
                    }
                )
            )

    best_transcript = VerifiedTranscript(
        full_text=parsed.full_text,
        language_mix=parsed.language_mix if parsed.language_mix in {"english", "hinglish", "hindi", "indian_english"} else "hinglish",
        duration_sec=duration_sec,
        segments=segments,
        words=words,
        pauses=pauses,
        listening_score=0.0,
        consensus_notes=ear_notes + parsed.consensus_notes,
        attempts=1,
    )

    covered, eligible = assess_acoustic_coverage(best_transcript)
    initial_coverage = {"initial_words_covered": covered, "initial_words_eligible": eligible}
    if not eligible:
        return best_transcript, CheckerResult(
            checker_name="AI Checker 1 — Dual-Ear Listening Gate",
            score=0.0, passed=False,
            issues=["No measured word timeline was available for an independent audit."],
            details=initial_coverage,
        )
    rebuilt_from_acoustic = covered / eligible < 0.85
    if rebuilt_from_acoustic:
        # Ear B's timings were unusable. Audit the measured acoustic clauses
        # against the actual audio instead of passing them by construction or
        # asking a repair model to invent timing for the old clauses.
        best_transcript, _, _ = transcript_for_planning(best_transcript)

    candidate = best_transcript
    # Keep the audit attached to the exact, immutable candidate it scored.
    best_score = -1.0
    repairs_applied: list[str] = []
    best_issues: list[str] = []
    best_accepted = False

    for attempt in range(1, settings.max_checker_retries + 1):
        seg_dump = "\n".join(
            f"Seg {s.id} [{s.start:.2f}-{s.end:.2f}s] (conf={s.confidence:.2f}): {s.text} | raw_asr: {s.raw_asr_text}"
            for s in candidate.segments
        )
        audit_prompt = f"""You are AI Checker 1 (Listening Accuracy Auditor).
Compare the raw audio, slide image, Ear A ASR, and the candidate transcript segments.
Check EVERY number, math variable, + / - sign, Hinglish phrase, and MCQ option letter.
Identify any segment where the candidate transcript might have misheard the audio or drifted from what was actually spoken.

SLIDE OCR:
{ocr_summary}

MEASURED ACOUSTIC WORD TIMELINE:
{word_index_text}

CANDIDATE SEGMENTS:
{seg_dump}

Score listening_score (0.0 to 1.0) strictly: only >= 0.95 if EVERY equation, digit, sign, and Hinglish/English phrase is faithful to the audio.
List any questionable segment IDs in flagged_segment_ids."""

        audit_contents = [audio_part, img_part, audit_prompt] if use_audio_in_gemini else [img_part, audit_prompt]
        audit_resp = generate_with_fallback(
            client,
            settings.gemini_flash_model,
            contents=audit_contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_CheckerAuditOut,
                temperature=0.0,
            ),
        )
        audit = _CheckerAuditOut.model_validate_json(audit_resp.text)
        score = float(audit.listening_score)
        candidate_covered, candidate_eligible = assess_acoustic_coverage(candidate)
        accepted = (use_audio_in_gemini and score >= settings.min_checker_score
                    and not audit.flagged_segment_ids and not audit.issues
                    and bool(candidate_eligible) and candidate_covered / candidate_eligible >= 0.85)
        if accepted or score > best_score:
            best_score = score
            best_accepted = accepted
            best_issues = list(audit.issues)
            if not use_audio_in_gemini:
                best_issues.append("Text/slide fallback is not independent audio evidence.")
            if audit.flagged_segment_ids:
                best_issues.append(f"Flagged segment IDs: {audit.flagged_segment_ids}")
            best_transcript = candidate.model_copy(
                update={"listening_score": score, "attempts": attempt}
            )

        if accepted:
            break

        if attempt == settings.max_checker_retries or not audit.flagged_segment_ids:
            break

        # Parallel Zoomed Re-Listen on flagged segments only (crop [t-1.5s, t+1.5s])
        repaired_segments = list(candidate.segments)
        target_seg_ids = [sid for sid in audit.flagged_segment_ids[:4] if 0 <= sid < len(repaired_segments)]

        def _relisten_one(seg_id: int) -> tuple[int, _RelistenPatchOut]:
            seg = repaired_segments[seg_id]
            clip_path = work_dir / f"relisten_seg_{seg_id}_att_{attempt}.wav"
            slice_audio_window(master_wav, seg.start, seg.end, clip_path, pad_sec=1.5, total_duration=duration_sec)
            clip_part = _upload_or_bytes(client, clip_path, "audio/wav")

            origin = max(0.0, seg.start - 1.5)
            clip_lo, clip_hi = seg.start - origin, seg.end - origin
            patch_prompt = f"""Blind re-listen, segment ID {seg_id}.
Audio time zero is the start of this supplied clip. Transcribe ONLY what is actually heard
between clip-relative seconds {clip_lo:.3f} and {clip_hi:.3f}. The rest is context only.
Return clip_start and clip_end (seconds relative to this clip) covering the exact returned spoken words.
Do not infer omitted signs or terms from context. If unclear, report it without proposing a repair."""
            patch_resp = generate_with_fallback(
                client,
                settings.gemini_pro_model,
                contents=[clip_part, patch_prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=_RelistenPatchOut,
                    temperature=0.0,
                ),
            )
            return seg_id, _RelistenPatchOut.model_validate_json(patch_resp.text)

        if target_seg_ids:
            with ThreadPoolExecutor(max_workers=min(4, len(target_seg_ids))) as pool:
                for seg_id, patch in pool.map(_relisten_one, target_seg_ids):
                    seg = repaired_segments[seg_id]
                    origin = max(0.0, seg.start - 1.5)
                    if not _patch_in_target(patch, seg_id, seg.start - origin, seg.end - origin):
                        repairs_applied.append(f"Seg {seg_id}: skipped repair without in-window audio evidence.")
                        continue
                    repaired_segments[seg_id] = seg.model_copy(
                        update={
                            "text": patch.repaired_text,
                            "confidence": patch.confidence,
                            "was_relistened": True,
                            "discrepancy_note": patch.note,
                        }
                    )
                    repairs_applied.append(f"Attempt {attempt} re-listened Seg {seg_id}: {patch.note or patch.repaired_text}")

        candidate_full = " ".join(s.text for s in repaired_segments)
        candidate = candidate.model_copy(
            update={
                "segments": repaired_segments,
                "full_text": candidate_full,
                "attempts": attempt + 1,
            }
        )

    checker_result = CheckerResult(
        checker_name="AI Checker 1 — Dual-Ear Listening Gate",
        attempt=best_transcript.attempts,
        score=round(best_transcript.listening_score, 4),
        passed=best_accepted,
        issues=best_issues,
        repairs_applied=repairs_applied,
        details={
            "language_mix": best_transcript.language_mix,
            "word_count": len(words),
            "pause_count": len(pauses),
            "segment_count": len(best_transcript.segments),
            **initial_coverage,
            "rebuilt_from_acoustic": rebuilt_from_acoustic,
        },
    )
    return best_transcript, checker_result
