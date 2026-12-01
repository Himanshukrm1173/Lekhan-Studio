"""Stage 1: Master audio normalization, RMS pause detection, and Dual-Ear Acoustic ASR."""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path
from typing import Optional

import numpy as np

from annotator.config import Settings
from annotator.schema import PauseInterval, WordToken


def probe_duration(media_path: Path) -> float:
    """Return media duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        str(media_path),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    data = json.loads(res.stdout)
    return float(data["format"]["duration"])


def normalize_audio(input_audio: Path, work_dir: Path) -> tuple[Path, Path, float]:
    """Decode any audio/video audio stream once to zero-offset WAVs.

    Returns:
        (master_sync_wav_48k, asr_wav_16k, duration_sec)
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    master_wav = work_dir / "master_sync.wav"
    asr_wav = work_dir / "asr_16k.wav"

    # Single-pass dual-output FFmpeg decode: strip MP3 delay once & emit both 48kHz master + 16kHz ASR WAV
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_audio),
            "-vn",
            "-af",
            "asetpts=PTS-STARTPTS",
            "-ac",
            "2",
            "-ar",
            "48000",
            "-c:a",
            "pcm_s16le",
            str(master_wav),
            "-vn",
            "-af",
            "asetpts=PTS-STARTPTS",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(asr_wav),
        ],
        check=True,
        capture_output=True,
    )

    duration = probe_duration(master_wav)
    return master_wav, asr_wav, duration


def slice_audio_window(
    master_wav: Path,
    start_sec: float,
    end_sec: float,
    out_wav: Path,
    pad_sec: float = 1.5,
    total_duration: Optional[float] = None,
) -> Path:
    """Extract a padded sub-clip from master_wav for Checker 1 zoomed re-listening."""
    s = max(0.0, start_sec - pad_sec)
    e = end_sec + pad_sec
    if total_duration is not None:
        e = min(total_duration, e)
    dur = max(0.2, e - s)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{s:.3f}",
            "-t",
            f"{dur:.3f}",
            "-i",
            str(master_wav),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        check=True,
        capture_output=True,
    )
    return out_wav


def detect_pauses(asr_wav_16k: Path, min_pause_sec: float = 0.35) -> list[PauseInterval]:
    """Detect natural speech pause windows from 16kHz mono PCM WAV via adaptive RMS VAD."""
    with wave.open(str(asr_wav_16k), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if len(samples) == 0:
        return []

    win = max(1, int(0.025 * sr))
    n_wins = len(samples) // win
    if n_wins == 0:
        return []
    frames = samples[: n_wins * win].reshape(n_wins, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)

    noise_floor = float(np.percentile(rms, 15))
    speech_peak = float(np.percentile(rms, 90))
    thresh = max(noise_floor * 2.2, speech_peak * 0.08, 0.008)
    is_silent = rms < thresh

    pauses: list[PauseInterval] = []
    in_pause = False
    p_start = 0
    dt = win / float(sr)
    for i, silent in enumerate(is_silent):
        if silent and not in_pause:
            in_pause = True
            p_start = i
        elif not silent and in_pause:
            in_pause = False
            dur = (i - p_start) * dt
            if dur >= min_pause_sec:
                pauses.append(
                    PauseInterval(
                        start=round(p_start * dt, 3),
                        end=round(i * dt, 3),
                        duration=round(dur, 3),
                    )
                )
    if in_pause:
        dur = (n_wins - p_start) * dt
        if dur >= min_pause_sec:
            pauses.append(
                PauseInterval(
                    start=round(p_start * dt, 3),
                    end=round(n_wins * dt, 3),
                    duration=round(dur, 3),
                )
            )
    return pauses


def run_mlx_whisper_asr(asr_wav_16k: Path, model_name: str) -> tuple[str, list[WordToken]]:
    """Run promptless stable-ts[mlx] for drift-free acoustic word timestamps on Apple Silicon."""
    import stable_whisper

    # Load MLX Whisper via stable-ts; fallback to mlx_whisper or standard whisper if needed
    model = None
    try:
        model = stable_whisper.load_mlx_whisper(model_name)
    except Exception:
        # Fallback if model string is an HF repo not mapped by alias or older stable-ts wrapper
        try:
            model = stable_whisper.load_mlx_whisper("large-v3-turbo")
        except Exception:
            model = stable_whisper.load_model("small")

    # Audit #1 fix: NO initial_prompt (avoids t=0 word bunching), condition_on_previous_text=False, VAD on
    try:
        result = model.transcribe(
            str(asr_wav_16k),
            word_timestamps=True,
            condition_on_previous_text=False,
            vad=True,
        )
    except TypeError:
        result = model.transcribe(str(asr_wav_16k), word_timestamps=True)

    try:
        result.adjust_by_silence(str(asr_wav_16k))
    except Exception:
        pass

    words: list[WordToken] = []
    idx = 0
    for seg in getattr(result, "segments", []):
        for w in getattr(seg, "words", []):
            txt = (getattr(w, "word", "") or getattr(w, "text", "")).strip()
            if not txt:
                continue
            start = max(0.0, float(getattr(w, "start", 0.0)))
            end = max(start + 0.03, float(getattr(w, "end", start + 0.1)))
            prob = float(getattr(w, "probability", 0.9) or 0.9)
            words.append(
                WordToken(
                    id=idx,
                    text=txt,
                    start=round(start, 3),
                    end=round(end, 3),
                    confidence=min(1.0, max(0.0, prob)),
                    source="mlx_whisper",
                )
            )
            idx += 1

    full_text = getattr(result, "text", "").strip()
    if not full_text:
        full_text = " ".join(w.text for w in words)
    return full_text, words


def _sarvam_transcribe_chunk(chunk_wav: Path, api_key: str) -> tuple[str, list[dict]]:
    from sarvamai import SarvamAI

    client = SarvamAI(api_subscription_key=api_key)
    with open(chunk_wav, "rb") as f:
        response = client.speech_to_text.transcribe(
            file=f,
            model="saaras:v4",
            language_code="hi-IN",
            mode="codemix",
            with_timestamps=True,
        )

    transcript = str(getattr(response, "transcript", "") or "").strip()
    raw_words: list[dict] = []
    # Support both `words` attribute and `timestamps` dict returned by different SDK versions
    words_attr = getattr(response, "words", None)
    if words_attr:
        for item in words_attr:
            txt = str(getattr(item, "text", "") or getattr(item, "word", "") or "").strip()
            if txt:
                raw_words.append(
                    {
                        "text": txt,
                        "start": float(getattr(item, "start", 0.0) or 0.0),
                        "end": float(getattr(item, "end", 0.0) or 0.0),
                    }
                )
    else:
        ts = getattr(response, "timestamps", None)
        if isinstance(ts, dict):
            w_list = ts.get("words") or []
            s_list = ts.get("start_time_seconds") or []
            e_list = ts.get("end_time_seconds") or []
            for txt, st, en in zip(w_list, s_list, e_list):
                t_str = str(txt).strip()
                if t_str:
                    raw_words.append({"text": t_str, "start": float(st), "end": float(en)})
        elif ts is not None:
            w_list = getattr(ts, "words", None) or []
            s_list = getattr(ts, "start_time_seconds", None) or []
            e_list = getattr(ts, "end_time_seconds", None) or []
            for txt, st, en in zip(w_list, s_list, e_list):
                t_str = str(txt).strip()
                if t_str:
                    raw_words.append({"text": t_str, "start": float(st), "end": float(en)})
    return transcript, raw_words


def _subdivide_chunk_by_energy(
    asr_wav_16k: Path,
    c_start: float,
    c_end: float,
    text: str,
) -> list[dict]:
    """Subdivide a chunk transcript into word-level tokens aligned to active RMS speech frames."""
    tokens = [t.strip() for t in text.split() if t.strip()]
    if not tokens:
        return []

    try:
        with wave.open(str(asr_wav_16k), "rb") as wf:
            sr = wf.getframerate()
            total_frames = wf.getnframes()
            s_frame = max(0, int(c_start * sr))
            e_frame = min(total_frames, int(c_end * sr))
            wf.setpos(s_frame)
            raw = wf.readframes(max(1, e_frame - s_frame))
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        samples = np.array([], dtype=np.float32)
        sr = 16000

    dur = max(0.2, c_end - c_start)
    win = max(1, int(0.025 * sr))
    n_wins = len(samples) // win

    if n_wins < len(tokens):
        weights = [max(2, len(t)) for t in tokens]
        tot_w = float(sum(weights))
        out = []
        acc = 0.0
        for tok, w in zip(tokens, weights):
            dt = dur * (w / tot_w)
            out.append({"text": tok, "start": acc, "end": acc + dt})
            acc += dt
        return out

    frames = samples[: n_wins * win].reshape(n_wins, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    noise = float(np.percentile(rms, 15))
    peak = float(np.percentile(rms, 90))
    thresh = max(noise * 1.9, peak * 0.06, 0.005)
    active_times = [i * (win / float(sr)) for i, r in enumerate(rms) if r >= thresh]
    if len(active_times) < len(tokens):
        active_times = [i * (win / float(sr)) for i in range(n_wins)]

    weights = [max(2, len(t)) for t in tokens]
    tot_w = float(sum(weights))
    n_act = len(active_times)
    out = []
    acc_w = 0.0
    for tok, w in zip(tokens, weights):
        i1 = min(n_act - 1, int((acc_w / tot_w) * n_act))
        acc_w += w
        i2 = min(n_act - 1, max(i1, int((acc_w / tot_w) * n_act)))
        st = active_times[i1]
        en = max(st + 0.05, active_times[i2] + (win / float(sr)))
        out.append({"text": tok, "start": st, "end": en})
    return out


def run_sarvam_asr(
    asr_wav_16k: Path,
    api_key: str,
    pauses: Optional[list[PauseInterval]] = None,
) -> tuple[str, list[WordToken]]:
    """Run Sarvam AI Saaras v4 in <=25s pause-aligned chunks and stitch word timestamps."""
    total_dur = probe_duration(asr_wav_16k)
    pauses = pauses or []

    # Build <= 25s chunk boundaries, preferring midpoints of VAD pauses so words aren't split
    boundaries: list[tuple[float, float]] = []
    cur = 0.0
    while cur < total_dur - 0.05:
        target = min(total_dur, cur + 24.0)
        if target < total_dur - 0.5 and pauses:
            best_p = None
            for p in pauses:
                mid = (p.start + p.end) * 0.5
                if cur + 8.0 <= mid <= cur + 27.0:
                    best_p = mid
            if best_p is not None:
                target = best_p
        boundaries.append((cur, target))
        cur = target

    all_texts: list[str] = []
    words: list[WordToken] = []
    idx = 0
    chunk_dir = asr_wav_16k.parent / "_sarvam_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    def _process_chunk(item: tuple[int, tuple[float, float]]) -> tuple[int, float, float, str, list[dict]]:
        c_i, (c_start, c_end) = item
        if len(boundaries) == 1:
            chunk_path = asr_wav_16k
        else:
            chunk_path = chunk_dir / f"chunk_{c_i}.wav"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    f"{c_start:.3f}",
                    "-t",
                    f"{max(0.2, c_end - c_start):.3f}",
                    "-i",
                    str(asr_wav_16k),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    str(chunk_path),
                ],
                check=True,
                capture_output=True,
            )
        c_txt, c_words = _sarvam_transcribe_chunk(chunk_path, api_key)
        return c_i, c_start, c_end, c_txt, c_words

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(4, max(1, len(boundaries)))) as pool:
        chunk_results = list(pool.map(_process_chunk, enumerate(boundaries)))

    for _, c_start, c_end, c_txt, c_words in sorted(chunk_results, key=lambda x: x[0]):
        if c_txt:
            all_texts.append(c_txt)
        # Subdivide coarse chunk-level outputs into real speech-energy word tokens
        txt_word_count = len(c_txt.split()) if c_txt else 0
        if (not c_words or (txt_word_count >= 5 and len(c_words) <= 2)) and c_txt:
            c_words = _subdivide_chunk_by_energy(asr_wav_16k, c_start, c_end, c_txt)

        for cw in c_words:
            st = max(0.0, c_start + cw["start"])
            en = max(st + 0.03, c_start + cw["end"])
            words.append(
                WordToken(
                    id=idx,
                    text=cw["text"],
                    start=round(st, 3),
                    end=round(en, 3),
                    confidence=0.95,
                    source="sarvam",
                )
            )
            idx += 1

    return " ".join(all_texts).strip(), words


def extract_acoustic_ear(
    asr_wav_16k: Path,
    settings: Settings,
) -> dict:
    """Run Ear A (Sarvam if key present + local stable-ts[mlx]) and return acoustic timeline."""
    primary_text = ""
    primary_words: list[WordToken] = []
    secondary_text = ""
    notes: list[str] = []

    pauses = detect_pauses(asr_wav_16k)

    if settings.sarvam_api_key:
        try:
            primary_text, primary_words = run_sarvam_asr(asr_wav_16k, settings.sarvam_api_key, pauses=pauses)
            notes.append(f"Sarvam saaras:v4 produced {len(primary_words)} word tokens.")
        except Exception as exc:
            notes.append(f"Sarvam ASR fallback triggered: {exc}")

    # Only run local MLX Whisper if Sarvam did not produce a transcript (avoids slow 1.5GB model load!)
    if not primary_words and settings.enable_local_mlx_whisper:
        try:
            mlx_text, mlx_words = run_mlx_whisper_asr(asr_wav_16k, settings.whisper_mlx_model)
            notes.append(f"Local stable-ts[mlx] produced {len(mlx_words)} word tokens.")
            primary_text, primary_words = mlx_text, mlx_words
        except Exception as exc:
            notes.append(f"Local MLX Whisper error: {exc}")

    return {
        "primary_text": primary_text,
        "secondary_text": secondary_text,
        "words": primary_words,
        "pauses": pauses,
        "notes": notes,
    }
