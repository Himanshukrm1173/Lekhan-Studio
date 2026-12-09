"""AI Checker 4: Acoustic word-to-ink timing and advisory pacing."""

from __future__ import annotations

from annotator.config import Settings
from annotator.ink.solver import ResolvedScene, _distribute_event_timing
from annotator.schema import AnnotationPlan, CheckerResult, VerifiedTranscript


def verify_and_align_sync(
    plan: AnnotationPlan,
    scene: ResolvedScene,
    transcript: VerifiedTranscript,
    settings: Settings,
) -> tuple[AnnotationPlan, ResolvedScene, CheckerResult]:
    """Audit event timing against measured word anchors and report static narration."""
    words_by_id = {w.id: w for w in transcript.words if w.source != "interpolated" and w.end > w.start}
    drifts_ms: list[float] = []
    issues: list[str] = []
    repairs: list[str] = []

    strokes_by_event: dict[str, list] = {}
    for st in scene.strokes:
        strokes_by_event.setdefault(st.event_id, []).append(st)

    events = list(plan.events)
    dur = max(transcript.duration_sec, plan.total_duration)
    non_diag_count = 0
    anchored_count = 0

    for i, ev in enumerate(events):
        if ev.action != "draw_diagram":
            non_diag_count += 1
        # Measure drift against acoustic word anchor if provided
        if ev.anchor_word_start_id is not None and ev.anchor_word_start_id in words_by_id:
            if ev.action != "draw_diagram":
                anchored_count += 1
            w_start = words_by_id[ev.anchor_word_start_id].start
            drift = abs(ev.start_time - w_start) * 1000.0
            drifts_ms.append(drift)
            if drift > settings.max_sync_drift_ms and ev.action != "draw_diagram":
                next_s = events[i + 1].start_time if i + 1 < len(events) else dur
                # A repair must preserve the order of measured events.
                prev_s = events[i - 1].start_time if i else 0.0
                if prev_s <= w_start < next_s - 0.30:
                    new_end = max(w_start + 0.40, min(ev.end_time, next_s - 0.04))
                    events[i] = ev.model_copy(
                        update={"start_time": round(w_start, 3), "end_time": round(new_end, 3)}
                    )
                    _distribute_event_timing(strokes_by_event.get(ev.id, []), w_start, new_end)
                    repairs.append(f"Snapped {ev.id} onset to acoustic word {ev.anchor_word_start_id} ({w_start:.2f}s).")
                    drifts_ms[-1] = 0.0

        # Gently absorb trailing speech pauses (up to +0.4s) for natural stroke deceleration
        ev_cur = events[i]
        next_start = events[i + 1].start_time if (i + 1 < len(events) and events[i + 1].action != "draw_diagram") else dur
        for pause in transcript.pauses:
            if abs(pause.start - ev_cur.end_time) <= 0.20 and pause.duration >= 0.35:
                extended = min(dur, next_start - 0.05, ev_cur.end_time + min(0.45, pause.duration * 0.6))
                word_end = words_by_id.get(ev_cur.anchor_word_end_id)
                word_start = words_by_id.get(ev_cur.anchor_word_start_id)
                if (ev_cur.action in {"write_math", "write_text", "side_note", "strikethrough"}
                        and word_start is not None and word_end is not None):
                    # Pauses may smooth unanchored animation, but must not make
                    # measured writing miss its separate encoded ink check.
                    extended = min(extended, max(word_end.end, word_start.start + 0.25))
                if extended > ev_cur.end_time + 0.05:
                    events[i] = ev_cur.model_copy(update={"end_time": round(extended, 3)})
                    _distribute_event_timing(strokes_by_event.get(ev_cur.id, []), ev_cur.start_time, extended)
                    repairs.append(f"Extended {ev_cur.id} smoothly into {pause.duration:.2f}s pause.")
                break

    max_drift = max(drifts_ms) if drifts_ms else 0.0
    mean_drift = sum(drifts_ms) / len(drifts_ms) if drifts_ms else 0.0
    if max_drift > settings.max_sync_drift_ms:
        issues.append(f"Max acoustic onset drift {max_drift:.1f}ms > {settings.max_sync_drift_ms:.0f}ms threshold.")

    anchor_ratio = (anchored_count / non_diag_count) if non_diag_count > 0 else 1.0
    if len(transcript.words) >= 5 and non_diag_count > 0 and anchor_ratio < 0.80:
        issues.append(f"Only {anchored_count}/{non_diag_count} non-diagram events have acoustic word anchors.")

    # Narration can refer to completed ink. Spoken-step coverage is audited separately.
    pacing_notes = []
    for seg in transcript.segments:
        if (seg.end - seg.start) >= 2.5:
            has_stroke = any(
                not (st.end_time < seg.start - 0.25 or st.start_time > seg.end + 0.25)
                for st in scene.strokes
            )
            has_diagram_reveal = any(seg.start - 0.25 <= d.start_time <= seg.end + 0.25 for d in scene.diagrams)
            if not has_stroke and not has_diagram_reveal:
                pacing_notes.append(f"{seg.start:.1f}–{seg.end:.1f}s of narration without new ink or a diagram reveal.")

    pen_anchor = (0.25 * max(0.0, 1.0 - anchor_ratio)) if len(transcript.words) >= 5 else 0.0
    sync_score = max(0.0, min(1.0, 1.0 - (mean_drift / 1000.0) - (0.06 * len(issues)) - pen_anchor))
    if not drifts_ms and not issues:
        sync_score = 0.96 if len(transcript.words) < 5 else 0.85

    updated_plan = plan.model_copy(update={"events": events, "total_duration": dur})
    checker_result = CheckerResult(
        checker_name="AI Checker 4 — Acoustic Sync & Pacing Gate",
        attempt=1,
        score=round(sync_score, 4),
        passed=(sync_score >= settings.min_checker_score and not issues),
        issues=issues,
        repairs_applied=repairs,
        details={
            "anchored_events": len(drifts_ms),
            "anchor_coverage_ratio": round(anchor_ratio, 3),
            "mean_drift_ms": round(mean_drift, 1),
            "max_drift_ms": round(max_drift, 1),
            "dead_air_windows": len(pacing_notes),
            "pacing_notes": pacing_notes,
        },
    )
    return updated_plan, scene, checker_result
