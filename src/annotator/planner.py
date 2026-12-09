"""Stage 3: Intelligent 1-to-1 Clause-Locked Stylus & Diagram Planner."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types

from annotator.checkers.coverage import covers_written_clause
from annotator.config import Settings
from annotator.llm import generate_with_fallback, make_genai_client
from annotator.schema import (
    AnnotationEvent,
    AnnotationPlan,
    BrainSolution,
    SlideElement,
    SlideLayout,
    TranscriptSegment,
    VerifiedTranscript,
)


def _image_part(image_path: Path) -> types.Part:
    mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    return types.Part.from_bytes(data=image_path.read_bytes(), mime_type=mime)


_OPTION_MENTION = re.compile(
    r"\b(?:option|choice)\s*\(?([A-D])\)?\b|\(([A-D])\)", re.IGNORECASE
)
_ANSWER_OPTION = re.compile(
    r"\b(?:(?:correct|final)\s+)?(?:answer|option|choice)\s+(?:is\s+|will be\s+)"
    r"(?:option\s+|choice\s+)?\(?([A-D])\)?(?=\s*(?:$|[.,;!?।]))", re.IGNORECASE
)


def _explicit_option(text: str) -> str | None:
    answer = _ANSWER_OPTION.search(text)
    if answer:
        return answer.group(1).upper()
    options = {next(g for g in m.groups() if g).upper() for m in _OPTION_MENTION.finditer(text)}
    return next(iter(options)) if len(options) == 1 else None


def _conclusion_cue(text: str, brain: BrainSolution) -> bool:
    if not brain.correct_option:
        return False
    match = _ANSWER_OPTION.search(text)
    if match:
        return match.group(1).upper() == brain.correct_option.upper()
    value = brain.final_answer_text.strip()
    return bool(re.fullmatch(r"-?\d+(?:\.\d+)?", value)
                and re.search(r"\b(?:answer|total|therefore|hence|result)\b", text, re.I)
                and re.search(rf"(?<![\w.-]){re.escape(value)}(?!(?:\w|\.\d))", text))


def _filter_option_events(events, transcript, brain):
    """Prevent unsupported option highlights/reveals in model-produced plans."""
    kept = []
    for event in events:
        if not (event.target_element_id or "").startswith("opt_"):
            kept.append(event)
            continue
        letter = event.target_element_id[-1:].upper()
        windows = [seg for seg in transcript.segments if
                   seg.start - 0.15 <= event.start_time <= seg.end + 0.15]
        if any(_conclusion_cue(seg.text, brain) and brain.correct_option.upper() == letter
               for seg in windows):
            kept.append(event)
        elif event.action in {"highlight", "underline"} and any(
            _explicit_option(seg.text) == letter for seg in windows
        ):
            kept.append(event.model_copy(update={"color_role": "muted"}))
    return kept


def _match_slide_element(text: str, layout: SlideLayout) -> tuple[Optional[SlideElement], Optional[str]]:
    """Find best matching SlideElement (and option/phrase) for spoken text."""
    low = text.lower()
    option = _explicit_option(text)
    if option:
        el = next((e for e in layout.elements if e.id == f"opt_{option}"), None)
        if el:
            return el, None

    # Token overlap with slide elements
    tokens = {t for t in re.findall(r"[a-z0-9]+", low) if len(t) >= 3}
    best_el: Optional[SlideElement] = None
    best_score = 0
    for el in layout.elements:
        if el.role == "logo" or el.id.startswith("opt_"):
            continue
        el_tokens = set(re.findall(r"[a-z0-9]+", el.text.lower()))
        score = len(tokens & el_tokens)
        if score > best_score:
            best_score = score
            best_el = el

    if best_el is None:
        best_el = next((e for e in layout.elements if e.role in ("question_text", "question_formula")), None)
        if best_el is None and layout.elements:
            best_el = next((e for e in layout.elements if e.role != "logo" and not e.id.startswith("opt_")), None)

    phrase = None
    if best_el and tokens:
        el_words = best_el.text.split()
        matching = [w for w in el_words if re.sub(r"\W+", "", w).lower() in tokens]
        if matching:
            phrase = " ".join(matching[:3])
    return best_el, phrase


def _split_long_math_events(
    events: list[AnnotationEvent],
    transcript: VerifiedTranscript,
) -> list[AnnotationEvent]:
    """Split any >6.5s write_math event with multiple terms into inline_right micro-steps."""
    words_by_id = {w.id: w for w in transcript.words}
    out: list[AnnotationEvent] = []

    for ev in events:
        span = ev.end_time - ev.start_time
        content = ev.latex.strip()
        if ev.action != "write_math" or span <= 6.5 or not content:
            out.append(ev)
            continue

        # Split safely at top-level =, +, - outside {...}
        parts: list[str] = []
        buf: list[str] = []
        depth = 0
        for idx, ch in enumerate(content):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth = max(0, depth - 1)
            if depth == 0 and idx > 0 and ch in ("=", "+", "-") and len("".join(buf).strip()) >= 2:
                parts.append("".join(buf).strip())
                buf = [ch]
            else:
                buf.append(ch)
        if buf:
            parts.append("".join(buf).strip())

        if len(parts) < 2:
            out.append(ev)
            continue

        # Distribute across sub-parts proportionally
        n = len(parts)
        w_start = ev.anchor_word_start_id
        w_end = ev.anchor_word_end_id
        for p_idx, part_str in enumerate(parts):
            frac0 = p_idx / n
            frac1 = (p_idx + 1) / n
            sub_s = ev.start_time + frac0 * span
            sub_e = ev.start_time + frac1 * span

            sub_ws = None
            sub_we = None
            if w_start is not None and w_end is not None and w_end >= w_start:
                w_span = max(1, w_end - w_start + 1)
                sub_ws = min(w_end, w_start + int(frac0 * w_span))
                sub_we = min(w_end, max(sub_ws, w_start + int(frac1 * w_span) - 1))
                if sub_ws in words_by_id and sub_we in words_by_id:
                    sub_s = words_by_id[sub_ws].start
                    sub_e = max(sub_s + 0.25, words_by_id[sub_we].end)

            out.append(
                ev.model_copy(
                    update={
                        "id": f"{ev.id}_p{p_idx}",
                        "latex": part_str,
                        "placement_hint": ev.placement_hint if p_idx == 0 else "inline_right",
                        "start_time": round(sub_s, 3),
                        "end_time": round(sub_e, 3),
                        "anchor_word_start_id": sub_ws,
                        "anchor_word_end_id": sub_we,
                        "expected_readback": part_str,
                    }
                )
            )
    return out


def _keep_needed_diagrams(
    events: list[AnnotationEvent],
    transcript: VerifiedTranscript,
    brain: BrainSolution,
    settings: Settings,
) -> list[AnnotationEvent]:
    selected = brain.proactive_diagram if settings.enable_proactive_diagrams else None
    words = {word.id: word.start for word in transcript.words}
    drawing_segments = [seg for seg in transcript.segments if seg.intent == "draw_diagram"]
    kept = []
    for event in events:
        if event.action == "draw_diagram":
            if not event.diagram or not event.diagram.primitives:
                continue
            onset = words.get(event.anchor_word_start_id, event.start_time)
            spoken = any(seg.start - 0.25 <= onset <= seg.end + 0.25 for seg in drawing_segments)
            if not spoken and not (selected and selected.primitives and (event.is_proactive_diagram or event.diagram == selected)):
                continue
        kept.append(event)

    if selected and selected.primitives and not any(event.action == "draw_diagram" for event in kept):
        segment = next((seg for seg in transcript.segments if seg.intent in {"explain_concept", "state_formula", "draw_diagram", "substitute_values", "calculate_step"}), None)
        if segment is not None:
            kept.append(AnnotationEvent(
                id="",
                action="draw_diagram",
                start_time=segment.start,
                end_time=segment.end,
                anchor_word_start_id=segment.word_start_id,
                anchor_word_end_id=segment.word_end_id,
                placement_hint="diagram_zone",
                is_proactive_diagram=True,
                diagram=selected,
            ))
    return kept


def _ensure_all_segments_covered(
    events: list[AnnotationEvent],
    layout: SlideLayout,
    transcript: VerifiedTranscript,
    brain: BrainSolution,
) -> list[AnnotationEvent]:
    """Guarantee 1-to-1 clause coverage and acoustic word anchors so zero audio plays without action."""
    words = transcript.words
    words_by_id = {w.id: w for w in words}
    augmented = _filter_option_events(events, transcript, brain)

    # 1. Backfill missing word anchors on existing events
    for idx, ev in enumerate(augmented):
        if ev.anchor_word_start_id is None and words:
            # Find nearest word to ev.start_time
            ws = min(words, key=lambda w: abs(w.start - ev.start_time))
            we = min(words, key=lambda w: abs(w.end - ev.end_time))
            if we.id < ws.id:
                we = ws
            augmented[idx] = ev.model_copy(
                update={
                    "anchor_word_start_id": ws.id,
                    "anchor_word_end_id": we.id,
                }
            )

    # 2. Check every spoken segment >= 1.2s for coverage
    math_intents = {"state_formula", "substitute_values", "calculate_step", "aside_note", "self_correction", "conclude_answer"}
    has_checkmark = any(e.action == "checkmark" for e in augmented)

    for seg in transcript.segments:
        seg_span = seg.end - seg.start
        if seg_span < 1.2 or seg.intent in {"greeting", "closing"}:
            continue

        # Strict coverage check: must overlap segment inside [seg.start - 0.6, seg.end + 0.6]
        is_covered = any(
            covers_written_clause(ev, seg) if seg.intent in math_intents else
            ev.action != "draw_diagram"
            and min(ev.end_time, seg.end) > max(ev.start_time, seg.start)
            for ev in augmented
        )
        if is_covered:
            continue

        ws_id = seg.word_start_id if seg.word_start_id in words_by_id else None
        we_id = seg.word_end_id if seg.word_end_id in words_by_id else None
        ev_id = f"auto_seg_{seg.id}"

        if seg.intent in math_intents:
            # Only a clearly spoken exact numerical final answer is safe to fill locally.
            # Otherwise leave it for the evidence audit and existing model repair.
            answer = brain.final_answer_text.strip()
            if (seg.intent == "conclude_answer" and re.fullmatch(r"-?\d+(?:\.\d+)?", answer)
                    and re.search(rf"(?<![\w.-]){re.escape(answer)}(?!(?:\w|\.\d))", seg.text)
                    and re.search(r"\b(?:answer|option|equals?|units?)\b", seg.text, re.IGNORECASE)):
                latex_val = answer  # The exact decimal/integer string was heard; do not change its form.
                augmented.append(AnnotationEvent(
                    id=ev_id,action="write_math",latex=latex_val,spoken_quote=seg.text,
                    start_time=seg.start,end_time=seg.end,anchor_word_start_id=ws_id,anchor_word_end_id=we_id,
                    color_role="success",placement_hint="next_row",expected_readback=latex_val))
            if seg.intent == "conclude_answer" and _conclusion_cue(seg.text, brain) and not has_checkmark:
                opt_id = f"opt_{brain.correct_option}"
                if any(el.id == opt_id for el in layout.elements):
                    has_checkmark = True
                    augmented.append(
                        AnnotationEvent(
                            id=f"auto_chk_{seg.id}",
                            action="checkmark",
                            start_time=max(seg.start, seg.end - 0.9),
                            end_time=seg.end,
                            anchor_word_start_id=we_id if we_id is not None else ws_id,
                            anchor_word_end_id=we_id,
                            spoken_quote=seg.text,
                            target_element_id=opt_id,
                            color_role="success",
                            placement_hint="on_target",
                            expected_readback=f"Checkmark on {opt_id}",
                        )
                    )
        else:
            # Non-math narration (reading question, reading options, concept framing): keep slide alive with targeted underline/highlight
            el, phrase = _match_slide_element(seg.text, layout)
            if el is not None:
                augmented.append(
                    AnnotationEvent(
                        id=ev_id,
                        action="highlight" if seg.intent == "explain_concept" else "underline",
                        start_time=seg.start,
                        end_time=seg.end,
                        anchor_word_start_id=ws_id,
                        anchor_word_end_id=we_id,
                        spoken_quote=seg.text,
                        target_element_id=el.id,
                        target_phrase=phrase,
                        color_role="highlight" if seg.intent == "explain_concept" else "accent",
                        placement_hint="on_target",
                        expected_readback=f"Highlight/underline {el.text[:40]}",
                    )
                )

    # Sort chronologically (keeping draw_diagram aligned safely)
    augmented.sort(key=lambda e: (e.start_time, 0 if e.action != "draw_diagram" else 1))
    return augmented


def snap_plan_to_words(
    plan: AnnotationPlan,
    transcript: VerifiedTranscript,
) -> AnnotationPlan:
    """Snap planned event timings to acoustic word boundaries & ensure valid ordering."""
    words_by_id = {w.id: w for w in transcript.words}
    dur = max(transcript.duration_sec, plan.total_duration, 1.0)
    fixed_events: list[AnnotationEvent] = []
    prev_start = 0.0

    for idx, ev in enumerate(plan.events):
        s_t = ev.start_time
        e_t = ev.end_time

        if (
            ev.anchor_word_start_id is not None
            and ev.anchor_word_end_id is not None
            and ev.anchor_word_start_id in words_by_id
            and ev.anchor_word_end_id in words_by_id
        ):
            ws = words_by_id[ev.anchor_word_start_id]
            we = words_by_id[ev.anchor_word_end_id]
            if we.end >= ws.start:
                s_t = ws.start
                e_t = we.end

        s_t = max(0.0, min(dur - 0.15, s_t))
        if s_t < prev_start:
            if ev.action != "draw_diagram":
                s_t = prev_start
        min_span = 1.8 if ev.action == "draw_diagram" else (0.25 if ev.placement_hint == "inline_right" else 0.40)
        e_t = max(s_t + min_span, e_t)
        e_t = min(dur, e_t)
        if ev.action != "draw_diagram":
            prev_start = s_t

        fixed_events.append(
            ev.model_copy(
                update={
                    "id": ev.id or f"ev_{idx}",
                    "start_time": round(s_t, 3),
                    "end_time": round(e_t, 3),
                }
            )
        )

    return plan.model_copy(update={"total_duration": dur, "events": fixed_events})


def generate_annotation_plan(
    image_path: Path,
    layout_debug_path: Optional[Path],
    layout: SlideLayout,
    transcript: VerifiedTranscript,
    brain: BrainSolution,
    settings: Settings,
    repair_feedback: Optional[str] = None,
) -> AnnotationPlan:
    """Generate a timed, 1-to-1 clause-locked, narration-faithful, diagram-enriched AnnotationPlan JSON."""
    if not settings.has_generation_provider:
        raise ValueError("Add GEMINI_API_KEY or NVIDIA_API_KEY to the local .env.")

    client = make_genai_client(settings.gemini_api_key)
    contents: list = [_image_part(image_path)]
    if layout_debug_path and layout_debug_path.exists():
        contents.append(_image_part(layout_debug_path))

    elements_dump = "\n".join(
        f"- id={el.id} role={el.role} text={el.text!r} bbox=({el.bbox.x1:.0f},{el.bbox.y1:.0f},{el.bbox.x2:.0f},{el.bbox.y2:.0f})"
        for el in layout.elements
    )
    seg_dump = "\n".join(
        f"- SLOT {s.id} [{s.start:.2f}-{s.end:.2f}s] words=[{s.word_start_id}..{s.word_end_id}] intent={s.intent}: {s.text}"
        for s in transcript.segments
    )
    words_dump = " ".join(f"[{w.id}]{w.text}({w.start:.2f}-{w.end:.2f})" for w in transcript.words[:500])
    brain_dump = brain.model_dump_json(indent=2)

    repair_block = f"\nREPAIR FEEDBACK FROM AI CHECKER 2 (FIX ALL OF THESE):\n{repair_feedback}\n" if repair_feedback else ""

    prompt = f"""You are an expert educational whiteboard choreographer & stylus planner.
Produce a synchronized AnnotationPlan JSON locked 1-to-1 to the teacher's narration (duration: {transcript.duration_sec:.2f}s).

SLIDE ELEMENTS (use exact `target_element_id` for underline/highlight/circle_target/checkmark):
{elements_dump}

SAFE ZONES:
- work_zone: ({layout.work_zone.x1:.0f}, {layout.work_zone.y1:.0f}) to ({layout.work_zone.x2:.0f}, {layout.work_zone.y2:.0f})
- diagram_zone: ({layout.diagram_zone.x1:.0f}, {layout.diagram_zone.y1:.0f}) to ({layout.diagram_zone.x2:.0f}, {layout.diagram_zone.y2:.0f})

MANDATORY SPOKEN SLOTS (YOU MUST FILL EVERY SINGLE SLOT `SLOT 0..{max(0, len(transcript.segments)-1)}`!):
{seg_dump}

ACOUSTIC WORD TOKENS:
{words_dump}

STAGE 2.5 INDEPENDENT STEM BRAIN SOLUTION (GROUND TRUTH — SymPy Verified={brain.sympy_verified}):
{brain_dump}
{repair_block}

STRICT 1-TO-1 CHOREOGRAPHY RULES:
1. **ZERO SKIPPED SLOTS & ZERO DEAD AIR**:
   - **EVERY SINGLE `SLOT k` above MUST produce at least one event** with `anchor_word_start_id` and `anchor_word_end_id` set strictly to that slot's `words=[start..end]` (or sub-word spans inside that slot)!
   - During `read_question` / `read_options` / `explain_concept`, emit `underline` or `highlight` on the matching `target_element_id` (`target_phrase`) so the board moves along as the teacher speaks.
   - Leave greetings and the outro unmarked. Do not copy raw transcript sentences or clip them with ellipses. Put compact math steps in the order the teacher introduces them. Set spoken_quote to the exact words from the chosen audio window.
2. **Term-by-Term Streaming & Complete Steps (`write_math` / `inline_right` / `strikethrough` / `write_text`)**:
   - Use clean 2D LaTeX subset: `\\frac{{a}}{{b}}`, `\\sqrt{{...}}`, `^`, `_`, `\\Rightarrow`, `\\rightarrow`, `\\times`, `\\div`, `\\pm`, `\\le`, `\\ge`, `\\ne`, `\\approx`, `\\theta`, `\\pi`, `\\alpha`, `\\beta`, `\\Delta`, `\\boxed{{...}}`.
   - When expanding or deriving a multi-term equation across words, stream it term-by-term (`placement_hint="next_row"` for the first term, then `placement_hint="inline_right"` for subsequent terms), each anchored to its sub-word span!
   - NEVER skip intermediate transpositions, cancellations (`action="strikethrough"`), or verbal conclusions (`action="write_text"`).
   - Valid conceptual side asides go to `action="side_note"`, `placement_hint="margin_note"`, `color_role="formula"`.
3. **Preserve the Spoken Math; Verify Separately**:
   - Cross-check every spoken sign (`+`/`-`) and calculation against the Brain Solution (`sign_pitfalls` & `steps`).
   - Draw exactly the mathematical form heard in the audio (for example, spoken seven by two stays a fraction, never 3.5). Do not insert steps from the independent solution that were not spoken.
   - If the teacher genuinely misspoke or the slide and audio disagree, preserve the spoken expression and let the quality checker flag the discrepancy separately. Do not silently autocorrect, convert the form, or use a highlight as a substitute for written math.
4. **Charts & Diagrams (`draw_diagram`, `placement_hint="diagram_zone"`)**:
   - Use `draw_diagram` only for a new visual explicitly needed by the narration or a non-null Brain diagram when proactive diagrams are enabled. A passing reference to a figure does not require a new visual. Reuse a suitable figure already on the slide.
   - For a Brain diagram, set `is_proactive_diagram=True` and time it to the first step that uses it. For a spoken drawing request, anchor it to the words that introduce the new visual.
5. **Final Conclusion**:
   - Box the final result (`\\boxed{{...}}` or `action="box"`), write any spoken conclusion, and mark the winning MCQ option (`opt_{brain.correct_option or 'ONLY_IF_GIVEN'}`) with `action="checkmark"` when announced.
6. Set `expected_readback` on every event cleanly."""

    contents.append(prompt)
    resp = generate_with_fallback(
        client,
        settings.gemini_pro_model if repair_feedback else settings.gemini_flash_model,
        contents=contents,
        fallback_models=(settings.gemini_flash_model if repair_feedback else settings.gemini_pro_model,),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=AnnotationPlan,
            temperature=0.1,
        ),
    )
    raw_plan = AnnotationPlan.model_validate_json(resp.text)

    # Deterministic 1-to-1 completeness & anti-lumping guarantee
    needed_events = _keep_needed_diagrams(raw_plan.events, transcript, brain, settings)
    complete_events = _ensure_all_segments_covered(needed_events, layout, transcript, brain)
    split_events = _split_long_math_events(complete_events, transcript)
    final_plan = raw_plan.model_copy(update={"events": split_events})
    snapped = snap_plan_to_words(final_plan, transcript)
    return snapped.model_copy(update={"events": _filter_option_events(snapped.events, transcript, brain)})
