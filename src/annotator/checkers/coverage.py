"""Local checks and a timed ASR fallback; no new model calls."""
from __future__ import annotations

import re
from annotator.schema import AnnotationEvent, TranscriptSegment, VerifiedTranscript

MATH_INTENTS = {"state_formula", "substitute_values", "calculate_step", "aside_note", "self_correction", "conclude_answer"}
_WRITE = {"write_math", "write_text", "side_note"}
_TOKEN = re.compile(r"\w+|[=+√−-]", re.UNICODE)
_HINT = re.compile(
    r"\b(?:formula|equation|square|squared|root|minus|plus|multiply|divide|equals?|substitut\w*|"
    r"समकोण|वर्ग|सूत्र|घटाना|बराबर|गुणा)\b|[=√]|\b\d+\s*[cCpP]\s*\d+\b|"
    r"\b(?:into|times|over|by)\s+\d+\b|\b(?:cancel|factorial)\b", re.IGNORECASE
)


def _timed_words(transcript: VerifiedTranscript):
    return sorted(
        (w for w in transcript.words if w.source != "interpolated" and w.text.strip() and 0 <= w.start < w.end <= transcript.duration_sec + 0.15),
        key=lambda w: (w.start, w.id),
    )


def assess_acoustic_coverage(transcript: VerifiedTranscript) -> tuple[int, int]:
    """Count distinct acoustic words plausibly represented by timed transcript clauses."""
    words = _timed_words(transcript)
    covered = set()
    cursor = 0
    for seg in sorted(transcript.segments, key=lambda s: s.start):
        if not (0 <= seg.start < seg.end <= transcript.duration_sec + 0.15):
            continue
        # Match by measured time, not an unverified approximate word-id interval.
        while cursor < len(words) and words[cursor].start < seg.start - 0.20:
            cursor += 1
        i = cursor
        hit = []
        while i < len(words) and words[i].start < seg.end:
            w = words[i]
            if min(w.end, seg.end) - max(w.start, seg.start) >= min(0.04, (w.end-w.start)/2):
                hit.append(w.id)
            i += 1
        text_tokens = len(_TOKEN.findall(seg.text))
        if not hit or text_tokens < max(1, len(hit) * 0.50) or text_tokens > max(6, len(hit) * 2.5):
            continue
        covered.update(hit)
    return len(covered), len({w.id for w in words})


def transcript_for_planning(transcript: VerifiedTranscript) -> tuple[VerifiedTranscript, int, int]:
    covered, eligible = assess_acoustic_coverage(transcript)
    if not eligible or covered / eligible >= 0.85:
        return transcript, covered, eligible
    groups: list[list] = []
    for word in _timed_words(transcript):
        if not groups or word.start - groups[-1][-1].end > 0.8 or word.end-groups[-1][0].start > 5.0:
            groups.append([])
        groups[-1].append(word)
    segments = []
    for idx, group in enumerate(groups):
        text = " ".join(w.text for w in group)
        clause = text.lower()
        intent = (
            "conclude_answer" if re.search(r"\b(?:answer|option)\s+(?:is|will be)\b", clause)
            else "aside_note" if re.search(r"\b(?:if|agar)\b", clause) and _HINT.search(text)
            else "state_formula" if re.search(r"\b(?:formula|equation)\b", clause)
            else "calculate_step" if _HINT.search(text)
            else "explain_concept"
        )
        segments.append(TranscriptSegment(
            id=idx, start=group[0].start, end=min(transcript.duration_sec,group[-1].end),
            word_start_id=group[0].id, word_end_id=group[-1].id,
            text=text, raw_asr_text=text, intent=intent, confidence=0.65,
            discrepancy_note="Raw acoustic timing fallback; wording has not been verified.",
        ))
    return transcript.model_copy(update={
        "segments": segments, "full_text": " ".join(s.text for s in segments),
        "listening_score": 0.0,
        "consensus_notes": [*transcript.consensus_notes, "Used raw acoustic clauses for coverage; review needed."],
    }), covered, eligible


def covers_written_clause(event: AnnotationEvent, seg: TranscriptSegment) -> bool:
    if event.action not in _WRITE or not (event.latex.strip() or event.text.strip()):
        return False
    span = seg.end - seg.start
    overlap = min(event.end_time, seg.end) - max(event.start_time, seg.start)
    if overlap < min(0.25, span * 0.30):
        return False
    # Do not treat a mismatched explanation as the 3D z term just because timing overlaps.
    if re.search(r"\bz\s*2\s*(?:-|minus|−)\s*z\s*1\b", seg.text, re.IGNORECASE):
        math = re.sub(r"[\s_{}\\]", "", event.latex or event.text)
        if not re.search(r"z2[-−]z1", math, re.IGNORECASE):
            return False
    return True
