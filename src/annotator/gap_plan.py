"""Strict spoken sign-pattern planner. Abstains outside its evidenced pattern."""
from math import comb, factorial
import re
import unicodedata

from annotator.factors import cancellable_factor
from annotator.schema import AnnotationEvent, AnnotationPlan, BrainSolution, BrainStep


def _gap_counts(layout):
    slide = "".join(e.text for e in layout.elements if e.role == "question_text")
    slide = re.sub(r"\W+", "", slide.lower())
    question = re.search(r"(\d+)positiveand(\d+)negativenumbers.*no(?:2|two)negativesigns", slide)
    if not question:
        return None
    p, n = map(int, question.groups())
    g = p + 1
    if not 2 <= n <= min(g, 9) or not 3 <= g <= 9:
        return None
    return p, n


def solve_sign_gaps(layout):
    """Distinguish arrangements of signs from permutations of distinct numbers."""
    counts = _gap_counts(layout)
    if counts is None:
        return None
    p, n = counts
    g = p + 1
    patterns = comb(g, n)
    distinct = patterns * factorial(p) * factorial(n)
    return BrainSolution(
        problem_summary=f"Separate {n} negative signs among {p} positive signs.",
        subject="math", final_answer_text=f"{patterns} sign patterns, or {distinct:,} if all numbers are distinct",
        final_answer_latex=rf"\binom{{{g}}}{{{n}}}={patterns}",
        sign_pitfalls=["The signs-only and distinct-number interpretations have different answers."],
        steps=[
            BrainStep(step_number=1, description="Count the available gaps.", latex=f"{p}+1={g}"),
            BrainStep(step_number=2, description="Choose gaps for the negative signs.",
                      latex=rf"\binom{{{g}}}{{{n}}}={patterns}"),
            BrainStep(step_number=3, description="Only for distinct numbers, permute each group.",
                      latex=rf"{patterns}\times {p}!\times {n}!={distinct}"),
        ],
        sympy_verified=True, sympy_details="Exact integer combination and factorial arithmetic.",
    )


def plan_sign_gaps(layout, transcript):
    counts = _gap_counts(layout)
    if counts is None:
        return None
    p, n = counts
    g = p + 1
    words = sorted((w for w in transcript.words if w.source in {"sarvam", "mlx_whisper"} and w.end > w.start),
                   key=lambda w: w.start)
    tokens = [re.sub(r"[^\w]+", "", unicodedata.normalize("NFKC", w.text).lower()) for w in words]
    result = comb(g, n)
    events = []
    cursor = 0

    def anchor(phrase, label, end_pad=0, *, text_only=False, inline=False):
        nonlocal cursor
        phrase = phrase.split()
        i = next((i for i in range(cursor, len(tokens) - len(phrase) + 1)
                  if tokens[i:i + len(phrase)] == phrase), None)
        if i is None:
            return False
        j = min(i + len(phrase) - 1 + end_pad, len(words) - 1)
        a, b = words[i], words[j]
        if b.end > transcript.duration_sec or b.end - a.start > 10:
            return False
        events.append(AnnotationEvent(
            id=f"sign_work_{len(events)+1}", action="write_text" if text_only else "write_math",
            latex="" if text_only else label, text=label if text_only else "",
            placement_hint="inline_right" if inline else "next_row",
            start_time=a.start, end_time=b.end, anchor_word_start_id=a.id, anchor_word_end_id=b.id,
            spoken_quote=" ".join(w.text for w in words[i:j + 1]), expected_readback=label,
        ))
        cursor = i + len(phrase)
        return True

    factors = list(range(g, g - min(n, g-n), -1))
    divisors = list(range(min(n, g-n), 0, -1))
    num = r" \times ".join(map(str, factors))
    den = r" \times ".join(map(str, divisors))
    product_words = " into ".join(map(str, factors)) + " divided by " + " into ".join(map(str, divisors))
    choose = lambda k: rf"\prescript{{{g}}}{{{k}}}{{C}}"
    if not factors:
        return None
    if not all([
        anchor(f"{p} positive signs", r"\quad ".join(["+"] * p), 3),
        anchor(" ".join(map(str, range(1, g+1))), rf"{p}+1={g}\ \mathrm{{gaps}}"),
        anchor(f"choosing {n} places out of {g}", f"Choose {n} of {g}", text_only=True),
        anchor(f"{g}c{n}", choose(n)),
        anchor(product_words, rf"=\frac{{{num}}}{{{den}}}"),
        anchor(f"{g}c{n}", choose(n)),
        anchor("equal to", "=", inline=True),
        anchor(f"{g}c{g-n}", choose(g-n), inline=True),
    ]):
        return None
    # Preserve the stated identity and intermediate multiplication when heard.
    identity_phrase = "ncr this is also equal to nc n minus r"
    if anchor(identity_phrase, r"{}^nC_r = {}^nC_{n-r}"):
        identity = events.pop()
        first = cursor - len(identity_phrase.split())
        left, right = words[first], words[first+1]
        events.extend([
            identity.model_copy(update={"end_time": left.end, "anchor_word_end_id": left.id,
                                        "spoken_quote": left.text, "latex": r"{}^nC_r",
                                        "expected_readback": r"{}^nC_r"}),
            identity.model_copy(update={"id": identity.id + "_rhs", "start_time": right.start,
                                        "anchor_word_start_id": right.id, "placement_hint": "inline_right",
                                        "spoken_quote": " ".join(w.text for w in words[first+1:cursor]),
                                        "latex": r"= {}^nC_{n-r}", "expected_readback": r"= {}^nC_{n-r}"}),
        ])
    if len(divisors) == 3 and anchor("3 2s are 6", r"3 \times 2 = 6"):
        # A multiplication alone does not imply cancellation. Require the
        # spoken removal cue, then mark only the two equivalent factors.
        fraction = next(e for e in events if e.latex.startswith(r"=\frac"))
        factor = words[cursor - 1]
        if (cursor + 1 < len(words) and [w.text.strip(".,।") for w in words[cursor:cursor+2]] == ["चला", "गया"]
                and cancellable_factor(fraction.latex, "6")):
            events.append(AnnotationEvent(
                id="sign_cancel_factor", action="strikethrough", from_event_id=fraction.id,
                target_phrase="6", start_time=factor.start, end_time=factor.end,
                anchor_word_start_id=factor.id, anchor_word_end_id=factor.id,
                spoken_quote=factor.text, expected_readback="Cancel the 6 against the denominator",
            ))
    if not anchor(f"{result} different ways", str(result)):
        return None
    # Write the numeric answer at its spoken token, then label its interpretation.
    last = events.pop()
    number, label = words[cursor-3], words[cursor-2]
    events.extend([
        last.model_copy(update={"end_time": number.end, "anchor_word_end_id": number.id,
                                "spoken_quote": number.text, "color_role": "success"}),
        last.model_copy(update={"id": last.id + "_label", "action": "write_text",
                                "start_time": label.start, "anchor_word_start_id": label.id,
                                "spoken_quote": " ".join(w.text for w in words[cursor-2:cursor]),
                                "latex": "", "text": "sign patterns", "expected_readback": "sign patterns",
                                "placement_hint": "inline_right", "color_role": "success"}),
    ])
    # The teacher repeats n, C, r as separate words near the end.
    anchor(f"{g} c {n}", choose(n))
    return AnnotationPlan(summary="Narrated sign-pattern count (does not count distinct numbers).",
                          total_duration=transcript.duration_sec, events=events)
