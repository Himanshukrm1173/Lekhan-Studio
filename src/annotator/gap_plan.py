"""Strict spoken sign-pattern planner. Abstains outside its evidenced pattern."""
from math import comb
import re
import unicodedata

from annotator.schema import AnnotationEvent, AnnotationPlan


def plan_sign_gaps(layout, transcript):
    slide = "".join(e.text for e in layout.elements if e.role == "question_text")
    slide = re.sub(r"\W+", "", slide.lower())
    question = re.search(r"(\d+)positiveand(\d+)negativenumbers.*no(?:2|two)negativesigns", slide)
    if not question:
        return None
    p, n = map(int, question.groups())
    g = p + 1
    if not 2 <= n <= min(g, 9) or not 3 <= g <= 9:
        return None
    words = sorted((w for w in transcript.words if w.source == "sarvam" and w.end > w.start),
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
    if not all([
        anchor(f"{p} positive signs", r"\quad ".join(["+"] * p), 3),
        anchor(" ".join(map(str, range(1, g+1))), rf"{p}+1={g}\ \mathrm{{gaps}}"),
        anchor(f"choosing {n} places out of {g}", f"Choose {n} of {g}", text_only=True),
        anchor(f"{g}c{n}", choose(n)),
        anchor(product_words, rf"=\frac{{{num}}}{{{den}}}"),
        anchor(f"{g}c{n}", choose(n)),
        anchor("equal to", "=", inline=True),
        anchor(f"{g}c{g-n}", choose(g-n), inline=True),
        anchor(f"{result} different ways", f"{result} sign patterns", text_only=True),
    ]):
        return None
    # The teacher repeats n, C, r as separate words near the end.
    anchor(f"{g} c {n}", choose(n))
    return AnnotationPlan(summary="Narrated sign-pattern count (does not count distinct numbers).",
                          total_duration=transcript.duration_sec, events=events)
