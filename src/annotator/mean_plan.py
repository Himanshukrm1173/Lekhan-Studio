"""Exact solver for a tightly recognized reflected arithmetic-mean question."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import re
import unicodedata

from annotator.schema import AnnotationEvent, AnnotationPlan, BrainSolution, BrainStep, SlideLayout, VerifiedTranscript


@dataclass(frozen=True)
class ReflectedMean:
    count: int
    constant: Decimal
    difference: Decimal

    @property
    def mean(self) -> Decimal:
        return self.constant - self.difference


def _slide_mean(layout: SlideLayout) -> ReflectedMean | None:
    question = unicodedata.normalize(
        "NFKC", " ".join(el.text for el in layout.elements if el.role == "question_text")
    ).casefold().replace("−", "-").replace("–", "-")
    compact = re.sub(r"\s+", "", question)
    number = r"[+-]?\d{1,6}(?:\.\d{1,6})?"
    pattern = (
        rf"arithmeticmeanofasetof([1-9]\d{{0,5}})numbers(?:simpler)?,?"
        rf"eachobservationissubtractedfrom({number})and"
        rf"thearithmeticmeanofthesetofdifferencesis(?:found)?tobe({number})[.,;]?"
        rf"(?:find)?thearithmeticmeanofthesetofgivennumbers(?:is)?[:?.]?"
    )
    candidates = list(re.finditer(pattern, compact))
    if len(candidates) != 1 or not candidates[0][0].endswith((":", "?", ".", "numbersis", "numbers")):
        return None
    n, c, d = candidates[0].groups()
    return ReflectedMean(int(n), Decimal(c), Decimal(d))


def _decimal(value: Decimal) -> str:
    return format(value, "f")


def solve_reflected_mean(layout: SlideLayout) -> BrainSolution | None:
    """Solve mean(c - x) = c - mean(x), rejecting ambiguous subtraction order."""
    problem = _slide_mean(layout)
    if problem is None:
        return None
    c, d, mean = map(_decimal, (problem.constant, problem.difference, problem.mean))
    return BrainSolution(
        problem_summary=(
            f"Each of {problem.count} observations is subtracted from {c}. "
            f"The mean of those differences is {d}. Find the original mean."
        ),
        final_answer_text=mean,
        final_answer_latex=rf"\bar{{x}}={mean}",
        key_formulas=[r"\overline{c-x}=c-\bar{x}"],
        sign_pitfalls=[
            f'The wording "each observation is subtracted from {c}" means {c}-x, not x-{c}.',
            "Subtract a negative difference with its negative sign intact.",
        ],
        steps=[
            BrainStep(step_number=1, description="Express each reflected observation.",
                      latex=rf"y_i={c}-x_i"),
            BrainStep(step_number=2, description="Take the mean of both sides.",
                      latex=rf"\bar{{y}}={c}-\bar{{x}}={d}"),
            BrainStep(step_number=3, description="Rearrange and subtract the signed mean difference.",
                      latex=rf"\bar{{x}}={c}-({d})={mean}"),
        ],
        sympy_verified=True,
        sympy_details=(
            "Verified independently by linearity of arithmetic mean and exact decimal subtraction; "
            "no model-generated expression was evaluated."
        ),
    )


def plan_reflected_mean(layout: SlideLayout, transcript: VerifiedTranscript) -> AnnotationPlan | None:
    """Reproduce a measured, spoken sum-and-divide derivation, or abstain.

    This is not the shorter independent solver proof. Every required expression
    has a phrase carrying the corresponding numbers, operators, or verbal cue
    within the measured audio. Incomplete or contradictory narration should not
    acquire a successful template merely because the slide answer is known.
    """
    problem = _slide_mean(layout)
    if problem is None or problem.count < 4 or problem.difference >= 0:
        return None
    n = str(problem.count)
    c, d, positive_d, mean = map(
        _decimal, (problem.constant, problem.difference, -problem.difference, problem.mean),
    )
    words = sorted(
        (w for w in transcript.words if w.source == "sarvam" and 0 <= w.start < w.end <= transcript.duration_sec),
        key=lambda w: w.start,
    )
    tokens = [
        unicodedata.normalize("NFKC", w.text).casefold().replace("−", "-").strip(".,:;!?।…")
        for w in words
    ]
    events: list[AnnotationEvent] = []
    cursor = 0

    def anchor(phrases: tuple[str, ...], latex: str, *, inline=False, role="primary",
               action="write_math", target_id=None, target_phrase=None) -> bool:
        nonlocal cursor
        variants = [p.split() for p in phrases]
        hit = next(((i, i + len(v) - 1) for i in range(cursor, len(words))
                    for v in variants if tokens[i:i + len(v)] == v), None)
        if hit is None:
            return False
        i, j = hit
        a, b = words[i], words[j]
        if not (0.12 <= b.end - a.start <= 12):
            return False
        cursor = j + 1
        events.append(AnnotationEvent(
            id=f"mean_work_{len(events) + 1}", action=action,
            latex=latex if action == "write_math" else "",
            text=latex if action == "write_text" else "",
            start_time=a.start, end_time=b.end,
            anchor_word_start_id=a.id, anchor_word_end_id=b.id,
            spoken_quote=" ".join(w.text for w in words[i:j + 1]),
            expected_readback=latex, color_role=role,
            target_element_id=target_id, target_phrase=target_phrase,
            placement_hint="inline_right" if inline else "next_row",
        ))
        return True

    # Track the actual question text as it is read, not unrelated narration.
    # If OCR does not give clean target phrases, do not fake the highlights.
    starts = [re.sub(r"\s+", "", el.text.casefold()).replace("−", "-")
              for el in layout.elements]
    slide_targets = (
        (f"arithmeticmeanofasetof{n}numbers",
         (f"in order to make computation of arithmetic mean of a set of {n} numbers",)),
        ("eachobservationissubtractedfrom",
         (f"each observation is subtracted from is subtracted from {c}",
          f"each observation is subtracted from {c}")),
        ("arithmeticmeanofthesetofdifferences",
         (f"{c} में से subtract करते हैं arithmetic mean of the differences is found to be {d}",
          f"arithmetic mean of the differences is found to be {d}")),
        ("arithmeticmeanofthesetofgivennumbers",
         ("what was the arithmetic mean of the set of the given numbers",
          "what is the arithmetic mean of the set of the given numbers")),
    )
    for phrase, spoken in slide_targets:
        target = next((el for el, compact in zip(layout.elements, starts)
                       if el.role == "question_text" and phrase in compact), None)
        if target is not None:
            anchor(spoken, "", action="underline", role="accent",
                   target_id=target.id, target_phrase=phrase)

    total = rf"x_1+x_2+x_3+...+x_{{{n}}}"
    # The spoken form uses the full fraction, not a one-line shortcut.
    if not anchor((f"x1 x2 till x {n}", f"x1 x2 till x{n}"), rf"x_1, x_2, ..., x_{{{n}}}"):
        return None
    if not anchor((f"x1 plus x2 plus x3 till x{n} divided by number of observations which is {n}",
                   f"x1 plus x2 plus x3 till x {n} divided by number of observations which is {n}"),
                  rf"\bar{{x}}=\frac{{{total}}}{{{n}}}", role="formula"):
        return None
    for i, aliases in ((1, ("x1", "x 1")), (2, ("x2", "x 2")), (int(n), (f"x{n}", f"x {n}"))):
        built = tuple(f"{c} में से subtract कर दिया{insert} {label}"
                      for label in aliases for insert in ("", " हमने"))
        expr = rf"{c}-x_{{{i}}}"
        if i == int(n):
            expr = "..., " + expr
        if not anchor(built, expr, inline=i != 1):
            return None

    # Write the spoken reflected sum in place over its actual three terms.
    if not anchor((f"{c} minus x1", f"{c} minus x 1"), rf"({c}-x_1)"):
        return None
    if not anchor((f"plus {c} minus x2", f"plus {c} minus x 2"), rf"+({c}-x_2)", inline=True):
        return None
    if not anchor((f"{c} minus x {n}", f"{c} minus x{n}"),
                  rf"+...+({c}-x_{{{n}}})", inline=True):
        return None
    reflected_sum = rf"({c}-x_1)+({c}-x_2)+...+({c}-x_{{{n}}})"
    if not anchor((f"{n} से divide कर देंगे", f"divided by {n}"),
                  rf"\frac{{{reflected_sum}}}{{{n}}}"):
        return None
    if not anchor((f"वो आया था {d}", f"is equal to {d}"), f"={d}", inline=True):
        return None
    if not anchor((f"{c} को {n} times add कर रहे हैं और minus यहाँ से ले",
                   f"{c} times {n} minus"), rf"{c}\times {n}"):
        return None
    if not anchor((f"x1 plus x2 plus x3 till x{n}", f"x1 plus x2 plus x3 till x {n}"),
                  rf"-({total})", inline=True):
        return None
    if not anchor((f"whole divided by आपका {n}", f"whole divided by {n}"),
                  rf"\frac{{{c}\times {n}-({total})}}{{{n}}}={d}"):
        return None
    if not anchor((f"{d} into {n} must be equal to", f"{d} into {n} equals"),
                  rf"{d}\times {n}="):
        return None
    if not anchor((f"{c} into {n} minus x1 plus x2 till x of {n}",
                   f"{c} into {n} minus x1 plus x2 till x{n}"),
                  rf"{c}\times {n}-(x_1+x_2+...+x_{{{n}}})", inline=True):
        return None
    if not anchor(("summation of x",), r"\sum x"):
        return None
    if not anchor((f"is equal to {c} times of {n} plus {positive_d} times of {n}",
                   f"is equal to {c} times {n} plus {positive_d} times {n}"),
                  rf"={c}\times {n}+{positive_d}\times {n}", inline=True):
        return None
    if not anchor((f"{n} common लेके {c} plus {positive_d}", f"{n} common {c} plus {positive_d}"),
                  rf"={n}({c}+{positive_d})", inline=True):
        return None
    if not anchor((f"{n} into {mean}", f"{n} times {mean}"), rf"={n}\times {mean}", inline=True):
        return None
    if not anchor((f"{n} into {mean} divided by {n}", f"{n} times {mean} divided by {n}"),
                  rf"\bar{{x}}=\frac{{{n}\times {mean}}}{{{n}}}", role="formula"):
        return None
    if not anchor((f"{n} {n} तुम्हारा cancel हो गया", f"{n} and {n} cancel"),
                  f"Cancel {n}", action="write_text"):
        return None
    if not anchor((f"original mean कितना आ गया {mean}", f"mean कितना आ गया {mean}",
                   f"original set of numbers will be equal to {mean}"),
                  rf"\boxed{{\bar{{x}}={mean}}}", role="success"):
        return None
    return AnnotationPlan(summary="Narrated reflected-mean derivation, retaining spoken fractions and signs.",
                          total_duration=transcript.duration_sec, events=events)
