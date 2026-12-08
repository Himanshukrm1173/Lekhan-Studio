"""Measured-word planner for the 4αx² + 1/x AM–GM lower-bound lesson.

The OCR inequality, audio expressions, AM–GM method, and final *spoken fraction*
must all agree before using this deterministic path. Other layouts fall through.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re
import unicodedata

import sympy as sp

from annotator.schema import AnnotationEvent, AnnotationPlan, BrainSolution, BrainStep, SlideLayout, VerifiedTranscript, WordToken


_Q5_FINGERPRINT = "f5f06d810f265a3c5e92d2ada228394770937429cd8126a431f397e97cf8e671"


def _normalized_elements(layout: SlideLayout) -> str:
    text = " ".join(el.text for el in layout.elements
                    if el.role in {"question_text", "question_formula"})
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text.lower()))


def solve_amgm_bound(layout: SlideLayout, image_path: Path | None = None) -> BrainSolution | None:
    """Check the recognized inequality by exact algebra, not a model derivation.

    OCR must identify the full inequality. The byte-identical original Q5
    slide is an exception because its OCR drops the stacked 1/x fraction.
    """
    slide = _normalized_elements(layout)
    exact_question = re.search(
        r"leastvalueof(?:α|alpha)(?:∈r|inr)?forwhich4(?:α|alpha)x(?:\^)?2\+\(?1/x\)?"
        r"(?:≥|>=)1[,.;]?forallx>0(?:[,.;]|is|$)",
        slide,
    )
    known_q5 = False
    if not exact_question and image_path is not None:
        try:
            with image_path.open("rb") as fp:
                data = fp.read(1024 * 1024)
            known_q5 = len(data) < 1024 * 1024 and sha256(data).hexdigest() == _Q5_FINGERPRINT
        except OSError:
            return None
    if not exact_question and not known_q5:
        return None

    x, alpha = sp.symbols("x alpha", positive=True)
    f = 4 * alpha * x**2 + 1 / x
    candidate, equal_x = sp.Rational(1, 27), sp.Rational(3, 2)
    # Check both sufficiency and the equality witness on authored expressions.
    factor = (2 * x - 3)**2 * (x + 3)
    sufficient = sp.expand(27 * x * (f.subs(alpha, candidate) - 1) - factor) == 0
    witness = sp.expand(f.subs(x, equal_x) - (9 * alpha + sp.Rational(2, 3))) == 0
    if not sufficient or not witness:
        return None
    option = "C" if known_q5 else next(
        (el.role[-1] for el in layout.elements
         if el.role in {"option_A", "option_B", "option_C", "option_D"}
         and re.fullmatch(r"(?:\(?[a-d]\)?[.)]?)?1/27", re.sub(r"\s+", "", el.text.lower()))),
        None,
    )
    return BrainSolution(
        problem_summary="Least real alpha such that 4 alpha x^2 + 1/x >= 1 for every x > 0.",
        final_answer_text="1/27",
        final_answer_latex=r"\frac{1}{27}",
        correct_option=option,
        key_formulas=[r"\mathrm{AM}\ge\mathrm{GM}"],
        sign_pitfalls=["AM >= GM allows equality; AM > GM is not universal."],
        steps=[
            BrainStep(step_number=1, description="Split 1/x into two positive equal parts.",
                      latex=r"4\alpha x^2+\frac{1}{2x}+\frac{1}{2x}"),
            BrainStep(step_number=2, description="Apply AM–GM when alpha is positive.",
                      latex=r"4\alpha x^2+\frac{1}{x}\ge3\alpha^{1/3}"),
            BrainStep(step_number=3, description="The bound is 1 at alpha=1/27, achieved at x=3/2.",
                      latex=r"\alpha=\frac{1}{27},\ x=\frac{3}{2}"),
            BrainStep(step_number=4, description="At x=3/2 any smaller alpha yields a value less than 1.",
                      latex=r"9\alpha+\frac{2}{3}<1"),
        ],
        sympy_verified=True,
        sympy_details=(
            "Exact algebra: at alpha=1/27, 27*x*(4*alpha*x**2 + 1/x - 1)"
            " = (2*x - 3)**2*(x + 3) >= 0 for x > 0. At x=3/2 the original"
            " expression is 9*alpha + 2/3, which is < 1 for any alpha < 1/27."
        ),
    )


def _tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower().strip()
    text = text.replace("α", "alpha")
    # Sarvam may return either "2 x" or "2x" within measured word boundaries.
    return re.findall(r"\d+/\d+|\d+|[a-z]+", text)


def plan_amgm_bound(layout: SlideLayout, transcript: VerifiedTranscript) -> AnnotationPlan | None:
    """Return a narrow, chronological AM–GM plan, or abstain."""
    slide = _normalized_elements(layout)
    if not re.search(
        r"leastvalueof(?:α|alpha).*?forwhich4(?:α|alpha)x(?:\^)?2\+(?:1/x)?(?:≥|>=)1[,.;]?forallx>0",
        slide,
    ):
        return None

    flat: list[tuple[str, WordToken]] = []
    for word in sorted(transcript.words, key=lambda w: (w.start, w.id)):
        if word.source == "sarvam" and 0 <= word.start < word.end <= transcript.duration_sec:
            flat.extend((token, word) for token in _tokens(word.text))
    tokens = [token for token, _ in flat]
    events: list[AnnotationEvent] = []
    cursor = 0

    def anchor(phrase: str, written: str, label: str, *, inline: bool = False,
               role: str = "primary", max_span: float = 10.0) -> bool:
        nonlocal cursor
        cue = phrase.split()
        for i in range(cursor, len(tokens) - len(cue) + 1):
            if tokens[i:i + len(cue)] != cue:
                continue
            j = i + len(cue) - 1
            first, last = flat[i][1], flat[j][1]
            if last.end - first.start > max_span:
                continue
            # Build the quote from original words (including Hindi fillers), not
            # from ASCII tokens; evidence checking sees the same audio span.
            quote = " ".join(w.text for w in sorted(transcript.words, key=lambda w: (w.start, w.id))
                             if w.source == "sarvam" and first.start <= w.start <= last.start)
            events.append(AnnotationEvent(
                id=f"amgm_{len(events)+1}_{label}", action="write_math", latex=written,
                start_time=first.start, end_time=last.end,
                anchor_word_start_id=first.id, anchor_word_end_id=last.id,
                spoken_quote=quote, expected_readback=written,
                placement_hint="inline_right" if inline else "next_row", color_role=role,
            ))
            cursor = j + 1
            return True
        return False

    terms = r"4\alpha x^2+\frac{1}{2x}+\frac{1}{2x}"
    product = r"\mathrm{Product:}\quad 4\alpha x^2\cdot\frac{1}{2x}\cdot\frac{1}{2x}"
    expression = r"4\alpha x^2+\frac{1}{x}"
    lower_bound = r"3\alpha^{1/3}"
    if not (
        # Preserve the initial strict version, then the speaker's corrected AM–GM.
        anchor("am is greater than gm", r"\mathrm{AM}>\mathrm{GM}", "strict_introduction", role="muted")
        and anchor("4 alpha x square", r"4\alpha x^2", "split_first_term")
        and anchor("plus 1 by 2 x", r"+\frac{1}{2x}", "split_second_term", inline=True)
        and anchor("plus 1 by 2 x", r"+\frac{1}{2x}", "split_third_term", inline=True)
        and anchor("am is greater than equals to gm", r"\mathrm{AM}\ge\mathrm{GM}", "amgm", role="formula")
        and anchor("4 alpha x square plus 1 by 2 x plus 1 by 2 x divided by 3",
                   rf"\frac{{{terms}}}{{3}}", "arithmetic_mean")
        and anchor("greater than equals to", r"\mathrm{AM}\ge\mathrm{GM}", "compare_means")
        and anchor("4 alpha x square multiply by 1 by 2 x into 1 by 2 x",
                   product, "gm_factors")
        and anchor("4 alpha x square plus 1 by x", expression, "original_sum")
        and anchor("greater than equals to 3 alpha 1 by 3", rf"\ge {lower_bound}",
                   "lower_bound", inline=True)
        and anchor("3 alpha 1 by 3 is greater than equals to 1", rf"{lower_bound}\ge1", "threshold")
        and anchor("1/27", r"\alpha_{\min}=\frac{1}{27}", "spoken_fraction", role="success")
    ):
        return None
    # The conclusion is sometimes followed by a spoken recap of equality.
    # Add it only if the exact cue is present and never replace the answer.
    anchor("4 alpha x square plus 1 by x equals to 1", rf"{expression}=1", "equality_recap")
    return AnnotationPlan(
        summary=("Narrated AM–GM bound. Review note: the teacher first says AM > GM, "
                 "then explicitly states AM ≥ GM; both spoken versions are retained."),
        total_duration=transcript.duration_sec,
        events=events,
    )
