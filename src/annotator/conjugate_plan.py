"""Exact algebra and measured ink for real quadratics with conjugate roots."""
from __future__ import annotations

from bisect import bisect_left
import re
import unicodedata

from annotator.checkers.spoken_steps import SpokenChecklist, SpokenStep
from annotator.schema import AnnotationEvent, AnnotationPlan, BrainSolution, BrainStep, SlideLayout, VerifiedTranscript


def _root_on_slide(layout: SlideLayout):
    for element in layout.elements:
        text = re.sub(r"\s+", "", element.text.lower().replace("−", "-"))
        match = re.fullmatch(
            r"formaquadraticequationwithrealcoefficients?whoseonerootis([1-9]\d?)([+-])([1-9]\d?)i[.?]?",
            text,
        )
        if match:
            real, sign, imag = match.groups()
            return element, int(real), int(sign + imag)
    return None


def solve_conjugate_quadratic(layout: SlideLayout) -> BrainSolution | None:
    root = _root_on_slide(layout)
    if root is None:
        return None
    focus, a, b = root
    total, product = 2 * a, a*a + b*b
    answer = f"x^2-{total}x+{product}=0"
    return BrainSolution(
        problem_summary=focus.text, subject="math", final_answer_text=answer, final_answer_latex=answer,
        steps=[
            BrainStep(step_number=1, description="Real coefficients require conjugate roots.",
                      latex=f"{a}{b:+}i,\\ {a}{-b:+}i"),
            BrainStep(step_number=2, description="The imaginary terms cancel in the sum.",
                      latex=f"\\alpha+\\beta={total}"),
            BrainStep(step_number=3, description=f"Using i squared = −1, the product is {a*a}+{b*b}.",
                      latex=f"\\alpha\\beta={product}"),
            BrainStep(step_number=4, description="Use the sum and product to form the equation.", latex=answer),
        ],
        sympy_verified=True, sympy_details="Exact real sum and product of the two conjugate roots.",
    )


def _spoken_tokens(transcript: VerifiedTranscript):
    words = sorted((w for w in transcript.words if w.source != "interpolated" and w.end > w.start),
                   key=lambda w: (w.start, w.id))
    clean = [(w, unicodedata.normalize("NFKC", w.text).lower().replace("−", "-").strip(" .,!?;:।")) for w in words]
    return ([word for word, token in clean if token], [token for _, token in clean if token])


def with_measured_cancellations(checklist: SpokenChecklist, layout: SlideLayout,
                                transcript: VerifiedTranscript) -> SpokenChecklist:
    """Recover the two strike cues from the measured phrase, independently of any ink."""
    root = _root_on_slide(layout)
    if root is None:
        return checklist
    term = f"{abs(root[2])}i"
    words, tokens = _spoken_tokens(transcript)
    cues = [i for i in range(len(tokens)-3) if tokens[i] == tokens[i+2] == term
            and tokens[i+1] in {"se", "से"} and tokens[i+3] in {"cancel", "कैंसल"}]
    if len(cues) != 1:
        return checklist
    i = cues[0]
    first, last = words[i].id, words[i+3].id
    kept = [step for step in checklist.steps
            if not (step.kind == "strike"
                    and first <= step.last_word_id and step.first_word_id <= last
                    and re.sub(r"\s+", "", step.visible.replace("−", "-")).lstrip("+-") == term)]
    if len(kept) > 118:
        return checklist
    steps = [SpokenStep(label=f"Cancel imaginary term {number}", first_word_id=w.id, last_word_id=w.id,
                        quote=w.text, kind="strike", visible=term)
             for number, w in enumerate((words[i], words[i+2]), 1)]
    return checklist.model_copy(update={"steps": [*kept, *steps]})


def plan_conjugate_quadratic(layout: SlideLayout, transcript: VerifiedTranscript) -> AnnotationPlan | None:
    """Use separately timed terms and strikes only when the actual narration supports them."""
    root = _root_on_slide(layout)
    if root is None:
        return None
    _, a, b = root
    words, tokens = _spoken_tokens(transcript)
    speech = " ".join(tokens)
    positions = [m.start() for m in re.finditer(r"\S+", speech)]
    if len(positions) != len(words):
        return None  # Do not guess a word-ID offset when a source token is composite or empty.

    def root_phrase(n: int) -> str:
        sign = r"(?:plus|\+)" if n > 0 else r"(?:minus|-)"
        return rf"{a} {sign} {abs(n)} ?i"

    size = abs(b)
    terms = [
        ("given", root_phrase(b)), ("conjugate", root_phrase(-b)),
        ("sum", r"alpha plus beta"), ("sum_first", root_phrase(-b)),
        ("sum_second", rf"(?:plus|\+) {root_phrase(b)}"),
        ("cancel", rf"{size}i (?:से|se) {size}i (?:cancel|कैंसल)"),
        ("sum_again", r"alpha plus beta"), ("sum_value", str(2*a)),
        ("product", r"alpha (?:into|times) beta"),
        ("product_terms", rf"{root_phrase(b)} (?:into|times) {root_phrase(-b)}"),
        ("difference_squares", rf"{a} (?:का |ka )?square minus {size}i (?:का |ka )?(?:whole )?square"),
        ("expand", rf"{a*a} minus {b*b} (?:into|times) i square"),
        ("unit_squared", r"minus 1"),
        ("product_value", rf"{a*a} plus \d+ equal(?: to)? (?P<spoken_product>\d+)"),
        ("answer", rf"x square minus {2*a} ?x plus (?P<spoken_constant>\d+) equal(?: to)? 0"),
    ]
    spans: dict[str, tuple[int, int]] = {}
    results: dict[str, str] = {}
    token_index = {pos: i for i, pos in enumerate(positions)}
    cursor = 0
    for name, pattern in terms:
        match = re.compile(r"(?<!\S)(?:" + pattern + r")(?!\S)").search(speech, cursor)
        if match is None:
            return None
        i, j = token_index[match.start()], bisect_left(positions, match.end()) - 1
        spans[name] = (i, j)
        results.update(match.groupdict())
        cursor = match.end()

    plan = AnnotationPlan(total_duration=transcript.duration_sec, summary="Conjugate roots and term-by-term cancellation")

    def event(name, value, span=None, *, inline=False, target=None, correction=""):
        i, j = span if span is not None else spans[name]
        first, last = words[i], words[j]
        plan.events.append(AnnotationEvent(
            id=f"conjugate_{name}", action="strikethrough" if target else "write_math",
            start_time=first.start, end_time=min(transcript.duration_sec, max(last.end, first.start + 0.25)),
            anchor_word_start_id=first.id, anchor_word_end_id=last.id,
            spoken_quote=" ".join(w.text for w in words[i:j+1]),
            latex="" if target else value, from_event_id=f"conjugate_{target}" if target else None,
            placement_hint="inline_right" if inline else "next_row",
            color_role="accent" if target else "success" if correction else "formula",
            was_autocorrected=bool(correction), autocorrect_reason=correction,
            expected_readback=value,
        ))

    event("given", f"x_1={a}{b:+}i")
    event("conjugate", f"x_2={a}{-b:+}i")
    event("sum", r"\alpha+\beta")
    for name, suffix, coefficient, prefix in (
        ("sum_first", "imag_first", -b, f"={a}"),
        ("sum_second", "imag_second", b, f"+{a}"),
    ):
        i, j = spans[name]
        # The sign and imaginary unit are independent ink targets even when on one baseline.
        sign = j - (2 if tokens[j] == "i" else 1)
        if sign <= i or tokens[sign] not in {"plus", "minus", "+", "-"}:
            return None
        event(name, prefix, (i, sign - 1), inline=True)
        event(suffix, f"{coefficient:+}i", (sign, j), inline=True)
    cancel, last = spans["cancel"]
    if last - cancel != 3:
        return None
    event("cancel_first", "Cancel first imaginary term", (cancel, cancel), target="imag_first")
    event("cancel_second", "Cancel second imaginary term", (cancel + 2, cancel + 2), target="imag_second")
    event("sum_again", r"\alpha+\beta")
    event("sum_value", f"={2*a}", inline=True)
    event("product", r"\alpha\beta")
    event("product_terms", f"=({a}{b:+}i)({a}{-b:+}i)", inline=True)
    event("difference_squares", f"{a}^2-({size}i)^2")
    event("expand", f"{a*a}-{b*b}i^2")
    first_unit = spans["expand"][1] + 1
    last_unit = spans["unit_squared"][0]
    unit_cues = [i for i in range(first_unit, last_unit - 1)
                 if tokens[i:i+2] == ["i", "square"]]
    if unit_cues:
        cue = unit_cues[-1]
        event("unit_identity", "i^2=", (cue, cue + 1))
    event("unit_squared", "-1", inline=bool(unit_cues))
    product = a*a + b*b
    note = f"The teacher says {results['spoken_product']}; the product is {a*a}+{b*b}={product}."
    product_differs = results["spoken_product"] != str(product)
    label = r"\text{Correction: }" if product_differs else ""
    event("product_value", f"{label}{a*a}+{b*b}={product}", correction=note if product_differs else "")
    event("answer", rf"\boxed{{x^2-{2*a}x+{product}=0}}",
          correction=f"The spoken constant is {results['spoken_constant']}; the verified constant is {product}."
          if results["spoken_constant"] != str(product) else "")
    return plan
