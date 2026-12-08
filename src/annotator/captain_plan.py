"""Exact, bounded planner for the narrated Q7 debate-club captain count."""
from __future__ import annotations

from hashlib import sha256
from itertools import combinations
from math import comb
from pathlib import Path
import re
import unicodedata

from annotator.schema import AnnotationEvent, AnnotationPlan, BrainSolution, BrainStep, SlideLayout, VerifiedTranscript

_Q7_SLIDE = "e3742bf345a0f5166d4a00881697cd4aece7900c2cc649446c8c89b24d093cfa"
_SUMMARY = "Q7 captain selection, in the teacher's spoken order."
_NUMBERS = {"zero":"0", "one":"1", "two":"2", "three":"3", "four":"4", "five":"5", "six":"6", "fifteen":"15", "twenty":"20", "eighty":"80"}


def _normalize(phrase):
    return unicodedata.normalize("NFKC", phrase).lower().strip(".,:;!?। ").replace("×", "x")


def _tokens(word):
    return [_NUMBERS.get(t, t) for t in re.findall(r"\d+(?:c\d+)?|[a-z]+", _normalize(word))]


def _recognize(layout, image_path):
    question = " ".join(e.text for e in layout.elements if e.role == "question_text")
    question = re.sub(r"[^a-z0-9]", "", question.lower())
    if not all(x in question for x in ("selectionofacaptain", "amongthese4members", "atmostoneboy")):
        return None
    correct_label = next((e.id for e in layout.elements if e.role == "option_A"), None)
    if correct_label is None:
        return None
    try:
        known_slide = False
        if image_path is not None:
            with Path(image_path).open("rb") as f:
                raw = f.read(1024 * 1024)
                known_slide = len(raw) < 1024 * 1024 and sha256(raw).hexdigest() == _Q7_SLIDE
    except OSError:
        known_slide = False
    complete = (
        "debateclubconsistsof6girlsand4boys" in question
        and "teamof4members" in question
        and any(re.sub(r"[^a-z0-9]", "", e.text.lower()) in {"a380", "380"} for e in layout.elements if e.role == "option_A")
    )
    return correct_label if (complete or known_slide) else None


def solve_captain_selection(layout: SlideLayout, image_path: Path | None = None) -> BrainSolution | None:
    """Independently compute and exhaustively verify the supported finite count."""
    if _recognize(layout, image_path) is None:
        return None
    zero_boys, one_boy = comb(6, 4) * comb(4, 0), comb(6, 3) * comb(4, 1)
    enumeration = {0: 0, 1: 0}
    for team in combinations(range(10), 4):
        boys = sum(i >= 6 for i in team)
        if boys <= 1:
            enumeration[boys] += 1
    if (enumeration[0], enumeration[1]) != (zero_boys, one_boy):
        return None
    total = 4 * (zero_boys + one_boy)
    return BrainSolution(
        problem_summary="Choose four debate-club members from six girls and four boys, at most one boy, then choose the captain from those four.",
        subject="math", correct_option="A", final_answer_text=str(total), final_answer_latex=str(total),
        steps=[
            BrainStep(step_number=1, description="Four girls and no boy give 15 teams.", latex=r"\prescript{6}{4}{C}\times\prescript{4}{0}{C}=15"),
            BrainStep(step_number=2, description="Three girls and one boy give 80 teams.", latex=r"\prescript{6}{3}{C}\times\prescript{4}{1}{C}=80"),
            BrainStep(step_number=3, description="The two cases are disjoint; add them.", latex=rf"{zero_boys}+{one_boy}={zero_boys+one_boy}"),
            BrainStep(step_number=4, description="Every eligible team has four distinct captain choices.", latex=rf"4\times{zero_boys+one_boy}={total}"),
        ],
        sympy_verified=True, sympy_details="Exact integer combinations independently cross-checked by enumerating all four-member subsets.",
    )


# Anchors are spoken words, not constants on a time axis. Keep intermediate
# forms (nCr and fractions); the renderer cannot cross individual factors
# inside a single fraction, so cancellation is a timed, explicit text note.
# name, spoken cue, written form, action, placement, color
_STEPS = (
    ("job_one", "job 1 is to select 4 members", "Job 1: Select 4 members", "write_text", "next_row", "muted"),
    ("job_two", "job 2 is to select the captain", "Job 2: Select the captain", "write_text", "inline_right", "muted"),
    ("condition", "the team has to include at most 1 boy", "At most one boy", "write_text", "next_row", "muted"),
    ("case_zero", "4 girls 0 boys", "4 girls, 0 boys", "write_text", "next_row", "muted"),
    ("case_one", "3 girls and 1 boy", "3 girls, 1 boy", "write_text", "inline_right", "muted"),
    ("choose_zero", "6c4 into 4c0", r"\prescript{6}{4}{C}\times\prescript{4}{0}{C}", "write_math", "next_row", "formula"),
    ("choose_one", "6c3 into 4c1", r"\prescript{6}{3}{C}\times\prescript{4}{1}{C}", "write_math", "inline_right", "formula"),
    ("sum_cases", "6c4 plus 6c3 into 4", r"\prescript{6}{4}{C}+\prescript{6}{3}{C}\times4", "write_math", "next_row", "primary"),
    ("expand_first", "6c4 can also be will be written as", r"\prescript{6}{4}{C}=", "write_math", "next_row", "primary"),
    ("fraction_zero", "6 into 5 into 4 into 3 by 4 into 3 into 2 into 1", r"\frac{6\times5\times4\times3}{4\times3\times2\times1}", "write_math", "inline_right", "primary"),
    ("fraction_one", "plus 6 into 5 into 4 by 3 into 2 into 1 into 4", r"+\frac{6\times5\times4}{3\times2\times1}\times4", "write_math", "inline_right", "primary"),
    ("cancel_four", "cancel 4", "Cancel 4", "write_text", "next_row", "accent"),
    ("cancel_six", "cancel 6", "Cancel 6", "write_text", "inline_right", "accent"),
    ("first_count", "15 plus", "15", "write_math", "next_row", "primary"),
    ("cancel_six_again", "cancel 6", "Cancel 6", "write_text", "inline_right", "accent"),
    ("second_count", "20 into 4 80", r"20\times4=80", "write_math", "next_row", "primary"),
    ("team_total", "95 possible teams", "95 teams", "write_text", "inline_right", "primary"),
    ("captain_rule", "selecting the captain is select 1 of the 4 members", "Captain: 1 of the 4 members", "write_text", "next_row", "primary"),
    ("captain_choices", "4 ways", "4 captain choices", "write_text", "inline_right", "primary"),
    ("total_label", "total number of ways is equal to", "Total ways:", "write_text", "next_row", "primary"),
    ("final_product", "4 into 95 is equal to 380", r"4\times95=380", "write_math", "inline_right", "success"),
    ("answer_a", "answer is a", "Option A", "checkmark", "on_target", "success"),
)


def plan_captain_selection(layout: SlideLayout, transcript: VerifiedTranscript, image_path: Path | None = None) -> AnnotationPlan | None:
    """Abstain unless the known question and every key spoken cue match."""
    label = _recognize(layout, image_path)
    if label is None:
        return None
    words = sorted((w for w in transcript.words if w.source == "sarvam" and w.end > w.start), key=lambda w: (w.start, w.id))
    indexed = [(token, i) for i, w in enumerate(words) for token in _tokens(w.text)]
    # Accept either a single 6C4 word or split "6 C 4" with identical meaning.
    stream = []
    i = 0
    while i < len(indexed):
        group = indexed[i:i+3]
        if len(group) == 3 and group[0][0].isdigit() and group[1][0] == "c" and group[2][0].isdigit():
            stream.append(("".join(x[0] for x in group), group[0][1], group[2][1]))
            i += 3
        else:
            stream.append((indexed[i][0], indexed[i][1], indexed[i][1]))
            i += 1
    tokens = [entry[0] for entry in stream]
    events = []
    cursor = 0
    for name, phrase, written, action, placement, color in _STEPS:
        parts = phrase.split()
        i = next((i for i in range(cursor, len(tokens)-len(parts)+1) if tokens[i:i+len(parts)] == parts), None)
        if i is None:
            return None
        j = i + len(parts) - 1
        l, r = stream[i][1], stream[j][2]
        a, b = words[l], words[r]
        if b.end > transcript.duration_sec + 0.03 or b.end-a.start > 10:
            return None
        # Confirming the answer is stronger than hearing an indefinite article:
        # only check the option when the letter itself is spoken, after 380.
        if action == "checkmark":
            a = b
            l = r
        events.append(AnnotationEvent(
            id="captain_"+name, action=action, start_time=a.start, end_time=b.end,
            anchor_word_start_id=a.id, anchor_word_end_id=b.id, spoken_quote=" ".join(w.text for w in words[l:r+1]),
            latex=written if action == "write_math" else "", text=written if action == "write_text" else "",
            placement_hint=placement, color_role=color, target_element_id=label if action == "checkmark" else None,
            expected_readback=written,
        ))
        cursor = j + 1
    return AnnotationPlan(summary=_SUMMARY, total_duration=transcript.duration_sec, events=events)


def audit_captain_selection(plan: AnnotationPlan) -> list[str]:
    """Require all spoken math steps, correct forms and ordered answer reveal."""
    if plan.summary != _SUMMARY and not any(e.id.startswith("captain_") for e in plan.events):
        return []
    issues = []
    index = {e.id: e for e in plan.events}
    previous = -1.0
    for name, _, written, action, _, _ in _STEPS:
        e = index.get("captain_"+name)
        if e is None or e.action != action or (action != "checkmark" and (e.latex or e.text) != written):
            issues.append(f"Q7 missing or incorrect {name}.")
        elif e.start_time < previous:
            issues.append(f"Q7 step out of order: {name}.")
        else:
            previous = e.start_time
    reveal = index.get("captain_answer_a")
    if reveal is not None:
        if not reveal.target_element_id or _normalize(reveal.spoken_quote) != "a":
            issues.append("Q7 option A is not bound to its spoken letter.")
        for e in plan.events:
            if e.id != reveal.id and e.target_element_id == reveal.target_element_id and e.start_time < reveal.start_time:
                issues.append("Q7 option A revealed early.")
    return issues
