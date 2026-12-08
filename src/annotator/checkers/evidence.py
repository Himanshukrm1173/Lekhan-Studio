"""Evidence gate: staff should not mistake a timed plan for verified visible writing."""
from __future__ import annotations
import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher

WRITING = {"write_math", "write_text", "side_note", "strikethrough"}

def _math(t):
    return re.sub(r"[\s\\{}]","",unicodedata.normalize("NFKC",t).lower().replace("−","-"))

def _words(t):
    return re.findall(r"\w+", unicodedata.normalize("NFKC",t).lower())

_SMALL_NUMBERS = {
    name: n for n, name in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    )
}
_TENS = {name: n * 10 for n, name in enumerate(
    "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()
) if n >= 2}


def _integer_speech(value):
    if value.isdigit():
        return int(value)
    words = value.split()
    if len(words) == 1:
        return _SMALL_NUMBERS.get(words[0], _TENS.get(words[0]))
    if len(words) == 2 and words[0] in _TENS and words[1] in _SMALL_NUMBERS:
        return _TENS[words[0]] + _SMALL_NUMBERS[words[1]]
    return None


def _fraction_was_written_as_decimal(quote, written):
    """Catch plain spoken fractions converted to decimals; do not rewrite the video."""
    mention = unicodedata.normalize("NFKC", quote).lower().strip(" .,:;।!?")
    mention = re.sub(r"^(?:the |your )?(?:answer|value|result) (?:will be|is|equals?) ", "", mention)
    mention = mention.replace("-", " ")
    match = re.fullmatch(r"([a-z0-9 ]+)\s*(?:/|\bby\b|\bover\b)\s*([a-z0-9 ]+)", mention)
    if not match:
        return False
    num, den = (_integer_speech(part.strip()) for part in match.groups())
    if num is None or not den:
        return False
    result = written.strip()
    if result.startswith(r"\boxed{") and result.endswith("}"):
        result = result[7:-1]
    result = result.rsplit("=", 1)[-1].strip()
    return bool(re.fullmatch(r"[+-]?\d+\.\d+", result))


def audit_plan_evidence(plan, brain, transcript, *, strict_coverage=True):
    by_id={w.id:w for w in transcript.words if w.source!="interpolated" and w.end>w.start}
    ordered_words = sorted(by_id.values(), key=lambda w: w.start)
    watched=[(s.step_number,_math(s.latex)) for s in brain.steps if len(_math(s.latex))>=5]
    first_conclusion=min((s.start for s in transcript.segments if s.intent=="conclude_answer"),default=None)
    seen=set(); highest=0; issues=[]; written=[]
    for e in sorted(plan.events,key=lambda e:e.start_time):
        if e.action not in WRITING | {"checkmark"}:
            continue
        if _fraction_was_written_as_decimal(e.spoken_quote, e.latex or e.text):
            issues.append(f"{e.id}: a spoken fraction was written as a decimal.")
        if e.was_autocorrected:
            issues.append(f"{e.id}: silently changes spoken math; preserve narration and flag the discrepancy separately.")
        a,b=by_id.get(e.anchor_word_start_id),by_id.get(e.anchor_word_end_id)
        if not a or not b or b.start < a.start:
            issues.append(f"{e.id}: no reliable spoken timing evidence.")
        else:
            quote=_words(e.spoken_quote)
            heard=_words(" ".join(w.text for w in ordered_words
                                  if a.start <= w.start <= b.start))
            if not quote or SequenceMatcher(None, heard, quote, autojunk=False).ratio() < 0.70:
                issues.append(f"{e.id}: spoken quote does not match its audio window.")
            elif e.action in {"write_math", "write_text", "strikethrough"}:
                written.append((a.start, b.end))
        if first_conclusion is not None and e.start_time<first_conclusion-0.6 and (
           e.action=="checkmark" or (e.latex and _math(e.latex)==_math(brain.final_answer_latex))):
            issues.append(f"{e.id}: gives away the conclusion before it is spoken.")
        if e.action=="write_math":
            line=_math(e.latex)
            for number,expr in watched:
                if number not in seen and (expr==line or expr in line):
                    if number<highest:
                        issues.append(f"{e.id}: writes derivation step {number} after step {highest}.")
                    seen.add(number); highest=max(highest,number)
    if strict_coverage and brain.subject == "math":
        for s in transcript.segments:
            if s.intent not in {"state_formula", "substitute_values", "calculate_step", "self_correction"}:
                continue
            if not any(min(end, s.end) > max(start, s.start) for start, end in written):
                issues.append(f"Spoken math at {s.start:.2f}s has no word-anchored writing.")
    return list(dict.fromkeys(issues))

def audit_visible_ink(plan,scene,tolerance_ms):
    by_event=defaultdict(list)
    for st in scene.strokes:
        if st.total_length>0 and st.alpha>0:
            by_event[st.event_id].append(st)
    issues=[]
    for e in plan.events:
        if e.action not in WRITING | {"checkmark"}:
            continue
        strokes=by_event[e.id]
        if not strokes:
            issues.append(f"{e.id}: failed to produce visible strokes.")
        elif abs(min(s.start_time for s in strokes)-e.start_time)*1000 > tolerance_ms+35:
            issues.append(f"{e.id}: rendered ink starts outside timing tolerance.")
    return issues
