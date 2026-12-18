"""Validate a single, unambiguous cancellation in an expanded product fraction."""
import re
from math import prod


def cancellable_factor(latex: str, requested: str | None) -> str | None:
    """Only cross out an isolated factor equal to the entire denominator."""
    if not requested or not re.fullmatch(r"[2-9]", requested):
        return None
    expr = re.sub(r"\s+", "", latex).replace(r"\times", "*")
    product = r"([1-9](?:\*[1-9]){0,8})"
    match = re.fullmatch(r"=?\\frac\{" + product + r"\}\{" + product + r"\}", expr)
    if not match or match[1].split("*").count(requested) != 1:
        return None
    return requested if prod(map(int, match[2].split("*"))) == int(requested) else None
