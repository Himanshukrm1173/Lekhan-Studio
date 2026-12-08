"""Parse a deliberately small math grammar without evaluating Python source."""
from __future__ import annotations

import ast
import re

import sympy as sp


_FUNCS = {
    name: getattr(sp, name) for name in (
        "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "log", "exp", "Abs"
    )
}
_FUNCS.update(ln=sp.log, abs=sp.Abs)
_CONSTANTS = {"pi": sp.pi, "E": sp.E, "e": sp.E}
_SYMBOL = re.compile(r"[A-Za-z](?:_[A-Za-z0-9]{1,8})?|theta|alpha|beta|gamma|delta|omega|phi")
_TOKENS = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)|[A-Za-z][A-Za-z0-9_]*|\*\*|[()+*/=,\-]|\s+")
_NUMBER = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)\Z")


def parse_math(text: str, *, allow_equation: bool = True) -> sp.Basic | None:
    if not text or len(text) > 512:
        return None
    text = text.translate(str.maketrans({"−": "-", "×": "*", "·": "*", "÷": "/", "^": "**"}))
    tokens = _TOKENS.findall(text)
    if "".join(tokens) != text or len(tokens) > 160:
        return None
    tokens = [tok for tok in tokens if not tok.isspace()]
    normalized = []
    for i, token in enumerate(tokens):
        prev = tokens[i - 1] if i else ""
        if prev and (prev == ")" or _NUMBER.fullmatch(prev) or prev[0].isalpha()):
            if token == "(" and prev not in _FUNCS and prev not in {"Eq", "Rational", "diff"}:
                if prev == ")" or _NUMBER.fullmatch(prev) or _SYMBOL.fullmatch(prev) or prev in _CONSTANTS:
                    normalized.append("*")
            elif token[0].isalpha() or (prev == ")" and _NUMBER.fullmatch(token)):
                normalized.append("*")
        normalized.append(token)
    source = "".join(normalized)
    try:
        if "=" in source:
            if not allow_equation or source.count("=") != 1:
                return None
            source = "Eq(" + source.replace("=", ",") + ")"
        root = ast.parse(source, mode="eval").body
        if sum(1 for _ in ast.walk(root)) > 120:
            return None
        def build(node: ast.AST, depth: int = 0, top: bool = False):
            if depth > 16:
                raise ValueError("expression too deep")
            def sub(child):
                return build(child, depth + 1)
            if isinstance(node, ast.Constant):
                literal = ast.get_source_segment(source, node) or ""
                if type(node.value) not in (int, float) or len(literal) > 16 or not _NUMBER.fullmatch(literal):
                    raise ValueError("invalid number")
                return sp.Rational(literal), 1
            if isinstance(node, ast.Name):
                if node.id in _CONSTANTS:
                    return _CONSTANTS[node.id], 1
                if _SYMBOL.fullmatch(node.id):
                    return sp.Symbol(node.id), 1
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                arg, cost = sub(node.operand)
                return (-arg if isinstance(node.op, ast.USub) else arg), cost
            if isinstance(node, ast.BinOp):
                a, ac = sub(node.left)
                b, bc = sub(node.right)
                cost = ac + bc
                if isinstance(node.op, ast.Pow):
                    if not b.is_Integer or abs(b) > 32 or (not a.is_Atom and abs(b) > 4):
                        raise ValueError("unsupported exponent")
                    power = max(1, abs(int(b)))
                    cost = (ac * power if a.is_Atom else ac ** power) + bc
                    if cost <= 80:
                        return a**b, cost
                elif cost <= 80:
                    if isinstance(node.op, ast.Add):
                        return a + b, cost
                    if isinstance(node.op, ast.Sub):
                        return a - b, cost
                    if isinstance(node.op, ast.Mult):
                        return a * b, cost
                    if isinstance(node.op, ast.Div) and b != 0:
                        return a / b, cost
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
                name = node.func.id
                args = [sub(arg) for arg in node.args]
                values = [arg for arg, _ in args]
                cost = sum(weight for _, weight in args) + 3
                if cost <= 80 and name in _FUNCS and len(args) == 1:
                    return _FUNCS[name](*values), cost
                if cost <= 80 and name == "Eq" and top and allow_equation and len(args) == 2:
                    return sp.Eq(*values), cost
                if cost <= 80 and name == "Rational" and len(args) == 2 and all(arg.is_Integer for arg in values) and values[1] != 0:
                    return sp.Rational(*values), cost
                if name == "diff" and len(args) == 2 and isinstance(values[1], sp.Symbol) and cost <= 35:
                    polynomial = sp.Poly(values[0], values[1])
                    if polynomial.degree() <= 12:
                        return polynomial.diff().as_expr(), cost
            raise ValueError("unsupported math syntax")
        return build(root, top=True)[0]
    except (SyntaxError, TypeError, ValueError, ArithmeticError, RecursionError, sp.PolynomialError):
        return None
