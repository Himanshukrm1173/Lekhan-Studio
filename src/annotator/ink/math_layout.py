"""Recursive 2D LaTeX-subset math parser & layout engine emitting InkStrokes."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Union

from annotator.ink.glyphs import InkStroke, text_to_ink_strokes
from annotator.schema import BBox


# ---------------------------------------------------------------------------
# Math AST Nodes
# ---------------------------------------------------------------------------

@dataclass
class MSeq:
    items: list["MathNode"]


@dataclass
class MText:
    text: str
    italic: bool = False


@dataclass
class MFrac:
    num: "MathNode"
    den: "MathNode"


@dataclass
class MSqrt:
    inner: "MathNode"
    index: "MathNode | None" = None


@dataclass
class MScript:
    base: "MathNode"
    sup: "MathNode | None" = None
    sub: "MathNode | None" = None
    left: bool = False


@dataclass
class MAccent:
    inner: "MathNode"
    kind: str  # "vec" | "bar" | "hat"


@dataclass
class MBox:
    inner: "MathNode"


MathNode = Union[MSeq, MText, MFrac, MSqrt, MScript, MAccent, MBox]


_CMD_TO_SYMBOL: dict[str, str] = {
    "Rightarrow": "⇒",
    "implies": "⇒",
    "rightarrow": "→",
    "to": "→",
    "leftrightarrow": "↔",
    "times": "×",
    "cdot": "·",
    "div": "÷",
    "pm": "±",
    "ne": "≠",
    "neq": "≠",
    "le": "≤",
    "leq": "≤",
    "ge": "≥",
    "geq": "≥",
    "approx": "≈",
    "infty": "∞",
    "propto": "∝",
    "int": "∫",
    "sum": "∑",
    "Delta": "Δ",
    "Sigma": "Σ",
    "Omega": "Ω",
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "theta": "θ",
    "lambda": "λ",
    "mu": "μ",
    "pi": "π",
    "sigma": "σ",
    "omega": "ω",
    "circ": "°",
    "degree": "°",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "cot": "cot",
    "sec": "sec",
    "csc": "csc",
    "log": "log",
    "ln": "ln",
    "lim": "lim",
    "quad": "  ",
    " ": " ",
    ",": " ",
    ";": " ",
}


class _LatexParser:
    def __init__(self, src: str) -> None:
        self.s = src.replace("−", "-").strip()
        self.i = 0
        self.n = len(self.s)

    def parse(self) -> MathNode:
        return self._parse_seq(stop_chars=set())

    def _skip_ws(self) -> None:
        while self.i < self.n and self.s[self.i] in " \t\n\r":
            self.i += 1

    def _parse_group_or_atom(self) -> MathNode:
        self._skip_ws()
        if self.i >= self.n:
            return MSeq([])
        ch = self.s[self.i]
        if ch == "{":
            self.i += 1
            node = self._parse_seq(stop_chars={"}"})
            if self.i < self.n and self.s[self.i] == "}":
                self.i += 1
            return node
        if ch == "\\":
            return self._parse_command()
        self.i += 1
        return MText(ch, italic=(ch.isalpha()))

    def _parse_command(self) -> MathNode:
        self.i += 1  # skip '\'
        if self.i >= self.n:
            return MText("")
        if not self.s[self.i].isalpha():
            ch = self.s[self.i]
            self.i += 1
            if ch in "{}$%&_":
                return MText(ch)
            return MText(_CMD_TO_SYMBOL.get(ch, ch))

        start = self.i
        while self.i < self.n and self.s[self.i].isalpha():
            self.i += 1
        cmd = self.s[start:self.i]

        if cmd in ("left", "right"):
            return self._parse_group_or_atom()
        if cmd == "prescript":
            sup = self._parse_group_or_atom()
            sub = self._parse_group_or_atom()
            return MScript(base=self._parse_group_or_atom(), sup=sup, sub=sub, left=True)
        if cmd == "frac":
            num = self._parse_group_or_atom()
            den = self._parse_group_or_atom()
            return MFrac(num=num, den=den)
        if cmd == "sqrt":
            index = None
            self._skip_ws()
            if self.i < self.n and self.s[self.i] == "[":
                end_br = self.s.find("]", self.i)
                if end_br != -1:
                    # The index changes the expression, so it must be visible.
                    index = MText(self.s[self.i + 1:end_br].strip())
                    self.i = end_br + 1
            inner = self._parse_group_or_atom()
            return MSqrt(inner=inner, index=index)
        if cmd in ("vec", "bar", "hat"):
            inner = self._parse_group_or_atom()
            return MAccent(inner=inner, kind=cmd)
        if cmd == "boxed":
            inner = self._parse_group_or_atom()
            return MBox(inner=inner)
        if cmd in ("text", "mathrm", "mathbf", "operatorname"):
            self._skip_ws()
            if self.i < self.n and self.s[self.i] == "{":
                self.i += 1
                t_start = self.i
                depth = 1
                while self.i < self.n and depth > 0:
                    if self.s[self.i] == "{":
                        depth += 1
                    elif self.s[self.i] == "}":
                        depth -= 1
                    self.i += 1
                raw_txt = self.s[t_start : self.i - 1]
                return MText(raw_txt, italic=False)
            return MText("")

        sym = _CMD_TO_SYMBOL.get(cmd, cmd)
        return MText(sym, italic=False)

    def _parse_seq(self, stop_chars: set[str]) -> MathNode:
        items: list[MathNode] = []
        while self.i < self.n:
            ch = self.s[self.i]
            if ch in stop_chars:
                break
            if ch == "$":
                self.i += 1
                continue
            if ch == " ":
                self.i += 1
                if items and not (isinstance(items[-1], MText) and items[-1].text.endswith(" ")):
                    items.append(MText(" "))
                continue
            if ch in ("^", "_"):
                op = ch
                self.i += 1
                arg = self._parse_group_or_atom()
                base = items.pop() if items else MText("")
                if isinstance(base, MScript):
                    if op == "^":
                        base.sup = arg
                    else:
                        base.sub = arg
                    items.append(base)
                else:
                    items.append(MScript(base=base, sup=arg if op == "^" else None, sub=arg if op == "_" else None))
                continue

            # Handle '=>' shorthand
            if ch == "=" and self.i + 1 < self.n and self.s[self.i + 1] == ">":
                self.i += 2
                items.append(MText(" ⇒ "))
                continue

            atom = self._parse_group_or_atom()
            items.append(atom)

        # Merge adjacent space/operator padding cleanly
        return MSeq(items)


def parse_math_latex(latex: str) -> MathNode:
    return _LatexParser(latex).parse()


# ---------------------------------------------------------------------------
# 2D Box Layout & Stroke Emission
# ---------------------------------------------------------------------------

@dataclass
class _BoxedStrokes:
    strokes: list[InkStroke]
    width: float
    ascent: float   # distance above baseline (positive)
    descent: float  # distance below baseline (positive)


def _shift_strokes(strokes: list[InkStroke], dx: float, dy: float) -> list[InkStroke]:
    shifted: list[InkStroke] = []
    for st in strokes:
        new_pts = [(px + dx, py + dy) for px, py in st.points]
        shifted.append(
            InkStroke(
                points=new_pts,
                color=st.color,
                width=st.width,
                alpha=st.alpha,
                is_highlighter=st.is_highlighter,
                dashed=st.dashed,
                event_id=st.event_id,
                fraction_part=st.fraction_part,
                math_glyph=st.math_glyph,
            )
        )
    return shifted


def _layout_node(
    node: MathNode,
    font_size: float,
    color: str,
    stroke_width: float,
    rng: random.Random,
    event_id: str,
) -> _BoxedStrokes:
    if isinstance(node, MText):
        if not node.text:
            return _BoxedStrokes([], 0.0, font_size * 0.7, font_size * 0.15)
        st, bbox, end_x = text_to_ink_strokes(
            node.text,
            x=0.0,
            y_baseline=0.0,
            font_size=font_size,
            color=color,
            stroke_width=stroke_width,
            italic_single_letters=node.italic,
            seed=rng.randint(1, 100000),
            event_id=event_id,
        )
        for stroke in st:
            stroke.math_glyph = node.text
        w = max(end_x, bbox.x2)
        asc = max(font_size * 0.72, -bbox.y1)
        desc = max(font_size * 0.18, bbox.y2)
        return _BoxedStrokes(st, w, asc, desc)

    if isinstance(node, MSeq):
        cx = 0.0
        all_st: list[InkStroke] = []
        max_asc = font_size * 0.72
        max_desc = font_size * 0.18
        for item in node.items:
            sub = _layout_node(item, font_size, color, stroke_width, rng, event_id)
            all_st.extend(_shift_strokes(sub.strokes, cx, 0.0))
            cx += sub.width
            max_asc = max(max_asc, sub.ascent)
            max_desc = max(max_desc, sub.descent)
        return _BoxedStrokes(all_st, cx, max_asc, max_desc)

    if isinstance(node, MScript):
        base_box = _layout_node(node.base, font_size, color, stroke_width, rng, event_id)
        all_st = list(base_box.strokes)
        sub_fs = font_size * 0.62
        sub_sw = max(1.4, stroke_width * 0.80)
        extra_w = 0.0
        max_asc = base_box.ascent
        max_desc = base_box.descent

        if node.left and node.sup is not None and node.sub is not None:
            sup = _layout_node(node.sup, sub_fs, color, sub_sw, rng, event_id)
            sub = _layout_node(node.sub, sub_fs, color, sub_sw, rng, event_id)
            column = max(sup.width, sub.width)
            sup_y = -font_size * 0.49
            sub_y = font_size * 0.36
            gap = font_size * 0.08
            # Stroke order matches spoken n, C/P, r; both numbers stay left.
            strokes = [*_shift_strokes(sup.strokes, column - sup.width, sup_y),
                       *_shift_strokes(base_box.strokes, column + gap, 0),
                       *_shift_strokes(sub.strokes, column - sub.width, sub_y)]
            return _BoxedStrokes(strokes, column + gap + base_box.width,
                                 max(max_asc, sup.ascent - sup_y),
                                 max(max_desc, sub.descent + sub_y))

        if node.sup is not None:
            sup_box = _layout_node(node.sup, sub_fs, color, sub_sw, rng, event_id)
            sup_y = -max(base_box.ascent * 0.56, font_size * 0.44)
            all_st.extend(_shift_strokes(sup_box.strokes, base_box.width + font_size * 0.03, sup_y))
            extra_w = max(extra_w, sup_box.width + font_size * 0.06)
            max_asc = max(max_asc, -sup_y + sup_box.ascent)

        if node.sub is not None:
            sub_box = _layout_node(node.sub, sub_fs, color, sub_sw, rng, event_id)
            sub_y = font_size * 0.24
            all_st.extend(_shift_strokes(sub_box.strokes, base_box.width + font_size * 0.03, sub_y))
            extra_w = max(extra_w, sub_box.width + font_size * 0.06)
            max_desc = max(max_desc, sub_y + sub_box.descent)

        return _BoxedStrokes(all_st, base_box.width + extra_w, max_asc, max_desc)

    if isinstance(node, MFrac):
        sub_fs = font_size * 0.80
        sub_sw = max(1.6, stroke_width * 0.88)
        num_box = _layout_node(node.num, sub_fs, color, sub_sw, rng, event_id)
        den_box = _layout_node(node.den, sub_fs, color, sub_sw, rng, event_id)
        for stroke in num_box.strokes:
            stroke.fraction_part = "numerator"
        for stroke in den_box.strokes:
            stroke.fraction_part = "denominator"
        pad_x = font_size * 0.14
        bar_w = max(num_box.width, den_box.width) + 2 * pad_x
        mid_y = -font_size * 0.30
        gap = font_size * 0.14

        num_x = (bar_w - num_box.width) / 2.0
        num_y = mid_y - gap - num_box.descent
        den_x = (bar_w - den_box.width) / 2.0
        den_y = mid_y + gap + den_box.ascent

        all_st = []
        all_st.extend(_shift_strokes(num_box.strokes, num_x, num_y))
        # Hand-drawn vinculum bar drawn left -> right with slight organic bow
        bar_mid_y = mid_y + rng.uniform(-1.2, 1.2)
        bar_stroke = InkStroke(
            points=[
                (0.0, mid_y + rng.uniform(-0.8, 0.8)),
                (bar_w * 0.5, bar_mid_y),
                (bar_w, mid_y + rng.uniform(-0.8, 0.8)),
            ],
            color=color,
            width=max(1.8, stroke_width * 0.92),
            event_id=event_id,
        )
        all_st.append(bar_stroke)
        all_st.extend(_shift_strokes(den_box.strokes, den_x, den_y))

        asc = max(font_size * 0.72, -num_y + num_box.ascent)
        desc = max(font_size * 0.18, den_y + den_box.descent)
        return _BoxedStrokes(all_st, bar_w + font_size * 0.08, asc, desc)

    if isinstance(node, MSqrt):
        inner = _layout_node(node.inner, font_size, color, stroke_width, rng, event_id)
        rad_w = font_size * 0.52
        top_pad = font_size * 0.16
        right_pad = font_size * 0.12
        top_y = -(inner.ascent + top_pad)
        bot_y = max(inner.descent * 0.75, font_size * 0.12)
        mid_y = top_y + (bot_y - top_y) * 0.55

        # Continuous hand-drawn radical: tiny tick -> dip down -> sweep up-right -> horizontal overbar
        rad_pts = [
            (0.0, mid_y),
            (rad_w * 0.25, mid_y - font_size * 0.06),
            (rad_w * 0.55, bot_y),
            (rad_w * 0.95, top_y),
            (rad_w + inner.width * 0.5, top_y + rng.uniform(-1.2, 1.2)),
            (rad_w + inner.width + right_pad, top_y + rng.uniform(-0.8, 0.8)),
        ]
        rad_stroke = InkStroke(points=rad_pts, color=color, width=stroke_width, event_id=event_id)
        all_st = [rad_stroke] + _shift_strokes(inner.strokes, rad_w + font_size * 0.04, 0.0)
        width = rad_w + inner.width + right_pad + font_size * 0.06
        ascent = max(inner.ascent + top_pad + 4.0, -top_y + 4.0)
        if node.index is not None:
            idx = _layout_node(node.index, font_size * 0.56, color,
                               max(1.2, stroke_width * 0.72), rng, event_id)
            inset = idx.width + font_size * 0.035
            y = mid_y - font_size * 0.16
            all_st = _shift_strokes(idx.strokes, 0, y) + _shift_strokes(all_st, inset, 0)
            width += inset
            ascent = max(ascent, idx.ascent - y)
        return _BoxedStrokes(all_st, width, ascent, max(inner.descent, bot_y + 2.0))

    if isinstance(node, MAccent):
        inner = _layout_node(node.inner, font_size, color, stroke_width, rng, event_id)
        top_y = -(inner.ascent + font_size * 0.16)
        w = max(inner.width, font_size * 0.35)
        all_st = list(inner.strokes)
        if node.kind == "vec":
            all_st.append(
                InkStroke(
                    points=[(0.0, top_y), (w, top_y)],
                    color=color,
                    width=max(1.5, stroke_width * 0.8),
                    event_id=event_id,
                )
            )
            all_st.append(
                InkStroke(
                    points=[(w - font_size * 0.14, top_y - font_size * 0.09), (w, top_y), (w - font_size * 0.14, top_y + font_size * 0.09)],
                    color=color,
                    width=max(1.5, stroke_width * 0.8),
                    event_id=event_id,
                )
            )
        elif node.kind == "hat":
            all_st.append(
                InkStroke(
                    points=[(w * 0.15, top_y + font_size * 0.08), (w * 0.5, top_y - font_size * 0.08), (w * 0.85, top_y + font_size * 0.08)],
                    color=color,
                    width=max(1.5, stroke_width * 0.8),
                    event_id=event_id,
                )
            )
        else:
            all_st.append(
                InkStroke(
                    points=[(0.0, top_y), (w, top_y)],
                    color=color,
                    width=max(1.5, stroke_width * 0.8),
                    event_id=event_id,
                )
            )
        return _BoxedStrokes(all_st, inner.width, -top_y + font_size * 0.12, inner.descent)

    if isinstance(node, MBox):
        inner = _layout_node(node.inner, font_size, color, stroke_width, rng, event_id)
        pad_x = font_size * 0.36
        pad_y = font_size * 0.28
        x1 = 0.0
        x2 = inner.width + 2 * pad_x
        y1 = -(inner.ascent + pad_y)
        y2 = inner.descent + pad_y
        all_st = _shift_strokes(inner.strokes, pad_x, 0.0)
        # Hand-drawn 4 separate slightly bowed strokes for crisp corners (like real stylus boxing!)
        corners = [
            (x1 + rng.uniform(-1.2, 1.2), y1 + rng.uniform(-1.2, 1.2)),
            (x2 + rng.uniform(-1.2, 1.2), y1 + rng.uniform(-1.2, 1.2)),
            (x2 + rng.uniform(-1.2, 1.2), y2 + rng.uniform(-1.2, 1.2)),
            (x1 + rng.uniform(-1.2, 1.2), y2 + rng.uniform(-1.2, 1.2)),
        ]
        for k in range(4):
            a = corners[k]
            b = corners[(k + 1) % 4]
            mid = ((a[0] + b[0]) * 0.5 + rng.uniform(-1.0, 1.0), (a[1] + b[1]) * 0.5 + rng.uniform(-1.0, 1.0))
            all_st.append(InkStroke(points=[a, mid, b], color=color, width=stroke_width * 1.05, event_id=event_id))
        return _BoxedStrokes(all_st, x2 + font_size * 0.12, -y1 + 5.0, y2 + 5.0)

    return _BoxedStrokes([], 0.0, font_size * 0.7, font_size * 0.15)


def layout_math_expression(
    latex: str,
    x: float,
    y_baseline: float,
    font_size: float,
    color: str,
    stroke_width: float,
    seed: int = 101,
    event_id: str = "",
) -> tuple[list[InkStroke], BBox]:
    """Parse LaTeX math expression and emit positioned InkStrokes + bounding box."""
    ast = parse_math_latex(latex)
    rng = random.Random(seed)
    boxed = _layout_node(ast, font_size, color, stroke_width, rng, event_id)
    strokes = _shift_strokes(boxed.strokes, x, y_baseline)
    bbox = BBox(
        x1=x - stroke_width,
        y1=y_baseline - boxed.ascent - stroke_width,
        x2=x + max(boxed.width, 4.0) + stroke_width,
        y2=y_baseline + boxed.descent + stroke_width,
    )
    return strokes, bbox
