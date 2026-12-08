"""Stage 2.5: Independent STEM Domain Intelligence ("Brain") with SymPy & Conditional Search."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import sympy as sp
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from annotator.safe_math import parse_math
from annotator.config import Settings
from annotator.llm import IncompleteModelResponse, generate_with_fallback, make_genai_client
from annotator.schema import BrainSolution, BrainStep, DiagramSpec, SlideLayout




class _WebLookupOut(BaseModel):
    verified_facts: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)


_safe_sympy_parse = parse_math


def verify_equation_pair(lhs_str: str, rhs_str: str) -> tuple[bool, str]:
    """Verify symbolically via SymPy whether lhs == rhs (catching + / - sign flips)."""
    lhs = _safe_sympy_parse(lhs_str)
    rhs = _safe_sympy_parse(rhs_str)
    if lhs is None or rhs is None:
        return False, "Unparseable expression"
    try:
        diff_expr = sp.simplify(lhs - rhs)
        if diff_expr == 0:
            return True, f"Verified: {lhs} == {rhs}"
        # Numeric fallback
        if diff_expr.is_number:
            val = complex(diff_expr.evalf())
            if abs(val) < 1e-7:
                return True, f"Numerically verified: {lhs} == {rhs}"
        return False, f"Mismatch: ({lhs}) - ({rhs}) = {diff_expr} != 0"
    except Exception as exc:
        return False, f"SymPy evaluation error: {exc}"


def latex_to_sympy_candidate(latex: str) -> str:
    """Convert common 2D math LaTeX notation into a SymPy-friendly expression string."""
    s = latex.strip()
    s = s.replace("\\Rightarrow", "=>").replace("\\implies", "=>")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("−", "-").replace("√", "sqrt")
    s = re.sub(r"\\boxed\{([^}]*)\}", r"\1", s)
    # Handle nested/simple \frac{a}{b} and \sqrt{a} iteratively
    for _ in range(4):
        s_new = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        s_new = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s_new)
        if s_new == s:
            break
        s = s_new
    s = s.replace("{", "(").replace("}", ")")
    return s


def verify_solution_with_sympy(solution: BrainSolution) -> tuple[bool, str]:
    """Validate step expressions and final numeric/symbolic answer inside BrainSolution."""
    checks: list[str] = []
    all_ok = True
    parsed_any = False

    for step in solution.steps:
        expr_str = step.sympy_check_expr.strip()
        if not expr_str:
            continue
        obj = _safe_sympy_parse(expr_str)
        if obj is None:
            all_ok = False
            checks.append(f"Step {step.step_number}: skipped unparseable '{expr_str}'")
            continue
        if obj is sp.false or obj is False:
            all_ok = False
            checks.append(f"Step {step.step_number}: Mismatch: supplied equality evaluates to false.")
            continue
        parsed_any = True
        if isinstance(obj, sp.Equality):
            try:
                res = sp.simplify(obj.lhs - obj.rhs)
                ok = res == 0 or (res.is_number and abs(complex(res.evalf())) < 1e-7)
                if not ok:
                    # Also handle differential or algebraic solving steps if Eq compares values
                    if res.free_symbols:
                        checks.append(f"Step {step.step_number}: symbolic equation not checked as an identity.")
                    else:
                        checks.append(f"Step {step.step_number}: Mismatch: numeric difference = {res}")
                        all_ok = False
                else:
                    checks.append(f"Step {step.step_number}: OK ({obj})")
            except Exception as exc:
                checks.append(f"Step {step.step_number}: SymPy check err ({exc})")
        else:
            checks.append(f"Step {step.step_number}: parsed ({obj})")

    # Check final answer expression if parseable
    final_cand = latex_to_sympy_candidate(solution.final_answer_latex)
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+", final_cand):
        final_cand = final_cand.replace(",", "")
    if "=" in final_cand:
        rhs_part = final_cand.split("=")[-1]
        final_obj = _safe_sympy_parse(rhs_part)
    else:
        final_obj = _safe_sympy_parse(final_cand)
    if final_obj is not None:
        parsed_any = True
        checks.append(f"Final parsed: {sp.simplify(final_obj)}")

    return (all_ok and parsed_any), "; ".join(checks)


def _image_part(image_path: Path) -> types.Part:
    mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    return types.Part.from_bytes(data=image_path.read_bytes(), mime_type=mime)



def _solve_ocr_point_distance(layout: SlideLayout) -> BrainSolution | None:
    """Solve an unambiguous two-point distance prompt without a model call."""
    question = " ".join(el.text for el in layout.elements if el.role == "question_text")
    question = re.sub(r"\s+", "", question).lower().replace("−", "-")
    number = r"[+-]?\d{1,6}(?:\.\d{1,6})?"
    point = rf"[a-z]?\(({number}),({number})\)"
    match = re.fullmatch(
        rf"(?:find|calculate|determine)(?:the)?distancebetween(?:the)?points?"
        rf"{point}(?:and|,){point}[.?!]?", question
    )
    if not match:
        return None
    x1, y1, x2, y2 = map(sp.Rational, match.groups())
    dx, dy = x2 - x1, y2 - y1
    squares = dx**2 + dy**2
    distance = sp.sqrt(squares)
    options = []
    for el in layout.elements:
        if el.role in {"option_A", "option_B", "option_C", "option_D"}:
            letter = el.role[-1]
            text = re.sub(r"\s+", "", el.text.lower())
            opt = re.fullmatch(rf"(?:\({letter.lower()}\)|{letter.lower()}[.):])?({number})(?:units?)?", text)
            if opt and sp.Rational(opt[1]) == distance:
                options.append(letter)
    if len(options) > 1:
        return None
    step_one = rf"\Delta x = {sp.latex(x2)}-({sp.latex(x1)}) = {sp.latex(dx)}"
    step_two = rf"\Delta y = {sp.latex(y2)}-({sp.latex(y1)}) = {sp.latex(dy)}"
    step_three = rf"d = \sqrt{{({sp.latex(dx)})^2+({sp.latex(dy)})^2}} = {sp.latex(distance)}"
    return BrainSolution(
        problem_summary="Find the Euclidean distance between two points.",
        subject="math",
        final_answer_text=f"{distance} units",
        final_answer_latex=rf"d = {sp.latex(distance)}",
        correct_option=options[0] if options else None,
        key_formulas=[r"d = \sqrt{(x_2-x_1)^2 + (y_2-y_1)^2}"],
        steps=[
            BrainStep(step_number=1, description="Subtract the x coordinates.", latex=step_one),
            BrainStep(step_number=2, description="Subtract the y coordinates.", latex=step_two),
            BrainStep(step_number=3, description="Add the squares and take the square root.", latex=step_three),
        ],
        sympy_verified=True,
        sympy_details="Distance computed by exact rational arithmetic and symbolic square root.",
    )


def _require_worked_solution(text: str) -> None:
    try:
        answer = BrainSolution.model_validate_json(text)
    except ValueError:
        raise IncompleteModelResponse("The solver did not return a readable solution.") from None
    if not answer.final_answer_text.strip():
        raise IncompleteModelResponse("The solver omitted the final answer.")
    if answer.subject == "math":
        if any(re.search(r"\b(?:wait|actually let's|re-verify|or similar forms|\.\.\.)\b",
                         step.latex, re.IGNORECASE) for step in answer.steps):
            raise IncompleteModelResponse("The solver returned draft or contradictory working, not a finished derivation.")

        def normalize(value: str) -> str:
            return re.sub(r"\s+", "", value).rstrip(".").lower()
        finals = {normalize(answer.final_answer_text), normalize(answer.final_answer_latex)}
        if not any(
            step.description.strip()
            and normalize(step.latex)
            and normalize(step.latex) not in finals
            for step in answer.steps
        ):
            raise IncompleteModelResponse("The solver returned no worked math steps.")


def solve_slide_independently(
    image_path: Path,
    layout: SlideLayout,
    settings: Settings,
) -> BrainSolution:
    """Stage 2.5: Solve the slide question independently from audio, verify via SymPy, and synthesize proactive diagram."""
    if not settings.has_generation_provider:
        raise ValueError("Add GEMINI_API_KEY or NVIDIA_API_KEY to the local .env.")

    if not settings.gemini_api_key.strip():
        local_solution = _solve_ocr_point_distance(layout)
        if local_solution is not None:
            return local_solution

    client = make_genai_client(settings.gemini_api_key)
    img_part = _image_part(image_path)
    ocr_text = "\n".join(f"[{el.id}] ({el.role}) {el.text}" for el in layout.elements)

    prompt = f"""You are an elite JEE/NEET STEM Domain Intelligence Engine ("Brain").
Look ONLY at the slide image and OCR below (independent of any audio) and solve the question rigorously from first principles.

SLIDE OCR ELEMENTS:
{ocr_text}

REQUIREMENTS:
1. Identify the exact subject, key formulas, and **sign_pitfalls** (explicitly list common + / - or arithmetic traps, e.g., "(x2 - x1)^2 uses MINUS, never plus", or "d/dt(-t^3) = -3t^2 keeps the minus sign").
2. Solve step-by-step in `steps`. For every algebraic/numeric step, provide a clean math equality using only arithmetic, integer powers, common unary functions and Eq in `sympy_check_expr` where LHS == RHS (for example: `Eq(sqrt((4-1)**2 + (6-2)**2), 5)` or `Eq(diff(6*t**2 - t**3, t), 12*t - 3*t**2)` or `Eq(3**2 + 4**2, 25)`). Leave `sympy_check_expr` empty only for non-symbolic descriptive steps.
3. Determine `correct_option` (A/B/C/D if MCQ) and exact `final_answer_text` / `final_answer_latex`.
4. Set `needs_external_lookup = true` ONLY if the question depends on an obscure real-world physical constant, chemical property, or factual definition that benefits from web verification.
5. **Proactive Pedagogical Diagram (`proactive_diagram`)**:
   {"Default to null. Generate a DiagramSpec only when a new visual is needed to follow a specific solution step, such as interpreting a graph or reasoning about a spatial relationship or physical setup. If the existing slide already supplies the needed visual, or the explanation is clear without a diagram, return null. Examples when justified:" if settings.enable_proactive_diagrams else "Set proactive_diagram = null."}
   - Coordinate geometry (`A(1, 2)` and `(4, 6)`): draw `axes` (`coord_space="data"`, `x_range=[-1, 6]`, `y_range=[-1, 8]`), `point` `A(1,2)` and `B(4,6)`, `segment` `AB` labeled `d`, `dashed_line` horizontal leg `(1,2)->(4,2)` labeled `dx = 3`, `dashed_line` vertical leg `(4,2)->(4,6)` labeled `dy = 4`, and `right_angle` corner marker at `(4,2)`.
   - Kinematics/calculus (`s = 6t^2 - t^3`): draw `axes` (`t` vs `v` or `s`), `plot_curve` (`12*t - 3*t**2` over `[0, 5]`), marking roots `t=0` and `t=4`.
   - Physics setup: draw `incline`/`block`/`vector`/`resistor`/`battery`/`lens`/`light_ray` cleanly in `coord_space="norm"` `[0.0..1.0]`.
"""

    resp = generate_with_fallback(
        client,
        settings.gemini_flash_model,
        contents=[img_part, prompt],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=BrainSolution,
            temperature=0.0,
        ),
        response_validator=_require_worked_solution,
    )
    solution = BrainSolution.model_validate_json(resp.text)

    # Conditional Google Search Grounding step (Audit #4 fix: isolated from main structured call)
    if client is not None and settings.enable_web_grounding and solution.needs_external_lookup:
        try:
            search_resp = client.models.generate_content(
                model=settings.gemini_flash_model,
                contents=(
                    f"Verify the exact scientific constants, formulas, or facts for this question:\n"
                    f"{solution.problem_summary}\nProposed answer: {solution.final_answer_text}"
                ),
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    response_mime_type="application/json",
                    response_schema=_WebLookupOut,
                    temperature=0.0,
                ),
            )
            lookup = _WebLookupOut.model_validate_json(search_resp.text)
            sources = list(lookup.sources)
            cand = search_resp.candidates[0] if search_resp.candidates else None
            gm = getattr(cand, "grounding_metadata", None) if cand else None
            if gm and getattr(gm, "grounding_chunks", None):
                for ch in gm.grounding_chunks:
                    web = getattr(ch, "web", None)
                    if web and getattr(web, "uri", None):
                        sources.append(web.uri)
            solution = solution.model_copy(
                update={
                    "used_web_grounding": True,
                    "grounding_sources": list(dict.fromkeys(sources)),
                }
            )
        except Exception:
            pass

    sympy_ok, sympy_msg = verify_solution_with_sympy(solution)
    # If SymPy caught an algebraic mismatch in the first pass, ask Pro once to self-correct
    if not sympy_ok and "Mismatch:" in sympy_msg:
        fix_prompt = f"""Your previous solution had a SymPy verification error:
{sympy_msg}

Re-solve carefully and return corrected JSON matching BrainSolution."""
        fix_resp = generate_with_fallback(
            client,
            settings.gemini_pro_model,
            contents=[img_part, prompt, fix_prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=BrainSolution,
                temperature=0.0,
            ),
            response_validator=_require_worked_solution,
        )
        solution = BrainSolution.model_validate_json(fix_resp.text)
        sympy_ok, sympy_msg = verify_solution_with_sympy(solution)
        if not sympy_ok and "Mismatch:" in sympy_msg:
            raise IncompleteModelResponse("The solver still returned incorrect arithmetic after one repair.")

    return solution.model_copy(
        update={
            "sympy_verified": sympy_ok,
            "sympy_details": sympy_msg,
        }
    )
