"""Strict Pydantic v2 data schemas across all pipeline stages and 4 AI Checkers."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Stage 1: Audio & Verified Transcript Schemas
# ---------------------------------------------------------------------------

class WordToken(BaseModel):
    id: int
    text: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: Literal["mlx_whisper", "sarvam", "gemini", "interpolated"] = "mlx_whisper"


class PauseInterval(BaseModel):
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    duration: float = Field(ge=0.0)


TranscriptIntent = Literal[
    "greeting",
    "read_question",
    "read_options",
    "explain_concept",
    "state_formula",
    "draw_diagram",
    "substitute_values",
    "calculate_step",
    "aside_note",
    "self_correction",
    "conclude_answer",
    "closing",
]


class TranscriptSegment(BaseModel):
    id: int
    text: str
    raw_asr_text: str = ""
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    word_start_id: int = 0
    word_end_id: int = 0
    intent: TranscriptIntent = "explain_concept"
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    was_relistened: bool = False
    discrepancy_note: str = ""


class VerifiedTranscript(BaseModel):
    full_text: str
    language_mix: Literal["english", "hinglish", "hindi", "indian_english"] = "hinglish"
    duration_sec: float = Field(ge=0.0)
    segments: list[TranscriptSegment] = Field(default_factory=list)
    words: list[WordToken] = Field(default_factory=list)
    pauses: list[PauseInterval] = Field(default_factory=list)
    listening_score: float = Field(default=0.0, ge=0.0, le=1.0)
    consensus_notes: list[str] = Field(default_factory=list)
    attempts: int = 1


# ---------------------------------------------------------------------------
# Stage 2: Slide Layout & OCR Schemas
# ---------------------------------------------------------------------------

class BBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def area(self) -> float:
        return self.width * self.height

    def padded(self, pad: float) -> "BBox":
        return BBox(x1=self.x1 - pad, y1=self.y1 - pad, x2=self.x2 + pad, y2=self.y2 + pad)

    def intersects(self, other: "BBox") -> bool:
        return not (
            self.x2 <= other.x1
            or self.x1 >= other.x2
            or self.y2 <= other.y1
            or self.y1 >= other.y2
        )


SlideRole = Literal[
    "question_text",
    "question_formula",
    "option_A",
    "option_B",
    "option_C",
    "option_D",
    "existing_diagram",
    "logo",
    "other",
]


class SlideElement(BaseModel):
    id: str
    role: SlideRole = "other"
    text: str
    bbox: BBox
    confidence: float = 1.0


class ColorPalette(BaseModel):
    theme: Literal["light", "dark"] = "light"
    primary_ink: str = "#161925"
    formula_ink: str = "#1254B5"
    accent_ink: str = "#C92A2A"
    highlight_fill: str = "#FFE066"
    success_ink: str = "#217A36"
    diagram_ink: str = "#19589D"
    muted_ink: str = "#5A6270"
    grid_ink: str = "#CBD5E1"


class SlideLayout(BaseModel):
    width: int
    height: int
    elements: list[SlideElement] = Field(default_factory=list)
    protected_boxes: list[BBox] = Field(default_factory=list)
    diagram_zone: BBox
    work_zone: BBox
    secondary_work_zone: Optional[BBox] = None
    palette: ColorPalette = Field(default_factory=ColorPalette)
    watermark_writable_ratio: float = 0.0


# ---------------------------------------------------------------------------
# Stage 2.5: STEM Domain Intelligence ("Brain") Schemas
# ---------------------------------------------------------------------------

class DiagramPrimitive(BaseModel):
    kind: Literal[
        "axes",
        "plot_curve",
        "shaded_area",
        "point",
        "segment",
        "dashed_line",
        "vector",
        "triangle",
        "polygon",
        "circle",
        "arc",
        "angle_arc",
        "right_angle",
        "rect",
        "block",
        "incline",
        "pulley",
        "spring",
        "resistor",
        "battery",
        "lens",
        "mirror",
        "light_ray",
        "wave",
        "bar_chart",
        "pie_chart",
        "number_line",
        "flowchart_node",
        "bezier",
    ]
    coord_space: Literal["data", "norm"] = "norm"
    color_role: Literal["primary", "formula", "accent", "success", "diagram", "muted"] = "diagram"
    label: str = ""
    label_pos: Literal["auto", "top", "bottom", "left", "right", "top_right", "bottom_right"] = "auto"

    # Generic coordinates / parameters (used depending on `kind`)
    x: Optional[float] = None
    y: Optional[float] = None
    w: Optional[float] = None
    h: Optional[float] = None
    x1: Optional[float] = None
    y1: Optional[float] = None
    x2: Optional[float] = None
    y2: Optional[float] = None
    radius: Optional[float] = None
    angle_deg: Optional[float] = None
    start_deg: Optional[float] = None
    end_deg: Optional[float] = None
    points: list[list[float]] = Field(default_factory=list)
    point_labels: list[str] = Field(default_factory=list)
    x_range: Optional[list[float]] = None
    y_range: Optional[list[float]] = None
    x_label: str = "x"
    y_label: str = "y"
    expr: str = ""
    show_grid: bool = False
    dashed: bool = False
    closed: bool = False
    categories: list[str] = Field(default_factory=list)
    values: list[float] = Field(default_factory=list)
    marks: list[float] = Field(default_factory=list)
    shape: Literal["rect", "rounded", "oval"] = "rounded"
    right_angle_vertex_idx: Optional[int] = None


class DiagramSpec(BaseModel):
    title: str = ""
    aspect_ratio: float = 1.25
    primitives: list[DiagramPrimitive] = Field(default_factory=list)


class BrainStep(BaseModel):
    step_number: int
    description: str
    latex: str
    sympy_check_expr: str = ""
    sign_notes: str = ""


class BrainSolution(BaseModel):
    problem_summary: str
    subject: Literal["math", "physics", "chemistry", "biology", "general"] = "math"
    correct_option: Optional[Literal["A", "B", "C", "D"]] = None
    final_answer_text: str
    final_answer_latex: str
    key_formulas: list[str] = Field(default_factory=list)
    sign_pitfalls: list[str] = Field(default_factory=list)
    steps: list[BrainStep] = Field(default_factory=list)
    sympy_verified: bool = False
    sympy_details: str = ""
    needs_external_lookup: bool = False
    used_web_grounding: bool = False
    grounding_sources: list[str] = Field(default_factory=list)
    proactive_diagram: Optional[DiagramSpec] = None


# ---------------------------------------------------------------------------
# Stage 3: Annotation Plan & Events Schemas
# ---------------------------------------------------------------------------

ActionType = Literal[
    "underline",
    "highlight",
    "circle_target",
    "checkmark",
    "write_math",
    "write_text",
    "side_note",
    "strikethrough",
    "draw_diagram",
    "arrow",
    "box",
]


class AnnotationEvent(BaseModel):
    id: str
    action: ActionType
    start_time: float = Field(ge=0.0)
    end_time: float = Field(ge=0.0)
    anchor_word_start_id: Optional[int] = None
    anchor_word_end_id: Optional[int] = None
    spoken_quote: str = ""

    # Target for slide-anchored actions (`underline`, `highlight`, `circle_target`, `checkmark`)
    target_element_id: Optional[str] = None
    target_phrase: Optional[str] = None

    # Content for writing / drawing actions
    latex: str = ""
    text: str = ""
    diagram: Optional[DiagramSpec] = None

    # Layout & linking hints
    color_role: Literal["primary", "formula", "accent", "success", "diagram", "muted", "highlight"] = "primary"
    placement_hint: Literal["next_row", "inline_right", "diagram_zone", "margin_note", "wrap_prev", "on_target"] = "next_row"
    from_event_id: Optional[str] = None
    to_event_id: Optional[str] = None

    # Provenance & Autocorrection tracking
    was_autocorrected: bool = False
    autocorrect_reason: str = ""
    is_proactive_diagram: bool = False
    expected_readback: str = ""


class AnnotationPlan(BaseModel):
    summary: str = ""
    total_duration: float = Field(ge=0.0)
    events: list[AnnotationEvent] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 4: Verification & Readback Report Schemas
# ---------------------------------------------------------------------------

class CheckerResult(BaseModel):
    checker_name: str
    attempt: int = 1
    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    issues: list[str] = Field(default_factory=list)
    repairs_applied: list[str] = Field(default_factory=list)
    details: dict = Field(default_factory=dict)


class ReadbackComparison(BaseModel):
    snapshot_label: str
    time_sec: float
    stylus_readback_text: str
    expected_summary: str
    match_score: float = Field(ge=0.0, le=1.0)
    visual_defects: list[str] = Field(default_factory=list)


class VerificationReport(BaseModel):
    run_id: str
    overall_score: float = Field(ge=0.0, le=1.0)
    passed_all_gates: bool
    listening_check: CheckerResult
    plan_check: CheckerResult
    readback_check: CheckerResult
    sync_check: CheckerResult
    autocorrections: list[dict] = Field(default_factory=list)
    proactive_diagrams_added: int = 0
    readback_comparisons: list[ReadbackComparison] = Field(default_factory=list)
    timing_diagnostics: dict = Field(default_factory=dict)
