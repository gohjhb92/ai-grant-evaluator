"""Grant application evaluator using Claude API with structured output."""

import base64
import json
from pathlib import Path
from typing import Literal

import anthropic
import yaml
from pydantic import BaseModel, ConfigDict, Field

CRITERIA_PATH = Path(__file__).parent / "criteria.yaml"


# ── Pydantic models (extra="forbid" → additionalProperties: false in JSON schema) ──

class CriterionScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Name of the evaluation criterion")
    score: float = Field(description="Score from 1.0 to 5.0")
    weight: int = Field(description="Weight percentage for this criterion (sums to 100)")
    rationale: str = Field(description="Concise explanation of the score awarded")
    evidence: str = Field(description="Direct quotes or specific references from the application supporting this score")


class EvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    startup_name: str = Field(description="Name of the startup extracted from the application")
    overall_score: float = Field(description="Weighted overall score from 1.0 to 5.0, calculated as sum(score * weight/100)")
    recommendation: Literal["Strong Pass", "Pass", "Conditional Pass", "Fail", "Strong Fail"] = Field(
        description="Overall recommendation based on score thresholds"
    )
    criteria_scores: list[CriterionScore] = Field(description="Individual score for each evaluation criterion")
    strengths: list[str] = Field(description="Top 3 to 5 specific strengths demonstrated in the application")
    red_flags: list[str] = Field(description="Specific concerns, gaps, or issues that could disqualify or significantly concern evaluators")
    key_questions: list[str] = Field(description="3 to 5 critical due-diligence questions the team must answer")
    summary: str = Field(description="2 to 3 sentence executive summary with overall recommendation rationale")


# ── Helpers ──

def load_criteria(path: Path = CRITERIA_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _add_additional_properties_false(schema: dict) -> dict:
    """Recursively enforce additionalProperties: false on all object nodes."""
    if schema.get("type") == "object":
        schema["additionalProperties"] = False
        for prop in schema.get("properties", {}).values():
            _add_additional_properties_false(prop)
    elif schema.get("type") == "array" and "items" in schema:
        _add_additional_properties_false(schema["items"])
    for def_schema in schema.get("$defs", {}).values():
        _add_additional_properties_false(def_schema)
    return schema


def _build_system_prompt(criteria: dict) -> str:
    criteria_text = yaml.dump(criteria, default_flow_style=False, allow_unicode=True)
    return f"""You are an expert startup grant evaluator for a technology incubator programme.
Your role is to rigorously and objectively evaluate startup grant applications.

EVALUATION FRAMEWORK:
{criteria_text}

SCORING RULES:
- Score each criterion 1–5 strictly based on evidence present in the application
- Quote or reference specific content from the document to justify each score
- overall_score = sum(score × weight/100) across all criteria
- Recommendation thresholds (based on overall_score):
    Strong Pass  : >= 4.2
    Pass         : >= 3.5
    Conditional Pass : >= 2.8
    Fail         : >= 2.0
    Strong Fail  : < 2.0
- Be direct about red flags — do not soften issues that could disqualify an applicant
- If information is missing, this negatively impacts the relevant criterion score"""


# ── Main evaluation function ──

def evaluate_application(file_bytes: bytes, file_type: str = "pdf") -> EvaluationReport:
    """Evaluate a grant application PDF or text file using Claude.

    Args:
        file_bytes: Raw bytes of the uploaded file.
        file_type: "pdf" or "text".

    Returns:
        EvaluationReport with scores, red flags, and recommendation.
    """
    criteria = load_criteria()
    client = anthropic.Anthropic()
    system_prompt = _build_system_prompt(criteria)

    # Build document content block
    if file_type == "pdf":
        pdf_b64 = base64.standard_b64encode(file_bytes).decode("utf-8")
        doc_block: dict = {
            "type": "document",
            "source": {
                "type": "base64",
                "media_type": "application/pdf",
                "data": pdf_b64,
            },
            "title": "Startup Grant Application",
        }
    else:
        text_content = file_bytes.decode("utf-8", errors="replace")
        doc_block = {
            "type": "document",
            "source": {
                "type": "text",
                "data": text_content,
            },
            "title": "Startup Grant Application",
        }

    # Build JSON schema with additionalProperties: false enforced
    schema = _add_additional_properties_false(EvaluationReport.model_json_schema())

    response = client.messages.create(
        model="claude-opus-4-7",
        max_tokens=4096,
        thinking={"type": "adaptive"},
        system=[
            {
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[
            {
                "role": "user",
                "content": [
                    doc_block,
                    {
                        "type": "text",
                        "text": (
                            "Evaluate this startup grant application against the criteria provided. "
                            "Extract the startup name directly from the document. "
                            "Calculate the weighted overall_score precisely as sum(score × weight/100). "
                            "Be specific and evidence-based in all assessments."
                        ),
                    },
                ],
            }
        ],
        output_config={
            "format": {
                "type": "json_schema",
                "schema": schema,
            }
        },
    )

    # Extract text block (thinking blocks appear first, skip them)
    text_block = next(b for b in response.content if b.type == "text")
    return EvaluationReport.model_validate_json(text_block.text)
