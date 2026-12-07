"""Pydantic models. The first group is what the LLM must return (structured outputs);
the second group validates API requests. Fields are all required because OpenAI strict
structured outputs do not allow defaults."""
from typing import Literal, Optional

from pydantic import BaseModel

Category = Literal[
    "Eligibility rules", "Premium calculation", "Discounts", "Policy renewal",
    "Policy cancellation", "Claims", "Customer information", "Payment rules", "Other",
]


# ---------- LLM output schemas ----------
class Classification(BaseModel):
    category: Category
    product_type: str
    reasoning: str


class Analysis(BaseModel):
    business_rule: str
    conditions: list[str]
    expected_behavior: str
    inputs: list[str]
    outputs: list[str]
    dependencies: list[str]
    constraints: list[str]
    missing_information: list[str]


class Conflict(BaseModel):
    description: str
    severity: Literal["low", "medium", "high"]
    sources: list[str]


class ConflictReport(BaseModel):
    conflicts: list[Conflict]
    ambiguities: list[str]


class Validation(BaseModel):
    is_understandable: bool
    has_sufficient_information: bool
    blocking_issues: list[str]


class ConfigProposal(BaseModel):
    rule_name: str
    product_type: str
    condition: str
    effect: str
    discount_percentage: Optional[float]
    source: str
    assumptions: list[str]


class GeneratedTestCase(BaseModel):
    test_id: str
    title: str
    preconditions: list[str]
    input_data: str
    steps: list[str]
    expected_result: str
    requirement_reference: str
    priority: Literal["High", "Medium", "Low"]
    category: Literal["Positive", "Negative", "Boundary", "Edge"]


class TestCaseSet(BaseModel):
    test_cases: list[GeneratedTestCase]
    assumptions: list[str]


# ---------- API request schemas ----------
class ProjectIn(BaseModel):
    name: str
    description: str = ""


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatIn(BaseModel):
    question: str
    history: list[ChatTurn] = []


class RequirementIn(BaseModel):
    text: str


class ReviewIn(BaseModel):
    decision: Literal["approve", "reject", "request_changes"]
    comment: str = ""