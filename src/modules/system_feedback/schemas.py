from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ContextType = Literal["matching", "interview", "practice_progress", "general"]
Rating = Literal["helpful", "not_helpful"]
Category = Literal["incorrect_result", "missing_information", "technical_issue", "usability", "other"]
FeedbackStatus = Literal["open", "reviewing", "resolved"]


class FeedbackCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    context_type: ContextType = Field(alias="contextType")
    context_id: str | None = Field(default=None, alias="contextId", min_length=1, max_length=128)
    idempotency_key: str = Field(
        alias="idempotencyKey",
        min_length=32,
        max_length=36,
        pattern=r"^[a-fA-F0-9-]+$",
    )
    rating: Rating | None = None
    category: Category | None = None
    comment: str | None = Field(default=None, max_length=4000)
    context_snapshot: dict[str, str] = Field(default_factory=dict, alias="contextSnapshot")

    @field_validator("comment")
    @classmethod
    def trim_comment(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @field_validator("context_snapshot")
    @classmethod
    def bound_context_snapshot(cls, value: dict[str, str]) -> dict[str, str]:
        allowed = {"source", "feature", "version"}
        if set(value) - allowed or any(len(item) > 120 for item in value.values()):
            raise ValueError("contextSnapshot may only contain short, non-sensitive metadata")
        return value

    @model_validator(mode="after")
    def feedback_has_content(self) -> "FeedbackCreate":
        if not (self.rating or self.category or self.comment):
            raise ValueError("Provide a rating, category, or comment")
        if self.context_type != "general" and not self.context_id:
            raise ValueError("contextId is required for contextual feedback")
        return self


class MatchingExitPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    matching_run_id: str = Field(alias="matchingRunId", min_length=1, max_length=128)


class InterviewCompletePrompt(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    interview_session_id: str = Field(alias="interviewSessionId", min_length=1, max_length=128)
    matching_run_id: str | None = Field(default=None, alias="matchingRunId", min_length=1, max_length=128)


class FeedbackStatusUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: FeedbackStatus
