"""Pydantic request, response, and error schemas for work description generation."""

from enum import Enum
from typing import Optional

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema


def _clean_optional_text(value: Optional[str]) -> Optional[str]:
    """Strip whitespace and convert blank strings to None."""
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


class AIAction(str, Enum):
    """Supported AI actions for work description generation and updates."""

    GENERATE = "generate"
    REGENERATE = "regenerate"
    ELABORATE = "elaborate"
    IMPROVE = "improve"
    CUSTOM_INSTRUCTIONS = "custom_instructions"


class TargetField(str, Enum):
    """Target field(s) to generate or update without altering unselected fields."""

    NATURE_OF_WORK = "nature_of_work"
    SCOPE_OF_WORK = "scope_of_work"
    BOTH = "both"


class ResponseStatus(str, Enum):
    """Outcome status of a work description AI request."""

    SUCCESS = "success"
    NEEDS_MORE_INFO = "needs_more_info"


class JobDetails(BaseModel):
    """Minimal role details provided by the user (experience is optional)."""

    model_config = ConfigDict(populate_by_name=True)

    department: Optional[str] = Field(default=None, max_length=120)
    role: Optional[str] = Field(
        default=None,
        max_length=150,
        validation_alias=AliasChoices("role", "job_title"),
    )
    experience: Optional[str] = Field(
        default=None,
        max_length=100,
        validation_alias=AliasChoices("experience", "experience_level"),
    )
    content: Optional[str] = Field(
        default=None,
        max_length=4000,
        validation_alias=AliasChoices("content", "job_summary"),
    )

    @field_validator("department", "role", "experience", "content")
    @classmethod
    def clean_fields(cls, value: Optional[str]) -> Optional[str]:
        return _clean_optional_text(value)

    def has_any_role_input(self) -> bool:
        """Return True if at least one of department, role, or content is provided."""
        return any([bool(self.department), bool(self.role), bool(self.content)])


class ExistingContent(BaseModel):
    """Current draft values held prior to user approval."""

    nature_of_work: Optional[str] = Field(default=None, max_length=5000)
    scope_of_work: Optional[str] = Field(default=None, max_length=5000)

    @field_validator("nature_of_work", "scope_of_work")
    @classmethod
    def clean_text(cls, value: Optional[str]) -> Optional[str]:
        return _clean_optional_text(value)


class WorkDescriptionBody(BaseModel):
    """Swagger request body with job details, optional existing draft, and custom instructions."""

    job_details: JobDetails
    existing_content: ExistingContent = Field(default_factory=ExistingContent)
    custom_instructions: Optional[str] = Field(default=None, max_length=2000)
    action: SkipJsonSchema[Optional[AIAction]] = None
    target_field: SkipJsonSchema[Optional[TargetField]] = None


class WorkDescriptionRequest(BaseModel):
    """Request payload for generating or updating Nature/Scope of Work."""

    action: AIAction
    target_field: TargetField = Field(default=TargetField.BOTH)
    job_details: JobDetails
    existing_content: ExistingContent = Field(default_factory=ExistingContent)
    custom_instructions: Optional[str] = Field(default=None, max_length=2000)

    @field_validator("custom_instructions")
    @classmethod
    def clean_instructions(cls, value: Optional[str]) -> Optional[str]:
        return _clean_optional_text(value)

    @model_validator(mode="after")
    def validate_action_requirements(self) -> "WorkDescriptionRequest":
        if self.action == AIAction.REGENERATE and self.target_field == TargetField.BOTH:
            raise ValueError(
                "Please select either 'nature_of_work' or 'scope_of_work' as target_field for regenerate."
            )

        if self.action in (AIAction.ELABORATE, AIAction.IMPROVE):
            missing_targets = self._missing_existing_targets()
            if missing_targets:
                fields = ", ".join(missing_targets)
                raise ValueError(
                    f"Existing content is required for {fields} when action is '{self.action.value}'."
                )

        if self.action == AIAction.CUSTOM_INSTRUCTIONS:
            if not self.custom_instructions or len(self.custom_instructions) < 3:
                raise ValueError(
                    "custom_instructions must be provided with at least 3 characters for 'custom_instructions' action."
                )

        return self

    def _missing_existing_targets(self) -> list[str]:
        missing: list[str] = []
        if self.target_field in (TargetField.NATURE_OF_WORK, TargetField.BOTH):
            if not self.existing_content.nature_of_work:
                missing.append("nature_of_work")
        if self.target_field in (TargetField.SCOPE_OF_WORK, TargetField.BOTH):
            if not self.existing_content.scope_of_work:
                missing.append("scope_of_work")
        return missing


class WorkDescriptionResponse(BaseModel):
    """Structured response returned for review and explicit approval."""

    status: ResponseStatus
    action: AIAction
    target_field: TargetField
    nature_of_work: Optional[str] = None
    scope_of_work: Optional[str] = None
    missing_details: list[str] = Field(default_factory=list)
    message: str
    requires_approval: bool = True
    model: str


class ErrorResponse(BaseModel):
    """Standardized API error payload."""

    error: str
    detail: str
    code: str
