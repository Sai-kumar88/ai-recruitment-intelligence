"""Pydantic request, response, and error schemas for work description generation."""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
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


class AddInfoTarget(str, Enum):
    """Optional dropdown to add extra information and modify Nature/Scope of Work."""

    NONE = "none"
    NATURE_OF_WORK = "nature_of_work"
    SCOPE_OF_WORK = "scope_of_work"
    BOTH = "both"


class ResponseStatus(str, Enum):
    """Outcome status of a work description AI request."""

    SUCCESS = "success"
    NEEDS_MORE_INFO = "needs_more_info"
    OUT_OF_SCOPE = "out_of_scope"


class JobDetails(BaseModel):
    """Department and designation provided by the user."""

    department: Optional[str] = Field(default=None, max_length=120)
    designation: Optional[str] = Field(default=None, max_length=150)

    @field_validator("department", "designation")
    @classmethod
    def clean_fields(cls, value: Optional[str]) -> Optional[str]:
        return _clean_optional_text(value)

    def has_any_role_input(self) -> bool:
        """Return True if at least one of department or designation is provided."""
        return bool(self.department or self.designation)


class ExistingContent(BaseModel):
    """Current draft values held prior to user approval."""

    nature_of_work: Optional[str] = Field(default=None, max_length=5000)
    scope_of_work: Optional[str] = Field(default=None, max_length=5000)

    @field_validator("nature_of_work", "scope_of_work")
    @classmethod
    def clean_text(cls, value: Optional[str]) -> Optional[str]:
        return _clean_optional_text(value)


class WorkDescriptionBody(BaseModel):
    """Swagger request body with department/designation, optional draft, and additional info."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "job_details": {
                    "department": "Software",
                    "designation": ".NET Developer",
                },
                "existing_content": {
                    "nature_of_work": "",
                    "scope_of_work": "",
                },
            }
        }
    )

    job_details: JobDetails
    existing_content: ExistingContent = Field(default_factory=ExistingContent)
    additional_information: Optional[str] = Field(default=None, max_length=2000)
    action: SkipJsonSchema[Optional[AIAction]] = None
    target_field: SkipJsonSchema[Optional[TargetField]] = None
    add_info_to: SkipJsonSchema[Optional[AddInfoTarget]] = None
    custom_instructions: SkipJsonSchema[Optional[str]] = None

    @field_validator("action", mode="before")
    @classmethod
    def normalize_action_alias(cls, value):
        if isinstance(value, str) and value.strip().lower() == "other":
            return AIAction.CUSTOM_INSTRUCTIONS.value
        return value

    @field_validator("additional_information", "custom_instructions")
    @classmethod
    def clean_notes(cls, value: Optional[str]) -> Optional[str]:
        return _clean_optional_text(value)


class WorkDescriptionRequest(BaseModel):
    """Validated request payload for generating or modifying Nature/Scope of Work."""

    action: AIAction
    target_field: TargetField = Field(default=TargetField.BOTH)
    add_info_to: AddInfoTarget = Field(default=AddInfoTarget.NONE)
    job_details: JobDetails
    existing_content: ExistingContent = Field(default_factory=ExistingContent)
    additional_information: Optional[str] = Field(default=None, max_length=2000)

    @field_validator("action", mode="before")
    @classmethod
    def normalize_action_alias(cls, value):
        if isinstance(value, str) and value.strip().lower() == "other":
            return AIAction.CUSTOM_INSTRUCTIONS.value
        return value

    @field_validator("additional_information")
    @classmethod
    def clean_additional_info(cls, value: Optional[str]) -> Optional[str]:
        return _clean_optional_text(value)

    @model_validator(mode="after")
    def validate_action_requirements(self) -> "WorkDescriptionRequest":
        if self.add_info_to != AddInfoTarget.NONE:
            if not self.additional_information or len(self.additional_information) < 3:
                raise ValueError(
                    "additional_information must be provided (at least 3 characters) when add_info_to is selected."
                )
            return self

        if self.action in (AIAction.ELABORATE, AIAction.IMPROVE):
            missing_targets = self._missing_existing_targets()
            if missing_targets:
                fields = ", ".join(missing_targets)
                raise ValueError(
                    f"Existing content is required for {fields} when action is '{self.action.value}'."
                )

        if self.action == AIAction.CUSTOM_INSTRUCTIONS:
            if not self.additional_information or len(self.additional_information) < 3:
                raise ValueError(
                    "additional_information must be provided with at least 3 characters for 'custom_instructions' action."
                )

        return self

    def effective_target_field(self) -> TargetField:
        """Return the field to update, prioritizing add_info_to when selected."""
        if self.add_info_to != AddInfoTarget.NONE:
            return TargetField(self.add_info_to.value)
        return self.target_field

    def effective_action(self) -> AIAction:
        """Return the AI action, switching to custom_instructions when add_info_to or Other+notes append applies."""
        if self.add_info_to != AddInfoTarget.NONE:
            return AIAction.CUSTOM_INSTRUCTIONS
        has_existing = bool(
            self.existing_content.nature_of_work or self.existing_content.scope_of_work
        )
        dept_is_other = (self.job_details.department or "").strip().lower() == "other"
        desig_is_other = (self.job_details.designation or "").strip().lower() == "other"
        if (
            self.action == AIAction.GENERATE
            and has_existing
            and self.additional_information
            and (dept_is_other or desig_is_other)
        ):
            return AIAction.CUSTOM_INSTRUCTIONS
        return self.action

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
