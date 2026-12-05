"""FastAPI route for Work Description generation and modification."""

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
import httpx
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.schemas import (
    AddInfoTarget,
    AIAction,
    ErrorResponse,
    TargetField,
    WorkDescriptionBody,
    WorkDescriptionRequest,
    WorkDescriptionResponse,
)
from app.services.ai_generator import WorkDescriptionGenerator

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/work-descriptions",
    tags=["Work Descriptions"],
)


def get_http_client(request: Request) -> httpx.AsyncClient:
    """Retrieve the shared async HTTP client, initializing lazily in serverless environments."""
    client = getattr(request.app.state, "http_client", None)
    if client is None or client.is_closed:
        client = httpx.AsyncClient()
        request.app.state.http_client = client
    return client


def get_work_description_generator(
    settings: Settings = Depends(get_settings),
    http_client: httpx.AsyncClient = Depends(get_http_client),
) -> WorkDescriptionGenerator:
    """Build a WorkDescriptionGenerator instance for the current request."""
    return WorkDescriptionGenerator(settings=settings, http_client=http_client)


@router.post(
    "",
    response_model=WorkDescriptionResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate or modify Nature of Work and Scope of Work",
    responses={
        422: {"model": ErrorResponse, "description": "Request validation failed"},
        500: {"model": ErrorResponse, "description": "Server configuration or unexpected error"},
        502: {"model": ErrorResponse, "description": "Upstream AI provider error"},
        503: {"model": ErrorResponse, "description": "AI service temporarily unavailable"},
        504: {"model": ErrorResponse, "description": "AI service request timed out"},
    },
)
async def process_work_description(
    request: Request,
    payload: WorkDescriptionBody,
    action: AIAction = Query(
        default=AIAction.GENERATE,
        description="Action: generate, regenerate, elaborate, improve, or custom_instructions.",
    ),
    target_field: TargetField = Query(
        default=TargetField.BOTH,
        description="Target field: both, nature_of_work, or scope_of_work.",
    ),
    add_info_to: AddInfoTarget = Query(
        default=AddInfoTarget.NONE,
        description="Add extra information and modify: none, nature_of_work, scope_of_work, or both.",
    ),
    additional_information: str = Query(
        default="",
        max_length=2000,
        description="Input box to add extra information, custom instructions, or grammar fixes for the selected field(s).",
    ),
    generator: WorkDescriptionGenerator = Depends(get_work_description_generator),
) -> WorkDescriptionResponse:
    """Process a work description request and return review-ready JSON."""
    effective_action = (
        action
        if "action" in request.query_params or payload.action is None
        else payload.action
    )
    effective_target = (
        target_field
        if "target_field" in request.query_params or payload.target_field is None
        else payload.target_field
    )
    effective_add_info_to = (
        add_info_to
        if "add_info_to" in request.query_params or payload.add_info_to is None
        else payload.add_info_to
    )
    cleaned_query_extra = additional_information.strip() or None
    extra_info = (
        cleaned_query_extra
        if cleaned_query_extra is not None
        else (payload.additional_information or payload.custom_instructions)
    )

    try:
        validated_request = WorkDescriptionRequest(
            action=effective_action,
            target_field=effective_target,
            add_info_to=effective_add_info_to,
            job_details=payload.job_details,
            existing_content=payload.existing_content,
            additional_information=extra_info,
        )
    except ValidationError as exc:
        first_error = exc.errors()[0] if exc.errors() else {}
        detail = first_error.get("msg", "Invalid request payload.")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=detail,
        ) from exc

    logger.info(
        "Processing request action=%s target_field=%s add_info_to=%s",
        validated_request.effective_action().value,
        validated_request.effective_target_field().value,
        validated_request.add_info_to.value,
    )
    response = await generator.process(validated_request)
    logger.info(
        "Completed request action=%s target_field=%s status=%s",
        response.action.value,
        response.target_field.value,
        response.status.value,
    )
    return response
