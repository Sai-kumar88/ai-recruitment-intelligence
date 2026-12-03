"""FastAPI route for Work Description generation and updates."""

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
import httpx
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.schemas import (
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
    summary="Generate or update Nature of Work and Scope of Work",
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
        description="Choose AI action: generate, regenerate, elaborate, improve, or custom_instructions.",
    ),
    target_field: TargetField = Query(
        default=TargetField.BOTH,
        description="Choose target field: both, nature_of_work, or scope_of_work.",
    ),
    generator: WorkDescriptionGenerator = Depends(get_work_description_generator),
) -> WorkDescriptionResponse:
    """Process a work description action and return review-ready JSON."""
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

    try:
        validated_request = WorkDescriptionRequest(
            action=effective_action,
            target_field=effective_target,
            job_details=payload.job_details,
            existing_content=payload.existing_content,
            custom_instructions=payload.custom_instructions,
        )
    except ValidationError as exc:
        first_error = exc.errors()[0] if exc.errors() else {}
        detail = first_error.get("msg", "Invalid request payload.")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=detail,
        ) from exc

    logger.info(
        "Processing request action=%s target_field=%s",
        validated_request.action.value,
        validated_request.target_field.value,
    )
    response = await generator.process(validated_request)
    logger.info(
        "Completed request action=%s target_field=%s status=%s",
        validated_request.action.value,
        validated_request.target_field.value,
        response.status.value,
    )
    return response
































































































