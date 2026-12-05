"""FastAPI application entrypoint, lifecycle management, and exception handlers."""

from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import httpx
import uvicorn

from app.config import ConfigurationError, configure_logging, get_settings
from app.routes.work_description import router as work_description_router
from app.schemas import ErrorResponse
from app.services.ai_generator import AIServiceError

logger = logging.getLogger(__name__)


_STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanly tear down shared async resources."""
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("Starting %s (env=%s)", settings.app_name, settings.app_env)

    async with httpx.AsyncClient() as client:
        app.state.http_client = client
        yield

    logger.info("Shutting down %s", settings.app_name)


def _error_response(
    status_code: int, error: str, detail: str, code: str
) -> JSONResponse:
    """Build a standardized JSON error response."""
    payload = ErrorResponse(error=error, detail=detail, code=code)
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def _register_exception_handlers(application: FastAPI) -> None:
    """Attach clean JSON exception handlers for validation, config, and AI errors."""

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        first_error = exc.errors()[0] if exc.errors() else {}
        location = " -> ".join(str(part) for part in first_error.get("loc", []))
        message = first_error.get("msg", "Invalid request payload.")
        detail = f"{location}: {message}" if location else message
        return _error_response(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "Validation Error",
            detail,
            "validation_error",
        )

    @application.exception_handler(HTTPException)
    async def http_exception_handler(
        request: Request, exc: HTTPException
    ) -> JSONResponse:
        is_validation = exc.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
        return _error_response(
            exc.status_code,
            "Validation Error" if is_validation else "Request Error",
            str(exc.detail),
            "validation_error" if is_validation else "http_error",
        )

    @application.exception_handler(ConfigurationError)
    async def configuration_exception_handler(
        request: Request, exc: ConfigurationError
    ) -> JSONResponse:
        logger.error("Application configuration error: %s", exc)
        return _error_response(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "Configuration Error",
            str(exc),
            "configuration_error",
        )

    @application.exception_handler(AIServiceError)
    async def ai_service_exception_handler(
        request: Request, exc: AIServiceError
    ) -> JSONResponse:
        return _error_response(
            exc.status_code,
            "AI Service Error",
            exc.message,
            exc.code,
        )

    @application.exception_handler(Exception)
    async def unexpected_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled server exception")
        return _error_response(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "Internal Server Error",
            "An unexpected error occurred while processing the request.",
            "internal_server_error",
        )


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description="AI Work Description Assistant for generating and updating Nature of Work and Scope of Work.",
        lifespan=lifespan,
    )

    cors_origins = settings.get_cors_origins()
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=cors_origins != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    _register_exception_handlers(application)

    if _STATIC_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @application.middleware("http")
    async def disable_ui_asset_caching(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
            response.headers["Pragma"] = "no-cache"
        return response

    @application.get("/", include_in_schema=False)
    async def root() -> FileResponse:
        """Serve the Recruitment AI Work Description frontend UI."""
        return FileResponse(
            _STATIC_DIR / "index.html",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @application.get("/health", tags=["Health"])
    async def health_check() -> dict[str, str]:
        """Lightweight liveness check without exposing sensitive configuration."""
        current_settings = get_settings()
        return {
            "status": "ok",
            "service": current_settings.app_name,
            "model": current_settings.nvidia_model_name,
        }

    application.include_router(work_description_router)
    return application


app = create_app()


if __name__ == "__main__":
    app_settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=app_settings.app_host,
        port=app_settings.app_port,
        reload=True,
    )

