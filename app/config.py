"""Application configuration and secure logging setup."""

from functools import lru_cache
import logging
import re
from typing import Optional

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


_SENSITIVE_PATTERN = re.compile(
    r"(Bearer\s+[A-Za-z0-9\-._~+/]+=*|nvapi-[A-Za-z0-9\-_]+)",
    re.IGNORECASE,
)


class SensitiveDataFilter(logging.Filter):
    """Redacts API keys and bearer tokens from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _SENSITIVE_PATTERN.sub("[REDACTED]", record.msg)
        if record.args:
            sanitized_args = []
            for arg in record.args:
                if isinstance(arg, str):
                    sanitized_args.append(_SENSITIVE_PATTERN.sub("[REDACTED]", arg))
                else:
                    sanitized_args.append(arg)
            record.args = tuple(sanitized_args)
        return True


class ConfigurationError(Exception):
    """Raised when required application configuration is missing or invalid."""


class Settings(BaseSettings):
    """Environment-driven application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = Field(default="Recruitment AI Work Description Service")
    app_env: str = Field(default="development")
    app_host: str = Field(default="127.0.0.1")
    app_port: int = Field(default=8033, ge=1, le=65535)
    log_level: str = Field(default="INFO")

    nvidia_api_key: Optional[SecretStr] = Field(default=None)
    nvidia_api_base_url: str = Field(default="https://integrate.api.nvidia.com/v1")
    nvidia_model_name: str = Field(default="nvidia/nemotron-3.5-lightning-30b-a3b")
    nvidia_timeout_seconds: float = Field(default=45.0, gt=0.0, le=120.0)
    nvidia_max_tokens: int = Field(default=2048, ge=128, le=4096)
    nvidia_scope_check_max_tokens: int = Field(default=160, ge=64, le=512)
    nvidia_temperature: float = Field(default=0.35, ge=0.0, le=1.0)
    nvidia_enable_thinking: bool = Field(default=False)
    recruitment_scope_check_enabled: bool = Field(default=True)
    cors_allowed_origins: str = Field(default="*")

    def get_cors_origins(self) -> list[str]:
        """Parse comma-separated CORS allowed origins from environment config."""
        origins = [origin.strip() for origin in self.cors_allowed_origins.split(",") if origin.strip()]
        return origins or ["*"]

    def get_nvidia_api_key(self) -> str:
        """Return the unwrapped NVIDIA API key or raise ConfigurationError."""
        if self.nvidia_api_key is None:
            raise ConfigurationError(
                "NVIDIA_API_KEY is not configured. Please set it in the .env file."
            )
        api_key = self.nvidia_api_key.get_secret_value().strip()
        if not api_key or api_key == "your_nvidia_api_key_here":
            raise ConfigurationError(
                "NVIDIA_API_KEY is missing or still set to the placeholder value."
            )
        return api_key


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()


def configure_logging(log_level: str = "INFO") -> None:
    """Configure root logging with sensitive-data redaction."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    redaction_filter = SensitiveDataFilter()
    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        handler.addFilter(redaction_filter)

