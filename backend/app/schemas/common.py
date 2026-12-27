"""Types shared by several endpoints. Mirrors ``docs/api-contract.md``."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    time: datetime

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "ok",
                "service": "weather-api",
                "version": "2.0.0",
                "time": "2026-09-23T14:00:00Z",
            }
        }
    )


class ReadyResponse(BaseModel):
    """Operational readiness probe payload (200 ok / 503 unavailable)."""

    status: Literal["ok", "unavailable"]
    database: str


class ValidationFieldError(BaseModel):
    """Reduced Pydantic validation detail (no submitted input or ctx echo)."""

    loc: list[str]
    msg: str
    type: str


class ErrorDetail(BaseModel):
    """Canonical error object returned for every 4xx/5xx API failure."""

    code: str
    message: str
    request_id: str
    fields: list[ValidationFieldError] | None = None


class ErrorEnvelope(BaseModel):
    """Canonical error envelope: ``{"error": {"code", "message", "request_id"}}``."""

    error: ErrorDetail
