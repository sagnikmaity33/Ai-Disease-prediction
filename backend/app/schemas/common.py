from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict

from backend.app.utils.enums import Severity


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HealthResponse(StrictModel):
    status: str
    app_name: str
    version: str
    timestamp: datetime
    database: str


class Finding(StrictModel):
    title: str
    severity: Severity
    detail: str
    evidence: dict[str, Any]
    recommendation: str | None = None


class ErrorResponse(StrictModel):
    code: str
    message: str
    details: dict[str, Any] | None = None
