from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend.app.api.router import api_router
from backend.app.config import get_settings
from backend.app.db.session import init_db
from backend.app.logging_config import configure_logging
from backend.app.schemas.common import ErrorResponse
from backend.app.utils.exceptions import FedMedError

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging(settings.log_level)
    init_db()
    yield


app = FastAPI(title=settings.app_name, version=settings.version, lifespan=lifespan)
app.include_router(api_router)


@app.exception_handler(FedMedError)
async def fedmed_error_handler(request: Request, exc: FedMedError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(code=exc.code, message=str(exc)).model_dump(mode="json"),
    )


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {"name": settings.app_name, "docs": "/docs", "health": "/api/v1/health"}
