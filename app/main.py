from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes_ask import router as ask_router
from app.api.routes_documents import router as documents_router
from app.api.routes_health import router as health_router
from app.api.routes_ingest import router as ingest_router
from app.api.routes_ui import router as ui_router
from app.core.exceptions import AppError
from app.core.logging import RequestContextMiddleware, configure_logging, get_logger

configure_logging()
logger = get_logger(__name__)

app = FastAPI(title="Kazakh RAG API", version="1.0.0")
app.add_middleware(RequestContextMiddleware)
app.mount(
    "/ui/static",
    StaticFiles(directory=Path(__file__).resolve().parent / "static"),
    name="ui-static",
)
app.include_router(health_router)
app.include_router(ui_router)
app.include_router(documents_router)
app.include_router(ingest_router)
app.include_router(ask_router)


@app.exception_handler(AppError)
async def app_error_handler(request: Request, exc: AppError):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.detail,
            "request_id": getattr(request.state, "request_id", "-"),
        },
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    logger.error(
        "unhandled_error",
        exc_info=(type(exc), exc, exc.__traceback__),
        extra={"event": "unhandled_error"},
    )
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Ішкі қате орын алды.",
            "request_id": getattr(request.state, "request_id", "-"),
        },
    )
