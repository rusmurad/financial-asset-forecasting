import asyncio
import logging
import time
from datetime import UTC, datetime

from fastapi import FastAPI
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.dependencies import get_request_log_writer
from app.repositories.request_logs import RequestLogEntry

logger = logging.getLogger(__name__)

EXCLUDED_PATHS = frozenset(
    {
        "/stats",
        "/health",
        "/docs",
        "/docs/oauth2-redirect",
        "/redoc",
        "/openapi.json",
        "/favicon.ico",
    }
)


class RequestStatsMiddleware:
    def __init__(self, app: ASGIApp, fastapi_app: FastAPI) -> None:
        self.app = app
        self.fastapi_app = fastapi_app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"].rstrip("/") in EXCLUDED_PATHS:
            await self.app(scope, receive, send)
            return

        status_code = 500
        start = time.perf_counter()

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration_ms = (time.perf_counter() - start) * 1000.0
            route = scope.get("route")
            path = (
                str(route.path) if route is not None and hasattr(route, "path") else "<unmatched>"
            )
            entry = RequestLogEntry(
                method=str(scope["method"]),
                path=path,
                status_code=status_code,
                duration_ms=duration_ms,
                created_at=datetime.now(UTC),
            )
            try:
                override = self.fastapi_app.dependency_overrides.get(get_request_log_writer)
                writer = (
                    override() if override is not None else get_request_log_writer(self.fastapi_app)
                )
                await asyncio.to_thread(writer, entry)
            except Exception:
                logger.warning("Failed to record request stats", exc_info=True)
