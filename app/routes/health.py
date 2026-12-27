"""Публичная проверка доступности базы данных."""

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas import HealthOK, HealthUnavailable

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthOK,
    responses={503: {"model": HealthUnavailable, "description": "Database unavailable"}},
)
def health(session: Annotated[Session, Depends(get_db, scope="function")]) -> HealthOK:
    session.execute(text("SELECT 1"))
    return HealthOK(status="ok", database="ok")
