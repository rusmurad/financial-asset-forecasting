"""Engine и request-scoped сессии SQLAlchemy."""

import logging
from collections.abc import Iterator

from fastapi import Request
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session

from app.config import DatabaseSettings

POOL_LOGGER_NAME = "sqlalchemy.pool.impl.QueuePool.forecasting_api"


def create_db_engine(settings: DatabaseSettings) -> Engine:
    # SQLAlchemy может писать сырой traceback драйвера при сбросе пула.
    logging.getLogger(POOL_LOGGER_NAME).disabled = True
    return create_engine(
        settings.database_url(),
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=0,
        pool_timeout=1.0,
        connect_args={"connect_timeout": 2, "options": "-c statement_timeout=2000"},
        hide_parameters=True,
        pool_logging_name="forecasting_api",
    )


def get_db(request: Request) -> Iterator[Session]:
    session_factory = request.app.state.db_sessionmaker
    session: Session = session_factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
