"""Alembic environment using the application database settings."""

import logging

from alembic import context, util
from sqlalchemy import Engine, create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import NullPool

from app.config import get_database_settings
from app.db import models  # noqa: F401  # импорт регистрирует все таблицы в metadata
from app.db.base import Base

target_metadata = Base.metadata

MIGRATION_POOL_LOGGER_NAME = "sqlalchemy.pool.impl.NullPool.forecasting_migrations"


def _offline() -> None:
    context.configure(
        dialect_name="postgresql",
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def _online_engine() -> Engine:
    logging.getLogger(MIGRATION_POOL_LOGGER_NAME).disabled = True
    return create_engine(
        get_database_settings().database_url(),
        poolclass=NullPool,
        connect_args={"connect_timeout": 2},
        hide_parameters=True,
        pool_logging_name="forecasting_migrations",
    )


def _online() -> None:
    engine: Engine | None = None
    try:
        engine = _online_engine()
        with engine.connect() as connection:
            context.configure(
                connection=connection,
                target_metadata=target_metadata,
                compare_type=True,
            )
            with context.begin_transaction():
                context.run_migrations()
    except SQLAlchemyError:
        raise util.CommandError("Database migration failed.") from None
    finally:
        if engine is not None:
            engine.dispose()


if context.is_offline_mode():
    _offline()
else:
    _online()
