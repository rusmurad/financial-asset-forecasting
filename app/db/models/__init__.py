"""Модели SQLAlchemy. Импорт пакета регистрирует все таблицы в metadata."""

from app.db.models.prediction import PredictionModel
from app.db.models.request_log import RequestLogModel
from app.db.models.user import USERNAME_UNIQUE_CONSTRAINT, UserModel

__all__ = ["USERNAME_UNIQUE_CONSTRAINT", "PredictionModel", "RequestLogModel", "UserModel"]
