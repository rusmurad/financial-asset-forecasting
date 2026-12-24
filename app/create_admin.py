"""Операторское создание администратора через stdin."""

import getpass
import sys
import warnings
from collections.abc import Sequence

from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.auth_schemas import RegisterRequest
from app.config import get_database_settings
from app.db.session import create_db_engine
from app.repositories.postgres_users import PostgresUserRepository
from app.repositories.users import UsernameTakenError
from app.security import hash_password

USAGE = "Usage: python -m app.create_admin USERNAME"


def _read_password() -> str | None:
    if sys.stdin.isatty():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                return getpass.getpass("Password: ")
        except (EOFError, KeyboardInterrupt, getpass.GetPassWarning):
            return None
    line = sys.stdin.readline()
    if not line:
        return None
    return line.removesuffix("\n").removesuffix("\r")


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print(USAGE, file=sys.stderr)
        return 2

    password = _read_password()
    if password is None:
        print("Password input aborted.", file=sys.stderr)
        return 2

    try:
        request = RegisterRequest.model_validate({"username": args[0], "password": password})
    except ValidationError:
        print("Invalid username or password.", file=sys.stderr)
        return 2

    try:
        engine = create_db_engine(get_database_settings())
    except (ValidationError, SQLAlchemyError, ValueError):
        print("Invalid database configuration.", file=sys.stderr)
        return 1

    try:
        with Session(engine) as session:
            PostgresUserRepository(session).add(
                request.username,
                hash_password(request.password.get_secret_value()),
                is_admin=True,
            )
    except UsernameTakenError:
        print("Username is already taken.", file=sys.stderr)
        return 3
    except SQLAlchemyError:
        print("Database operation failed.", file=sys.stderr)
        return 1
    finally:
        engine.dispose()

    print("Administrator created.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
