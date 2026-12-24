.PHONY: sync artifacts up down migrate migration migration-status db-shell logs lint test

sync:
	uv sync --locked

artifacts:
	uv run --locked python scripts/train_classifier.py
	uv run --locked python scripts/train_regressor.py

up:
	docker compose up --build

down:
	docker compose down

migrate:
	docker compose build api
	docker compose up -d --wait --wait-timeout 60 db
	docker compose run --rm --no-deps migrate

migration: export MIGRATION_MESSAGE := $(value MESSAGE)
migration:
	@test -n "$$MIGRATION_MESSAGE" || { echo 'Usage: make migration MESSAGE="..."' >&2; exit 2; }
	docker compose build api
	docker compose up -d --wait --wait-timeout 60 db
	docker compose run --rm --no-deps --user "$$(id -u):$$(id -g)" \
		--volume "$$PWD/migrations/versions:/app/migrations/versions" \
		migrate alembic revision --autogenerate -m "$$MIGRATION_MESSAGE"

migration-status:
	docker compose run --rm --no-deps migrate alembic current

db-shell:
	docker compose exec db sh -c 'exec psql -U "$$POSTGRES_USER" -d "$$POSTGRES_DB"'

logs:
	docker compose logs -f db migrate api

lint:
	uv run ruff check .

test:
	uv run --locked pytest -q
