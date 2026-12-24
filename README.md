# Прогнозирование стоимости финансовых активов

Проект посвящён прогнозированию стоимости финансовых активов на основе исторических данных.

## Цель проекта

Разработать и сравнить методы прогнозирования стоимости финансовых активов, работая с временными рядами.

## Настройка окружения

Создайте `.env` из шаблона и сгенерируйте независимые секреты для JWT и пароля PostgreSQL:

```bash
cp .env.example .env
openssl rand -hex 32
```

Полученное значение запишите в `JWT_SECRET`. Для `POSTGRES_PASSWORD` сгенерируйте
отдельное случайное значение (например, `openssl rand -hex 16` или `openssl rand -hex 24`)
и запишите его в `.env`. Секреты обязательны, не имеют значений по умолчанию и не должны
попадать в Git, логи или вывод команд. Не выводите полный `docker compose config`:
он может показать значения переменных окружения.

В `.env` задаются:

```dotenv
JWT_SECRET=<сгенерированный секрет не короче 32 символов>
ACCESS_TOKEN_EXPIRE_MINUTES=30
POSTGRES_HOST=db
POSTGRES_PORT=5432
POSTGRES_DB=forecasting
POSTGRES_USER=forecasting
POSTGRES_PASSWORD=<сгенерированный пароль>
```

Внутри Docker Compose `POSTGRES_HOST=db` и `POSTGRES_PORT=5432` указывают на сервис
`db` во внутренней сети Compose. Для прямого запуска API или `psql` с хоста нужен
отдельно подготовленный PostgreSQL либо намеренно опубликованный только на loopback
порт (см. ниже): тогда процессу на хосте задают `POSTGRES_HOST=127.0.0.1` и
соответствующий порт.

## Локальный запуск API

Перед запуском подготовьте `.env` по инструкции [«Настройка окружения»](#настройка-окружения)
и убедитесь, что PostgreSQL доступен по указанным в окружении `POSTGRES_*`, а миграции
применены (`uv run alembic upgrade head` с переменными окружения хоста или `make migrate`
для Compose-базы). Для прямого подключения к PostgreSQL из Compose можно использовать
локальный override, не коммитя его:

```yaml
# compose.override.yaml (локально, не коммитить)
services:
  db:
    ports:
      - "127.0.0.1:5432:5432"
```

После `docker compose up -d db` укажите в окружении процесса хоста
`POSTGRES_HOST=127.0.0.1`, `POSTGRES_PORT=5432` и остальные `POSTGRES_*`/`JWT_SECRET`.
По умолчанию Compose не публикует порт PostgreSQL на хосте.

Из корня проекта с Python 3.12 и uv выполните

```bash
uv sync --locked
uv run uvicorn app.main:app --reload
```

Откройте [Swagger UI](http://127.0.0.1:8000/docs) или запросите описание классификатора из другого терминала.

```bash
curl -fsS http://127.0.0.1:8000/info
```

Публичный `GET /info` возвращает описание классификатора, горизонт прогноза в торговых сессиях и порог доходности. Значение 0.03 соответствует границам классов -3% и +3%.

Публичный `GET /health` проверяет готовность базы данных запросом `SELECT 1`.
При доступной БД возвращается HTTP 200:

```json
{"status": "ok", "database": "ok"}
```

При недоступной БД — HTTP 503 без раскрытия внутренних ошибок:

```json
{"status": "unavailable", "database": "unavailable"}
```

`/health` проверяет именно доступность PostgreSQL, а не наличие ML-артефактов.
При валидной конфигурации и недоступной БД отдельно запущенный API всё равно
стартует: `/info` работает, `/health` и Auth отвечают 503, а после восстановления
PostgreSQL готовность возвращается без перезапуска API.

Перед коммитом запустите проверки из корня проекта.

```bash
uv run ruff check .
uv run mypy
uv run pytest -q
```

## Запуск API в Docker

### Предварительные требования

Установите и запустите Docker Desktop либо Docker Engine с плагином Docker Compose.
На хосте должен быть свободен порт `8000`. Устанавливать Python и uv на хост для
запуска в Docker не нужно.

### Сборка и запуск

Из корня репозитория выполните:

```bash
docker compose up --build
```

Для запуска в фоне со сборкой образа:

```bash
docker compose up --build -d
```

Compose поднимает сервисы в порядке:

1. `db` — официальный `postgres:17.12-bookworm` с named volume `postgres_data`,
   healthcheck через `pg_isready`; порт на хост по умолчанию не публикуется.
2. `migrate` — одноразовый сервис с тем же Docker-образом, что и `api`, выполняет
   `alembic upgrade head` и завершается до запуска API.
3. `api` — FastAPI-приложение, запускается только после здорового `db` и успешного
   завершения `migrate`. При ошибке миграции API не запускается.

Данные PostgreSQL хранятся в named volume и переживают перезапуск и пересоздание
контейнеров. `docker compose down` удаляет контейнеры и сеть, но сохраняет том.
Команда `docker compose down -v` удаляет persistent volume вместе со всеми данными.
Переменные инициализации PostgreSQL не меняют пароль уже существующего тома: при
смене credentials нужен новый том (это удаляет данные) или изменение роли в БД.

### Проверка API

Откройте [Swagger UI](http://localhost:8000/docs) или выполните:

```bash
curl -fsS http://localhost:8000/info
curl -fsS http://localhost:8000/health
```

Проверить состояние миграций:

```bash
docker compose exec api alembic current
```

### Проверка аутентификации

Зарегистрируйте пользователя (HTTP 201), получите JWT (HTTP 200) и выполните
запрос к защищённому маршруту (HTTP 200):

```bash
curl -fsS http://localhost:8000/auth/register \
  -H 'Content-Type: application/json' \
  -d '{"username":"demo_user","password":"demo-password"}'

TOKEN="$(curl -fsS http://localhost:8000/auth/login \
  -H 'Content-Type: application/x-www-form-urlencoded' \
  --data-urlencode 'username=demo_user' \
  --data-urlencode 'password=demo-password' \
  | docker compose exec -T api python -c 'import json, sys; print(json.load(sys.stdin)["access_token"])')"

curl -fsS http://localhost:8000/auth/me \
  -H "Authorization: Bearer $TOKEN"
```

Пользователи сохраняются в PostgreSQL: повторная регистрация возвращает HTTP 400,
а после перезапуска API и после `docker compose down`/`docker compose up -d`
(без `-v`) ранее созданный пользователь входит с тем же `id`. Пароли хранятся
только в виде Argon2-хешей. Публичная регистрация не позволяет создать
администратора; для этого предусмотрена отдельная операторская команда.

### История прогнозов

Успешные прогнозы `/forward` сохраняются в PostgreSQL; `prediction_id` в ответе
соответствует записи в БД. История сохраняется после перезапуска API и
пересоздания контейнеров, пока сохранён том PostgreSQL. Используйте `$TOKEN`,
полученный в разделе [«Проверка аутентификации»](#проверка-аутентификации).

Docker-образ API при сборке сам генерирует `quotes.csv` и `classifier.joblib`
в `/app/artifacts` с помощью `scripts/train_classifier.py` (для этого сборке
нужен доступ к данным yfinance). Для локального запуска без Docker создайте
артефакты командой `make artifacts` в каталоге `artifacts` (`ARTIFACTS_DIR`
по умолчанию равен `artifacts`). Тикер и дата должны присутствовать в котировках:

```bash
curl -fsS http://localhost:8000/forward \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"ticker":"AAPL","date":"2025-11-10","model":"classification"}'

curl -fsS 'http://localhost:8000/history?limit=10&offset=0' \
  -H "Authorization: Bearer $TOKEN"
curl -fsS 'http://localhost:8000/history?limit=10&offset=10' \
  -H "Authorization: Bearer $TOKEN"
curl -fsS -X DELETE http://localhost:8000/history \
  -H "Authorization: Bearer $TOKEN"
```

`GET /history` возвращает прогнозы текущего пользователя от новых к старым
с разрешением совпадающего времени по ID. `limit` принимает значения от 1 до 100
(по умолчанию 50), `offset` — от 0 (по умолчанию 0). При отсутствии прогнозов
возвращается HTTP 200 и пустой список `items`; повторный `DELETE /history` без
новых прогнозов возвращает `{"deleted": 0}`. Оба метода работают только со своей
историей, в том числе для администратора: удалить пользователя, чужие прогнозы
или логи запросов нельзя.

### Создание тестового администратора

Администратор создаётся вручную внутри контейнера по имени пользователя; пароль
запрашивается интерактивно и не отображается:

```bash
docker compose exec api python -m app.create_admin demo_admin
```

Пароль не передаётся аргументом командной строки, не читается из переменной
окружения и не имеет значения по умолчанию. При перенаправленном stdin команда
читает одну строку. Публичного маршрута повышения привилегий нет.

### Авторизация в Swagger UI

Откройте [Swagger UI](http://localhost:8000/docs), нажмите **Authorize** и
введите имя и пароль зарегистрированного пользователя. Swagger использует
OAuth2 password flow и отправляет запрос на `/auth/login`. После авторизации
откройте `GET /auth/me`, нажмите **Try it out**, затем **Execute**.

### PostgreSQL, Alembic и Makefile

Подключиться к базе внутри Compose-сервиса `db`:

```bash
make db-shell
```

Внутри контейнеров адрес БД — `db:5432`; с хоста без дополнительного override
порт PostgreSQL не опубликован.

Команды Alembic и Makefile:

```bash
make migrate             # собрать образ API, поднять db и применить alembic upgrade head
make migration-status    # показать текущую ревизию БД (alembic current)
docker compose exec api alembic history
docker compose exec api alembic check
```

Ревизия `0002` добавляет таблицу истории прогнозов и не изменяет пользователей;
откат до `0001` удаляет историю прогнозов, сохраняя пользователей.
`alembic check` проверяет отсутствие расхождений между ORM-моделями и схемой БД.

Новая миграция генерируется на основе актуальной dev-БД:

```bash
make migrate
make migration MESSAGE="add users field"
```

Перед автогенерацией образ пересобирается, чтобы Alembic сравнивал metadata
установленного пакета с мигрированной БД. Каталог `migrations/versions`
монтируется с правами текущего пользователя, поэтому сгенерированный файл
появляется на хосте и его можно отредактировать. Проверьте ревизию и примените
её командой `make migrate` (она заново собирает образ с новой миграцией).
Автоматический `downgrade` не выполняется; понижение ревизии допустимо только
на изолированной тестовой БД.

### Тесты

Unit-тесты не требуют запущенного PostgreSQL и используют `InMemoryUserRepository`
через `dependency_overrides`:

```bash
make test
```

### Логи и остановка

```bash
make logs    # docker compose logs -f db migrate api
```

Для остановки и удаления контейнеров и сети Compose выполните:

```bash
make down    # docker compose down; persistent volume сохраняется
```

Помните: `docker compose down -v` удаляет persistent volume PostgreSQL и все
хранящиеся в нём данные.

## План работ

1. Провести разведочный анализ (EDA) данных американского рынка акций: изучить данные и связи между признаками, построить визуализации и сформулировать выводы.
2. Выбрать метрику, обучить первые ML-модели и попробовать улучшить их обработкой данных и подбором гиперпараметров.
3. Реализовать ML-сервис на FastAPI для получения прогнозов.
4. Улучшить модели с помощью более сложных подходов, работы с признаками и данными; применить нейронные сети и сравнить результаты с ML-моделями.
5. Настроить MLflow и воспроизводимость экспериментов, сохранить и залогировать лучшую модель и её артефакты, проанализировать ошибки и устойчивость модели.
6. Подготовить промежуточную и итоговую презентации проекта.

## Участники

- Кизимов Михаил Иванович
- Рустамов Мурад Мирзахмедович
- Ключников Никита Иванович
- Николайко Владислав Анатольевич

**Куратор:** Ковалева Александра
