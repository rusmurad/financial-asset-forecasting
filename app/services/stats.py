import numpy as np

from app.repositories.request_logs import RequestLogRepository
from app.schemas import StatsResponse


def summarize(durations: list[float], errors: int) -> StatsResponse:
    if not durations:
        return StatsResponse(total=0, errors=0)
    p50, p95, p99 = np.quantile(durations, [0.50, 0.95, 0.99])
    return StatsResponse(
        total=len(durations),
        errors=errors,
        p50_ms=float(p50),
        p95_ms=float(p95),
        p99_ms=float(p99),
    )


def collect_stats(logs: RequestLogRepository) -> StatsResponse:
    entries = logs.list_all()
    durations = [entry.duration_ms for entry in entries]
    errors = sum(1 for entry in entries if entry.status_code >= 400)
    return summarize(durations, errors)
