# Based on, but significantly different from: https://github.com/bkestelman/sp500_historical_components
from __future__ import annotations

import json
import sqlite3
import time
import warnings
from collections import defaultdict
from contextlib import closing
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from tqdm.auto import tqdm
from urllib3.util.retry import Retry

API_URL = "https://en.wikipedia.org/w/api.php"
PAGE_TITLE = "List of S&P 500 companies"
PARSER_VERSION = 1


class _Unparseable(ValueError):
    """Revision does not contain a usable constituent table."""


class _WikiError(RuntimeError):

    def __init__(self, error):
        self.code = error.get("code")
        super().__init__(f"{self.code}: {error.get('info', error)}")


class _Wiki:

    def __init__(self, session, user_agent, pause):
        self.session = session
        self.pause = pause
        session.headers.update({"User-Agent": user_agent})
        session.mount(
            "https://",
            HTTPAdapter(max_retries=Retry(
                total=5,
                backoff_factor=1,
                status_forcelist=(429, 500, 502, 503, 504),
                respect_retry_after_header=True,
            )),
        )

    def get(self, **parameters):
        for attempt in range(6):
            time.sleep(self.pause)
            response = self.session.get(
                API_URL,
                params={
                    "format": "json",
                    "formatversion": 2,
                    "maxlag": 5,
                    **parameters,
                },
                timeout=(10, 90),
            )
            response.raise_for_status()
            data = response.json()

            error = data.get("error")
            if error is None:
                return data

            if error.get("code") not in {"maxlag", "ratelimited"}:
                raise _WikiError(error)

            time.sleep(max(5, 2**attempt))

        raise RuntimeError("Wikipedia remained busy. Rerun to resume.")

    def html(self, revision_id):
        try:
            data = self.get(
                action="parse",
                oldid=revision_id,
                prop="text",
            )
        except _WikiError as exc:
            # Explicit unavailable-revision errors can be skipped.
            # Other API errors abort rather than silently losing data.
            if exc.code in {"nosuchrevid", "missingrev", "missingtitle"}:
                raise _Unparseable(str(exc)) from exc
            raise

        html = data["parse"].get("text")
        if not isinstance(html, str) or not html.strip():
            raise _Unparseable("No rendered HTML")
        return html


def _iso(timestamp):
    return timestamp.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def _iter_revisions(wiki, *, start, end=None, direction="newer"):
    parameters = {
        "action": "query",
        "prop": "revisions",
        "titles": PAGE_TITLE,
        "rvprop": "ids|timestamp",
        "rvlimit": "max",
        "rvdir": direction,
        "rvstart": _iso(start),
    }
    if end is not None:
        parameters["rvend"] = _iso(end)

    while True:
        data = wiki.get(**parameters)
        page = data["query"]["pages"][0]

        if "missing" in page or "invalid" in page:
            raise RuntimeError(f"Wikipedia page unavailable: {PAGE_TITLE}")

        for revision in page.get("revisions", []):
            yield {
                "revid": int(revision["revid"]),
                "timestamp": revision["timestamp"],
            }

        continuation = data.get("continue")
        if continuation is None:
            break

        # Preserve all continuation fields, not just rvcontinue.
        parameters.update(continuation)


def _parse_tickers(html, *, min_members, max_members):
    try:
        tables = pd.read_html(StringIO(html), flavor="lxml")
    except ValueError as exc:
        raise _Unparseable("No HTML tables") from exc

    # Try tables in document order. Normally the first one succeeds.
    for table in tables:
        symbol_columns = [
            i for i, column in enumerate(table.columns)
            if "symbol" in str(column).lower() or "ticker" in str(column).lower()
        ]
        if len(symbol_columns) != 1:
            continue

        tickers = (
            table.iloc[:, symbol_columns[0]].dropna()  # Before converting missing values to strings.
            .astype(str).str.replace(r"\[[^\]]*\]", "", regex=True)  # Footnotes.
            .str.strip().str.upper().str.replace(".", "-", regex=False)  # Your Yahoo convention.
        )

        # Plausibility checks, not a guarantee that Wikipedia is correct.
        if not min_members <= len(tickers) <= max_members:
            continue
        if tickers.duplicated().any():
            continue
        if not tickers.str.fullmatch(r"[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*").all():
            continue

        return tuple(sorted(tickers.tolist()))

    raise _Unparseable(f"No valid symbol table with {min_members}–{max_members} "
                       "unique, plausible tickers")


def _get_meta(connection, key):
    row = connection.execute("SELECT value FROM metadata WHERE key = ?", (key, )).fetchone()
    return None if row is None else json.loads(row[0])


def _set_meta(connection, key, value):
    connection.execute(
        "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
        (key, json.dumps(value)),
    )


def load_sp500_history(
    cache_path: str | Path,
    *,
    user_agent: str,
    baseline: str = "2009-12-31",
    end: str = "2015-12-31",
    only_changes: bool = True,
    day_tz: str = "UTC",
    min_members: int = 450,
    max_members: int = 550,
    pause: float = 0.5,
    refresh: bool = False,
) -> pd.DataFrame:
    """Return complete ticker snapshots as a long-form date/ticker DataFrame. Always includes an end-of-day baseline snapshot. Subsequent snapshots are taken only on edited days with a valid table.

    Args:
        cache_path (str | Path): path to an sqlite cache file.
        user_agent (str): user agent (API etiquette).
        baseline (str, optional): start date - must have an edit. Defaults to "2009-12-31".
        end (str, optional): end date. Defaults to "2015-12-31".
        only_changes (bool, optional): remove consecutive identical daily ticker sets. Defaults to True.
        day_tz (str, optional): timezone. Defaults to "UTC".
        min_members (int, optional): threshold for min tickers in the parsed table. Defaults to 450.
        max_members (int, optional): threshold for max tickers in the parsed table. Defaults to 550.
        pause (float, optional): API request pause seconds. Defaults to 0.5.
        refresh (bool, optional): clears and rebuilds this cache. Defaults to False.

    Returns:
        pd.DataFrame: long-form date/ticker DataFrame
    """
    if not user_agent.strip():
        raise ValueError("Provide an informative User-Agent.")
    if pause < 0 or not 0 < min_members <= max_members:
        raise ValueError("Invalid pause or membership bounds.")

    baseline_day = pd.Timestamp(baseline).normalize()
    end_day = pd.Timestamp(end).normalize()

    if baseline_day.tzinfo is not None or end_day.tzinfo is not None:
        raise ValueError("baseline and end must be timezone-naive dates.")
    if end_day < baseline_day:
        raise ValueError("end must be on or after baseline.")

    baseline_date = baseline_day.date().isoformat()

    # Localize calendar boundaries before converting to UTC, so a
    # non-UTC day_tz also works across daylight-saving changes.
    first_after_baseline = ((baseline_day + pd.Timedelta(days=1)).tz_localize(day_tz).tz_convert("UTC"))
    baseline_cutoff = first_after_baseline - pd.Timedelta(seconds=1)
    final_cutoff = ((end_day + pd.Timedelta(days=1)).tz_localize(day_tz).tz_convert("UTC") - pd.Timedelta(seconds=1))

    config = {
        "parser_version": PARSER_VERSION,
        "page": PAGE_TITLE,
        "baseline": baseline_date,
        "end": end_day.date().isoformat(),
        "day_tz": day_tz,
        "min_members": min_members,
        "max_members": max_members,
    }

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(cache_path)) as db, requests.Session() as session:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS daily (
                date TEXT PRIMARY KEY,
                revision_id INTEGER,
                edited_at TEXT,
                tickers TEXT,
                rejected TEXT NOT NULL
            );
            """)

        if refresh:
            with db:
                db.execute("DELETE FROM daily")
                db.execute("DELETE FROM metadata")

        saved_config = _get_meta(db, "config")
        if saved_config is not None and saved_config != config:
            raise ValueError("Cache parameters/parser version differ. "
                             "Use another cache path or refresh=True.")

        with db:
            _set_meta(db, "config", config)

        wiki = _Wiki(session, user_agent, pause)

        # Download only revision IDs/timestamps first, not page contents.
        revisions = _get_meta(db, "revisions")
        if revisions is None:
            revisions = []
            if first_after_baseline <= final_cutoff:
                with tqdm(desc="Revision metadata", unit="revision") as progress:
                    for revision in _iter_revisions(
                            wiki,
                            start=first_after_baseline,
                            end=final_cutoff,
                    ):
                        revisions.append(revision)
                        progress.update()

            with db:
                _set_meta(db, "revisions", revisions)

        by_day = defaultdict(list)
        for revision in revisions:
            date = (pd.Timestamp(revision["timestamp"]).tz_convert(day_tz).date().isoformat())
            by_day[date].append(revision)

        completed = {row[0] for row in db.execute("SELECT date FROM daily")}
        pending = [date for date in [baseline_date, *sorted(by_day)] if date not in completed]

        rejected_count = 0
        with tqdm(
                pending,
                desc=f"Daily snapshots ({len(completed)} cached)",
                unit="day",
        ) as progress:
            for date in progress:
                if date == baseline_date:
                    # May fall back to an earlier day, but never to a
                    # revision later than the baseline cutoff.
                    candidates = _iter_revisions(
                        wiki,
                        start=baseline_cutoff,
                        direction="older",
                    )
                else:
                    candidates = sorted(
                        by_day[date],
                        key=lambda r: (r["timestamp"], r["revid"]),
                        reverse=True,
                    )

                chosen = None
                rejected = []

                for revision in candidates:
                    try:
                        tickers = _parse_tickers(
                            wiki.html(revision["revid"]),
                            min_members=min_members,
                            max_members=max_members,
                        )
                    except _Unparseable as exc:
                        rejected.append({
                            "revid": revision["revid"],
                            "reason": str(exc),
                        })
                        continue

                    chosen = (
                        revision["revid"],
                        revision["timestamp"],
                        json.dumps(tickers),
                    )
                    break

                if chosen is None:
                    if date == baseline_date:
                        raise RuntimeError(f"No valid baseline on or before {baseline_date}")
                    # A completed but entirely unparseable edited day.
                    chosen = (None, None, None)

                with db:
                    db.execute(
                        """
                        INSERT INTO daily
                            (date, revision_id, edited_at, tickers, rejected)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (date, *chosen, json.dumps(rejected)),
                    )

                rejected_count += len(rejected)
                progress.set_postfix(rejected=rejected_count, refresh=False)

        daily = db.execute("SELECT date, tickers FROM daily ORDER BY date").fetchall()

    missing_days = [date for date, tickers in daily if tickers is None]
    if missing_days:
        warnings.warn(
            f"{len(missing_days)} edited days had no valid snapshot "
            f"and were omitted; first dates: {missing_days[:5]}. "
            "See daily.rejected in the cache for details.",
            stacklevel=2,
        )

    rows = []
    previous = None

    for date, encoded_tickers in daily:
        if encoded_tickers is None:
            continue

        tickers = tuple(json.loads(encoded_tickers))
        if not only_changes or tickers != previous:
            rows.extend((date, ticker) for ticker in tickers)

        previous = tickers

    result = pd.DataFrame(rows, columns=["date", "ticker"])
    result["date"] = pd.to_datetime(result["date"])
    return result
