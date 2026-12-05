# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: financial-asset-forecasting (3.12.x)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Обучение первых моделей

# %%
import sys
from pathlib import Path

import exchange_calendars as xcals
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import seaborn as sns
import yfinance as yf

from utils.sp500_history import load_sp500_history

# %% [markdown]
# ## 1. Топовые акции, 2010-2025
#
# Здесь реализована сборка данных, которая планировалась на этапе EDA. Мы хотим собрать топовые по капитализации акции в различные даты между 2010 и 2025. Проблема в том, что в открытом доступе мало источников, которые отслеживают состав компаний в S&P500. На этапе EDA мы обнаружили, что на Википедии есть страница с компаниями в этом индексе и, более того, есть долгая история изменений этой страницы! Идея заключается в том, что если мы возьмём все версии этой страницы, то мы можем посмотреть, какие компании были одними из самых высоких по капитализации, без гарантии сборки всего состава S&P500.
#
# Наша надежда – если таблицу изменили, то информация актуальна на момент изменения. Более оптимистично и маловероятно: если изменения не было, то и набор топовых акций изменился минимально – можно исследовать, как с этим предположением может измениться ход исследования, и насколько это предположение разумно.
#
# Скрипт основан на подходе из https://github.com/bkestelman/sp500_historical_components. Он проходит по метаданным, находит подходящие версии страницы, находит даты изменения таблицы (и если есть несколько, берёт только самую последнюю в ту дату – соответствие предсказаниям Close цен), и собирает их все в файл sqlite. Если также выбрано `only_changes=True`, из идентичных последовательных версий таблицы оставляем только первую версию.
#
# Выполнение скрипта по сбору данных (с нуля сборка занимает 1 час):

# %%
PROJECT_ROOT = next(path for path in (Path.cwd(), *Path.cwd().parents)
                    if (path / "pyproject.toml").is_file() and (path / "notebooks").is_dir())
DATA_DIR = PROJECT_ROOT / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)
REFRESH_DATA = False

sys.path.insert(0, str(PROJECT_ROOT))

USER_AGENT = "financial-asset-forecasting/0.1 (niklyuchnikov@edu.hse.ru)" # меняйте на свой!
HISTORY_CACHE = PROJECT_ROOT / "data" / "interim" / "sp500_wikipedia_2009_2025.sqlite"
history_options = {
    "user_agent": USER_AGENT,
    "baseline": "2009-12-31",
    "end": "2025-12-31",
    "day_tz": "UTC",
}

members = load_sp500_history(
    HISTORY_CACHE,
    **history_options,
    only_changes=False,
    refresh=REFRESH_DATA,
)

members.head()

# %% [markdown]
# Покажем, в какие даты сколько компаний было указано в той таблице:

# %%
# https://plotly.com/blog/calendar-heatmap-guide/
from plotly.subplots import make_subplots

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def week_and_day(d):
    """Column (weeks since the Monday on or before Jan 1) and row (0 = Monday)."""
    jan1 = pd.Timestamp(d.year, 1, 1)
    return (d - jan1 + pd.Timedelta(days=jan1.weekday())).days // 7, d.weekday()


def make_calendar_heatmap(df, date, value, colorscale="Teal", zmid=None):
    s = df.set_index(pd.to_datetime(df[date]))[value]
    years = sorted(s.index.year.unique())
    fig = make_subplots(rows=len(years), cols=1, vertical_spacing=0.01)
    for i, year in enumerate(years, start=1):
        days = pd.date_range(f"{year}-01-01", f"{year}-12-31")
        x, y = np.array([week_and_day(d) for d in days]).T
        fig.add_trace(go.Heatmap(  # gray layer under every day = "no data"
            x=x, y=y, z=np.zeros(len(days)), colorscale=[[0, "#e3e2dc"], [1, "#e3e2dc"]],
            showscale=False, xgap=2, ygap=2, hoverinfo="skip"), i, 1)
        fig.add_trace(go.Heatmap(
            x=x, y=y, z=s.reindex(days), coloraxis="coloraxis", xgap=2, ygap=2,
            customdata=days.strftime("%b %d, %Y"), hoverongaps=False,
            hovertemplate="%{customdata}: %{z}<extra></extra>"), i, 1)
        fig.update_xaxes(tickvals=[week_and_day(pd.Timestamp(year, m, 15))[0] for m in range(1, 13)],
                         ticktext=MONTHS, side="top", showgrid=False, zeroline=False, row=i, col=1)
        fig.update_yaxes(tickvals=[0, 2, 4, 6], ticktext=["Mon", "Wed", "Fri", "Sun"],
                         autorange="reversed", scaleanchor=f"x{i}" if i > 1 else "x",
                         title_text=str(year), showgrid=False, zeroline=False, row=i, col=1)
    fig.update_layout(coloraxis={"colorscale": colorscale, "cmid": zmid}, plot_bgcolor="white",
                      height=60 + 190 * len(years), width=1100)
    return fig

dt_cnts = members.date.value_counts().reset_index()
make_calendar_heatmap(dt_cnts, "date", "count").show()
