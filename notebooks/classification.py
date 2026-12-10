# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: financial-asset-forecasting (3.12.x)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Классификация 21-дневной доходности акций
#
# Решаем задачу трёхклассовой классификации будущей доходности 10 ликвидных акций США (`quotes_clean`, 2010-2025) на горизонте **21 торговый день** (~1 месяц) с помощью базовых моделей: **KNN** и **LogisticRegression**.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display
from joblib import parallel_backend
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

PROJECT_ROOT = next(
    path for path in (Path.cwd(), *Path.cwd().parents)
    if (path / "pyproject.toml").is_file() and (path / "notebooks").is_dir()
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.dataset import (
    BASE_FEATURE_COLS,
    DEFAULT_CLASS_THRESHOLD,
    DEFAULT_HORIZON,
    FEATURE_GROUPS,
    add_extended_features,
    add_targets,
    load_quotes_clean,
    purged_time_series_splits,
    split_by_dates,
)

sns.set_theme(style="whitegrid")
CLASS_LABELS = [-1, 0, 1]

# %% [markdown]
# ## 1. Постановка задачи, данные и метрики
#
# **Таргет и классы.** Общая основа таргета для классификации и регрессии: будущая доходность через 21 торговый день `r(t -> t+21) = AdjClose[t+21] / AdjClose[t] - 1`. Для классификации разбиваем её на три класса по симметричным порогам **±3%**: `-1` (падение), `0` (нейтрально), `+1` (рост).
#
# **Ключевая метрика (согласована с куратором): `Macro F1`.**
# Классы не сбалансированы (на обучении перекос в сторону роста). Обычная `Accuracy` здесь вводит в заблуждение: можно всегда предсказывать `+1` и получать приличную долю верных ответов, полностью игнорируя падения. `Macro F1` усредняет F1 по всем трём классам с равным весом.
#
# **Вспомогательные метрики:**
# - `Balanced Accuracy` (средняя полнота по классам; случайный ориентир равен 0.333).
# - `Log-Loss` (качество вероятностей; вероятностный бейзлайн - `Dummy (prior)`).
# - Поклассовые `Precision / Recall / F1` и матрица ошибок (`Confusion Matrix`).
# - Средняя фактическая 21-дневная доходность по предсказанному классу (насколько прогнозы разделяют будущие доходности).
#
# **Валидация без утечек:**
# - Временной сплит: `train` (2010-2019), `val` (2020-2022), `test` (2023-2025).
# - На правых границах сплитов отбрасываем строки, чей `target_date` заходит в следующий период (зазор 21 торговый день).
# - Внутри `train` используем 5-фолдовую расширяющуюся CV по уникальным торговым датам с `gap = 21` (`purged_time_series_splits`).
# - `test` не трогаем при выборе фич и гиперпараметров, оцениваемся на нём один раз в разделе 5.

# %%
quotes_clean = load_quotes_clean()
all_feature_cols = sum(FEATURE_GROUPS.values(), [])

full_df = add_extended_features(quotes_clean)
full_df = add_targets(full_df, horizon=DEFAULT_HORIZON, threshold=DEFAULT_CLASS_THRESHOLD)
splits = split_by_dates(full_df, feature_cols=all_feature_cols)

train, val, test = splits["train"], splits["val"], splits["test"]
cv = list(purged_time_series_splits(train["Date"], n_splits=5, gap=DEFAULT_HORIZON))

split_summary = pd.DataFrame([
    {
        "Сплит": name,
        "Строк": len(df),
        "Начало Date": df["Date"].min().strftime("%Y-%m-%d"),
        "Конец Date": df["Date"].max().strftime("%Y-%m-%d"),
        "Макс. target_date": df["target_date"].max().strftime("%Y-%m-%d"),
        "Доля -1, %": (df["target_class"] == -1).mean() * 100 if name != "test" else np.nan,
        "Доля 0, %": (df["target_class"] == 0).mean() * 100 if name != "test" else np.nan,
        "Доля +1, %": (df["target_class"] == 1).mean() * 100 if name != "test" else np.nan,
    }
    for name, df in [("train", train), ("val", val), ("test", test)]
])
display(split_summary.style.format({
    "Доля -1, %": "{:.2f}",
    "Доля 0, %": "{:.2f}",
    "Доля +1, %": "{:.2f}",
}, na_rep="скрыто до финала"))

# %% [markdown]
# После удаления пропусков (из-за 63-дневных окон) остаётся 24 320 строк в `train`, 7 350 в `val` и 7 310 в `test`; пересечений по `target_date` между сплитами нет.
#
# Между `train` и `val` заметно меняется баланс классов: в 2010-2019 доля нейтрального класса `0` была 35.7% (падения 24.4%, рост 39.9%), а в 2020-2022 (пандемия и цикл роста ставок) упала до 24.5%, при этом доля падений выросла до 32.6%.

# %% [markdown]
# ## 2. Бейзлайны и первые простые модели (на базовых признаках)
#
# Сначала считаем четыре простых ориентира:
# - `Dummy (prior)` предсказывает самый частый класс, а в вероятностях отдаёт частоты классов из `train` (корректный ориентир для `Log-Loss`).
# - `Dummy (stratified)` выдаёт случайные классы с частотами из `train` (главный ориентир для `Macro F1`).
# - `Past 21d class` переносит класс прошлых 21 дня (`ret_21d`) на следующие 21 день.
#
# Затем обучаем базовые `KNeighborsClassifier(k=25)` и `LogisticRegression` (с обычными и сбалансированными весами) на 8 базовых признаках из OHLCV (`BASE_FEATURE_COLS`) со `StandardScaler` внутри `Pipeline`. Для жёстких бейзлайнов без осмысленных вероятностей `Log-Loss` не считаем.

# %%
def make_pipeline(clf, cols, scaler_cls=StandardScaler, use_ticker=False):
    if not use_ticker:
        pre = scaler_cls()
    else:
        pre = ColumnTransformer([
            ("num", scaler_cls(), cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Ticker"]),
        ])
    return Pipeline([("pre", pre), ("clf", clf)])


def evaluate_model(estimator, train_df, eval_df, cols, cv_splits, use_ticker=False, calc_logloss=True):
    used_cols = cols + (["Ticker"] if use_ticker else [])
    cv_scores = []
    for tr_idx, va_idx in cv_splits:
        model = clone(estimator)
        model.fit(train_df.iloc[tr_idx][used_cols], train_df.iloc[tr_idx]["target_class"])
        preds = model.predict(train_df.iloc[va_idx][used_cols])
        cv_scores.append(f1_score(train_df.iloc[va_idx]["target_class"], preds, average="macro"))

    model = clone(estimator)
    model.fit(train_df[used_cols], train_df["target_class"])
    eval_pred = model.predict(eval_df[used_cols])
    val_ll = np.nan
    if calc_logloss:
        eval_proba = model.predict_proba(eval_df[used_cols])
        val_ll = float(log_loss(eval_df["target_class"], eval_proba, labels=CLASS_LABELS))

    return {
        "CV Macro F1": float(np.mean(cv_scores)),
        "CV std": float(np.std(cv_scores)),
        "Val Macro F1": float(f1_score(eval_df["target_class"], eval_pred, average="macro")),
        "Val BalAcc": float(balanced_accuracy_score(eval_df["target_class"], eval_pred)),
        "Val LogLoss": val_ll,
    }


def past_return_class(returns, threshold=DEFAULT_CLASS_THRESHOLD):
    return np.where(returns < -threshold, -1, np.where(returns > threshold, 1, 0))


baseline_rows = []
for name, est, use_ll in [
    ("Dummy (prior)", DummyClassifier(strategy="prior"), True),
    ("Dummy (stratified)", DummyClassifier(strategy="stratified", random_state=42), False),
]:
    baseline_rows.append({"Модель": name, **evaluate_model(est, train, val, BASE_FEATURE_COLS, cv, calc_logloss=use_ll)})

past_tr = past_return_class(train["ret_21d"])
past_va = past_return_class(val["ret_21d"])
past_cv = [f1_score(train.iloc[va_i]["target_class"], past_tr[va_i], average="macro") for _, va_i in cv]
baseline_rows.append({
    "Модель": "Past 21d class (momentum)",
    "CV Macro F1": float(np.mean(past_cv)),
    "CV std": float(np.std(past_cv)),
    "Val Macro F1": float(f1_score(val["target_class"], past_va, average="macro")),
    "Val BalAcc": float(balanced_accuracy_score(val["target_class"], past_va)),
    "Val LogLoss": np.nan,
})

for name, clf in [
    ("KNN (k=25, base)", KNeighborsClassifier(n_neighbors=25)),
    ("LogReg (default, base)", LogisticRegression(max_iter=1000)),
    ("LogReg (balanced, base)", LogisticRegression(max_iter=1000, class_weight="balanced")),
]:
    pipe = make_pipeline(clf, BASE_FEATURE_COLS)
    baseline_rows.append({"Модель": name, **evaluate_model(pipe, train, val, BASE_FEATURE_COLS, cv)})

baseline_table = pd.DataFrame(baseline_rows)
display(baseline_table.style.format({
    "CV Macro F1": "{:.4f}",
    "CV std": "{:.4f}",
    "Val Macro F1": "{:.4f}",
    "Val BalAcc": "{:.4f}",
    "Val LogLoss": "{:.4f}",
}, na_rep="-"))

# %% [markdown]
# По базовому шагу:
# - `Dummy (prior)` по `Macro F1` получает 0.1748 на CV и 0.2003 на `val` (нулевой F1 на классах `-1` и `0`), но задаёт ориентир по вероятностям: `Val LogLoss = 1.1062`.
# - Реальный ориентир по `Macro F1`: `Dummy (stratified)` (0.3289 на CV, 0.3344 на `val`). Инерция `Past 21d class` работает хуже случайного угадывания (0.3186 на CV), что ожидаемо при почти нулевой автокорреляции доходностей.
# - На 8 базовых признаках `LogReg (default)` смещается к классу `+1` (`CV Macro F1 = 0.2825`). Балансировка весов `class_weight="balanced"` поднимает `CV Macro F1` до 0.3045, но обе линейные модели пока ниже `KNN (k=25)` (0.3324 на CV). По `LogLoss` линейные модели на `val` близки к `Dummy (prior)` (1.1056 и 1.1140 против 1.1062) и заметно лучше KNN (1.2723).

# %% [markdown]
# ## 3. Feature Engineering: абляция групп OHLCV-признаков
#
# По итогам EDA доходности почти не автокоррелированы, но волатильность кластеризуется (ARCH-эффекты). Проверим на `CV` и `val`, какие группы признаков из OHLCV (посчитаны строго из прошлого в `utils/dataset.py`) помогают моделям поверх `base`:
# - `volatility`: 63-дневная волатильность, отношения короткой и длинной волатильности (`vol_ratio_5_21`, `vol_ratio_21_63`), внутридневной размах свечи и его 21-дневное среднее, тело свечи.
# - `momentum`: дополнительные лаги `ret_10d`, `ret_63d`, `mom_5_21`, `RSI(14)`, позиция в 21-дневном диапазоне, `drawdown_63`.
# - `market`: кросс-секционные признаки по десятке в день `t` (средние доходности и волатильность, относительная доходность и ранг акции среди 10).
# - `ticker`: one-hot кодирование тикера.

# %%
feature_sets = [
    ("base (8)", FEATURE_GROUPS["base"], False),
    ("base + volatility (14)", FEATURE_GROUPS["base"] + FEATURE_GROUPS["volatility"], False),
    ("base + momentum (14)", FEATURE_GROUPS["base"] + FEATURE_GROUPS["momentum"], False),
    ("base + market (13)", FEATURE_GROUPS["base"] + FEATURE_GROUPS["market"], False),
    ("base + ticker (18)", FEATURE_GROUPS["base"], True),
    ("all numeric (25)", all_feature_cols, False),
    ("all numeric + ticker (35)", all_feature_cols, True),
]

ablation_clfs = [
    ("KNN (k=25)", KNeighborsClassifier(n_neighbors=25)),
    ("LogReg (balanced)", LogisticRegression(max_iter=1000, class_weight="balanced")),
]

ablation_rows = []
for model_name, clf in ablation_clfs:
    for fs_name, cols, use_ticker in feature_sets:
        pipe = make_pipeline(clf, cols, use_ticker=use_ticker)
        metrics = evaluate_model(pipe, train, val, cols, cv, use_ticker=use_ticker)
        ablation_rows.append({"Модель": model_name, "Признаки": fs_name, **metrics})

ablation_df = pd.DataFrame(ablation_rows)
display(ablation_df.style.format({
    "CV Macro F1": "{:.4f}",
    "CV std": "{:.4f}",
    "Val Macro F1": "{:.4f}",
    "Val BalAcc": "{:.4f}",
    "Val LogLoss": "{:.4f}",
}))

# %%
dummy_ref = baseline_table.set_index("Модель").loc["Dummy (stratified)"]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for ax, metric in zip(axes, ["CV Macro F1", "Val Macro F1"]):
    sns.barplot(data=ablation_df, y="Признаки", x=metric, hue="Модель", ax=ax)
    ax.axvline(dummy_ref[metric], color="black", linestyle="--", linewidth=1, label="Dummy (stratified)")
    ax.set_xlim(0.26, 0.37)
    ax.set_title(metric)
    ax.set_ylabel("")
axes[0].legend_.remove()
axes[1].legend(title="Модель", loc="lower right")
plt.tight_layout()
plt.show()

# %% [markdown]
# Лучший прирост на CV для обеих моделей дала группа `volatility` (`base + volatility`, 14 признаков): у `LogReg (balanced)` `CV Macro F1` вырос с 0.3045 до 0.3567 (+0.052), `Val Macro F1` с 0.2927 до 0.3187 (+0.026); у `KNN` тоже максимум на обеих выборках (`CV = 0.3348`, `Val = 0.3281`). Логика простая: при низкой текущей волатильности цена чаще остаётся внутри ±3% (класс `0`), а при высокой чаще выходит за границы коридора.
#
# Остальные группы (`momentum`, `market`, `ticker` в полном наборе) добавляют больше шума, чем сигнала (на `val` у `LogReg` чуть выше сработал `base + ticker` 0.3249, но по CV он заметно слабее: 0.3168 против 0.3567). У `LogReg` при добавлении `volatility` вырос `Val LogLoss` (1.114 -> 1.212) из-за выбросов марта 2020 при `StandardScaler`, поэтому дальше проверим `RobustScaler` и регуляризацию.

# %% [markdown]
# ## 4. Подбор гиперпараметров (TimeSeriesSplit с `gap = 21`)
#
# Подбираем параметры через `GridSearchCV` строго на 5 фолдах `train` по `f1_macro` на двух наборах признаков: `base (8)` и `base + vol (14)`.
# - Для **LogisticRegression** перебираем `StandardScaler` и `RobustScaler`, `C`, L2 против ElasticNet/L1 и `class_weight`.
# - Для **KNN** перебираем `StandardScaler` и `RobustScaler`, опциональное сжатие `PCA(n_components=5)`, число соседей `k` от 11 до 151, веса (`uniform` / `distance`) и метрику (`euclidean` / `manhattan`).

# %%
base_cols = FEATURE_GROUPS["base"]
vol_cols = FEATURE_GROUPS["base"] + FEATURE_GROUPS["volatility"]
tuned_feature_sets = {"base (8)": base_cols, "base + vol (14)": vol_cols}

lr_grid = [
    {
        "scaler": [StandardScaler(), RobustScaler()],
        "clf__solver": ["lbfgs"],
        "clf__l1_ratio": [0.0],
        "clf__C": [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0],
        "clf__class_weight": [None, "balanced"],
    },
    {
        "scaler": [StandardScaler(), RobustScaler()],
        "clf__solver": ["saga"],
        "clf__l1_ratio": [0.5, 1.0],
        "clf__C": [1e-3, 1e-2, 0.1, 1.0],
        "clf__class_weight": [None, "balanced"],
        "clf__max_iter": [3000],
    },
]

knn_grid = {
    "scaler": [StandardScaler(), RobustScaler()],
    "pca": ["passthrough", PCA(n_components=5)],
    "clf__n_neighbors": [11, 19, 25, 51, 101, 151],
    "clf__weights": ["uniform", "distance"],
    "clf__metric": ["euclidean", "manhattan"],
}

search_specs = [
    (
        "LogReg",
        Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
        lr_grid,
    ),
    (
        "KNN",
        Pipeline([("scaler", StandardScaler()), ("pca", "passthrough"), ("clf", KNeighborsClassifier())]),
        knn_grid,
    ),
]

tuned_results = []
best_estimators = {}

with parallel_backend("threading", n_jobs=4):
    for fs_name, cols in tuned_feature_sets.items():
        for model_name, pipe, grid in search_specs:
            search = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=4)
            search.fit(train[cols], train["target_class"])
            best_estimators[(model_name, fs_name)] = search

            val_pred = search.predict(val[cols])
            val_proba = search.predict_proba(val[cols])
            tuned_results.append({
                "Модель": f"{model_name} (tuned)",
                "Признаки": fs_name,
                "CV Macro F1": search.best_score_,
                "Val Macro F1": f1_score(val["target_class"], val_pred, average="macro"),
                "Val BalAcc": balanced_accuracy_score(val["target_class"], val_pred),
                "Val LogLoss": log_loss(val["target_class"], val_proba, labels=CLASS_LABELS),
                "Лучшие параметры": str(search.best_params_),
            })

tuned_df = pd.DataFrame(tuned_results)
display(tuned_df.style.format({
    "CV Macro F1": "{:.4f}",
    "Val Macro F1": "{:.4f}",
    "Val BalAcc": "{:.4f}",
    "Val LogLoss": "{:.4f}",
}))

# %%
lr_cv_df = pd.DataFrame(best_estimators[("LogReg", "base + vol (14)")].cv_results_)
lr_bal = lr_cv_df[
    (lr_cv_df["param_clf__class_weight"] == "balanced")
    & (lr_cv_df["param_clf__l1_ratio"].isin([0.0, 1.0]))
    & (lr_cv_df["param_scaler"].astype(str) == "StandardScaler()")
].copy()
lr_bal["Регуляризация"] = lr_bal["param_clf__l1_ratio"].map({0.0: "L2 (lbfgs)", 1.0: "L1 (saga)"})

knn_cv_df = pd.DataFrame(best_estimators[("KNN", "base + vol (14)")].cv_results_)
knn_slice = knn_cv_df[
    (knn_cv_df["param_pca"] == "passthrough")
    & (knn_cv_df["param_clf__metric"] == "manhattan")
    & (knn_cv_df["param_clf__weights"] == "distance")
].copy()
knn_slice["Scaler"] = knn_slice["param_scaler"].astype(str)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
sns.lineplot(data=lr_bal, x="param_clf__C", y="mean_test_score", hue="Регуляризация", marker="o", ax=axes[0])
axes[0].set_xscale("log")
axes[0].set_title("LogReg (base + vol, StandardScaler, balanced): CV Macro F1 от C")
axes[0].set_xlabel("C (обратная сила регуляризации)")
axes[0].set_ylabel("CV Macro F1")

sns.lineplot(data=knn_slice, x="param_clf__n_neighbors", y="mean_test_score", hue="Scaler", marker="o", ax=axes[1])
axes[1].set_title("KNN (base + vol, manhattan, distance): CV Macro F1 от k")
axes[1].set_xlabel("Число соседей k")
axes[1].set_ylabel("CV Macro F1")

plt.tight_layout()
plt.show()

# %% [markdown]
# По итогам подбора гиперпараметров:
# - Для обеих моделей набор `base + vol (14)` стабильно обходит базовые 8 признаков и на CV, и на `val`.
# - `LogReg` после тюнинга на `base + vol` подняла `CV Macro F1` до 0.3593 (`StandardScaler`, L1, `C = 0.1`, `class_weight="balanced"`). На `val` сам тюнинг почти не изменил качество (0.3182 против 0.3187 до тюнинга), а `Val LogLoss` остался выше `Dummy (prior)` (1.1956 против 1.1062), так как `class_weight="balanced"` сдвигает вероятности к равномерным ради `Macro F1`.
# - У `KNN` на `base + vol` сетка выбрала `k = 11` (`euclidean`, `distance`, `StandardScaler`, `CV = 0.3415`, `Val Macro F1 = 0.3257`), а на срезе `manhattan` пик лежит около `k = 19` (`0.3404`) с дальнейшим падением при больших `k`. При малом `k = 11` и `weights="distance"` вероятности получаются слишком резкими (`Val LogLoss = 3.3186`).

# %% [markdown]
# ## 5. Финальная оценка на отложенном `test` (2023-2025) и анализ ошибок
#
# Один раз проверяем выбранные модели (`LogReg` и `KNN` на `base + vol`) на отложенном `test` в двух вариантах: обученные на `train` (2010-2019) и дообученные на полном `train + val` (2010-2022, без разрыва на декабрь 2019, с тем же пуржингом перед `test`).

# %%
best_lr = best_estimators[("LogReg", "base + vol (14)")].best_estimator_
best_knn = best_estimators[("KNN", "base + vol (14)")].best_estimator_
train_val = split_by_dates(
    full_df,
    splits={"train_val": ("2010-01-01", "2022-12-31")},
    feature_cols=all_feature_cols,
)["train_val"]

final_specs = [
    ("Dummy (prior)", DummyClassifier(strategy="prior"), train, base_cols, True),
    ("Dummy (stratified)", DummyClassifier(strategy="stratified", random_state=42), train, base_cols, False),
    ("LogReg (tuned, train)", best_lr, train, vol_cols, True),
    ("KNN (tuned, train)", best_knn, train, vol_cols, True),
    ("LogReg (tuned, train+val)", best_lr, train_val, vol_cols, True),
    ("KNN (tuned, train+val)", best_knn, train_val, vol_cols, True),
]

test_rows = []
test_preds = {}

for name, estimator, fit_df, cols, calc_ll in final_specs:
    model = clone(estimator)
    model.fit(fit_df[cols], fit_df["target_class"])
    pred = model.predict(test[cols])
    per_f1 = f1_score(test["target_class"], pred, labels=CLASS_LABELS, average=None)
    ll = log_loss(test["target_class"], model.predict_proba(test[cols]), labels=CLASS_LABELS) if calc_ll else np.nan
    test_preds[name] = (pred, model)
    test_rows.append({
        "Модель": name,
        "Test Macro F1": float(per_f1.mean()),
        "Test BalAcc": float(balanced_accuracy_score(test["target_class"], pred)),
        "Test LogLoss": float(ll) if calc_ll else np.nan,
        "F1 (-1)": float(per_f1[0]),
        "F1 (0)": float(per_f1[1]),
        "F1 (+1)": float(per_f1[2]),
    })

    if name == "Dummy (stratified)":
        past_test = past_return_class(test["ret_21d"])
        past_f1 = f1_score(test["target_class"], past_test, labels=CLASS_LABELS, average=None)
        test_rows.append({
            "Модель": "Past 21d class (momentum)",
            "Test Macro F1": float(past_f1.mean()),
            "Test BalAcc": float(balanced_accuracy_score(test["target_class"], past_test)),
            "Test LogLoss": np.nan,
            "F1 (-1)": float(past_f1[0]),
            "F1 (0)": float(past_f1[1]),
            "F1 (+1)": float(past_f1[2]),
        })

test_table = pd.DataFrame(test_rows)
display(test_table.style.format({
    "Test Macro F1": "{:.4f}",
    "Test BalAcc": "{:.4f}",
    "Test LogLoss": "{:.4f}",
    "F1 (-1)": "{:.4f}",
    "F1 (0)": "{:.4f}",
    "F1 (+1)": "{:.4f}",
}, na_rep="-"))

# %%
pr_rows = []
for name in ["LogReg (tuned, train+val)", "KNN (tuned, train+val)"]:
    pred, _ = test_preds[name]
    prec, rec, f1_vals, sup = precision_recall_fscore_support(
        test["target_class"], pred, labels=CLASS_LABELS, zero_division=0
    )
    for cls, p, r, f, s in zip(CLASS_LABELS, prec, rec, f1_vals, sup):
        pr_rows.append({
            "Модель": name,
            "Класс": cls,
            "Precision": p,
            "Recall": r,
            "F1": f,
            "Поддержка": int(s),
        })

pr_table = pd.DataFrame(pr_rows)
display(pr_table.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"}))

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, name in zip(axes, ["LogReg (tuned, train+val)", "KNN (tuned, train+val)"]):
    pred, _ = test_preds[name]
    cm = confusion_matrix(test["target_class"], pred, labels=CLASS_LABELS, normalize="true")
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=["-1", "0", "+1"],
        yticklabels=["-1", "0", "+1"],
        vmin=0,
        vmax=0.65,
        ax=ax,
    )
    ax.set_title(f"{name}\n(нормировка по истинным классам)")
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
plt.tight_layout()
plt.show()

# %%
signal_rows = []
for name in ["LogReg (tuned, train+val)", "KNN (tuned, train+val)"]:
    pred, _ = test_preds[name]
    tmp = test[["target_return"]].copy()
    tmp["pred"] = pred
    summary = tmp.groupby("pred")["target_return"].agg(["count", "mean", "median"])
    summary["Модель"] = name
    signal_rows.append(summary.reset_index())

signal_df = pd.concat(signal_rows, ignore_index=True)[["Модель", "pred", "count", "mean", "median"]]
signal_df["mean"] *= 100
signal_df["median"] *= 100
signal_df = signal_df.rename(columns={
    "pred": "Предсказанный класс",
    "count": "Прогнозов",
    "mean": "Средняя факт. доходность, %",
    "median": "Медианная факт. доходность, %",
})
display(signal_df.style.format({
    "Средняя факт. доходность, %": "{:+.2f}",
    "Медианная факт. доходность, %": "{:+.2f}",
}))

# %%
lr_pred_test, lr_final_model = test_preds["LogReg (tuned, train+val)"]
knn_pred_test, _ = test_preds["KNN (tuned, train+val)"]

eval_detail = test[["Date", "Ticker", "target_class"]].copy()
eval_detail["year"] = eval_detail["Date"].dt.year
eval_detail["lr_pred"] = lr_pred_test
eval_detail["knn_pred"] = knn_pred_test

ticker_scores = pd.DataFrame([
    {
        "Ticker": ticker,
        "LogReg Macro F1": f1_score(g["target_class"], g["lr_pred"], average="macro"),
        "KNN Macro F1": f1_score(g["target_class"], g["knn_pred"], average="macro"),
    }
    for ticker, g in eval_detail.groupby("Ticker")
]).sort_values("LogReg Macro F1", ascending=False)

year_scores = pd.DataFrame([
    {
        "Год": year,
        "LogReg Macro F1": f1_score(g["target_class"], g["lr_pred"], average="macro"),
        "KNN Macro F1": f1_score(g["target_class"], g["knn_pred"], average="macro"),
    }
    for year, g in eval_detail.groupby("year")
])

display(ticker_scores.style.format({"LogReg Macro F1": "{:.4f}", "KNN Macro F1": "{:.4f}"}))
display(year_scores.style.format({"LogReg Macro F1": "{:.4f}", "KNN Macro F1": "{:.4f}"}))

# %%
coefs = pd.DataFrame(
    lr_final_model.named_steps["clf"].coef_.T,
    index=vol_cols,
    columns=["Класс -1 (падение)", "Класс 0 (нейтрально)", "Класс +1 (рост)"],
)
fig, ax = plt.subplots(figsize=(8.5, 5.5))
sns.heatmap(coefs, annot=True, fmt=".2f", center=0, cmap="coolwarm", ax=ax)
ax.set_title("Коэффициенты LogReg (tuned, train+val) по классам")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Итоги
#
# - **Результаты на `test` (2023-2025).** Обе модели обошли все бейзлайны по ключевой метрике `Macro F1`: `Dummy (prior)` = 0.2151, `Past 21d class` = 0.3074, `Dummy (stratified)` = 0.3378. У `LogReg (tuned)` получилось **0.3640** при обучении на `train` (**0.3608** на `train + val`), у `KNN (tuned)` - **0.3643** (**0.3602** на `train + val`). По `Macro F1` модели близки, но **`LogisticRegression` надёжнее**: выше `Balanced Accuracy` (0.388 против 0.361), ровнее качество по классам (у KNN слабый класс `-1`: `F1 = 0.224`, `Recall = 0.229`) и заметно адекватнее вероятности (`LogLoss = 1.096` против `1.958` у KNN при `k = 11`). При этом по `LogLoss` даже `LogReg` уступает `Dummy (prior)` (`1.058`) из-за `class_weight="balanced"`, который намеренно выравнивает вероятности ради `Macro F1`.
# - **Что дало основной сигнал.** Главный вклад внесли признаки волатильности (`base + volatility`, 14 фич). L1-регуляризация в `LogReg` занулила короткие лаги доходностей (`ret_1d`, `ret_5d`, `close_to_sma_21`), оставив наибольшие веса на `intraday_range_21` (+0.44 на `-1`), `vol_63d` (-0.28 на `0`, +0.20 на `+1`), `vol_21d` и `vol_ratio_21_63` (противоположные знаки `vol_21d` и `vol_63d` связаны с их мультиколлинеарностью). Фактически модель лучше всего отличает спокойный боковик (`0`) от сильных движений.
# - **Проверка по доходностям и поклассовым метрикам.** У `LogReg (train + val)` на классе `+1` высокая точность (`Precision = 0.629` при `Recall = 0.262`), поэтому при прогнозе `+1` медианная реальная доходность составила **+5.07%** (средняя +4.93% на 1 449 прогнозах) против **+1.67%** при прогнозе `0`. Для прогноза `-1` средняя доходность остаётся положительной (+2.56%), потому что 2023-2025 был растущим рынком, а линейная модель путает высокую волатильность при падении и при росте.
# - **Устойчивость и ограничения.** Качество заметно плавает по годам (у `LogReg` просадка в спокойном растущем 2024 до 0.3118 против 0.3684 в 2023 и 0.3877 в 2025) и по тикерам (от 0.310 у `JPM` до 0.392 у `AMZN`). Линейной модели не хватает нелинейных взаимодействий (например, «высокая волатильность + направление тренда»), а `KNN` чувствителен к шуму в расстояниях.
# - **Дальше:** сравнить эти результаты с треком регрессии на том же `test` (переведя регрессионные прогнозы в те же классы ±3%), а в чекпоинте 4 перейти к градиентному бустингу, нейросетям и внешним рыночным факторам (S&P 500, VIX).
