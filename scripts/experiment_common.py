"""Shared data checks, fixed OLS pipelines and reporting for the locked experiment."""

from pathlib import Path
import hashlib
import json
import platform

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = ROOT / "docs" / "experiment_plan.json"
PROVINCE_LABELS = {
    "เชียงใหม่": "Chiang Mai", "เชียงราย": "Chiang Rai",
    "ลำปาง": "Lampang", "แม่ฮ่องสอน": "Mae Hong Son",
}
MODELS = ["A", "B", "SeasonalNaive"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_plan():
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    if sha256(ROOT / plan["input_file"]) != plan["input_sha256"]:
        raise ValueError("Input data changed. Review the locked plan before running a new experiment.")
    return plan


def plan_hash():
    return sha256(PLAN_PATH)


def paths(plan):
    result_dir = ROOT / "results" / plan["run_id"]
    model_dir = ROOT / "models" / plan["run_id"]
    result_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    return result_dir, model_dir


def save_csv(table, path):
    table.to_csv(path, index=False, encoding="utf-8-sig")


def load_data(plan):
    """Recompute eligibility instead of trusting saved ready_* flags."""
    table = pd.read_csv(ROOT / plan["input_file"])
    table["year_month"] = pd.PeriodIndex(table["year_month"], freq="M")
    table = table.sort_values(["year_month", "province"]).reset_index(drop=True)
    assert table[["province", "year_month"]].notna().all().all()
    assert not table.duplicated(["province", "year_month"]).any()
    expected = set(pd.MultiIndex.from_product([
        plan["categories"]["province"], pd.period_range("2019-01", "2026-09", freq="M")
    ]).tolist())
    assert set(table[["province", "year_month"]].itertuples(index=False, name=None)) == expected
    for column in ["visitors_total", "visitors_lag1", "visitors_lag12", "pm25_lag1"]:
        table[column] = pd.to_numeric(table[column], errors="raise")
        assert not np.isinf(table[column]).any()
        assert table[column].dropna().ge(0).all()
    for lag in [1, 12]:
        reference = table[["province", "year_month", "visitors_total"]].copy()
        reference["year_month"] += lag
        reference = reference.rename(columns={"visitors_total": "expected"})
        check = table.merge(reference, on=["province", "year_month"], how="left", validate="one_to_one")
        pd.testing.assert_series_equal(check[f"visitors_lag{lag}"], check["expected"], check_names=False)
    table["month"] = table["year_month"].dt.month
    available = table["pm25_lag1"].notna()
    source_month = pd.PeriodIndex(table.loc[available, "pm25_source_month"], freq="M")
    assert (source_month + 1 == pd.PeriodIndex(table.loc[available, "year_month"], freq="M")).all()
    assert table.loc[available, "pm25_coverage"].ge(0.8).all()
    mask = table[[plan["target"], "visitors_lag1", "visitors_lag12", "pm25_lag1"]].notna().all(axis=1)
    eligible = table.loc[mask].copy()
    assert len(eligible) == 219, "Eligibility differs from the locked data audit."
    return table, eligible


def make_pipeline(plan, model_name):
    numeric = [column for column in plan[f"features_{model_name}"] if column not in ["province", "month"]]
    encoder = OneHotEncoder(
        categories=[plan["categories"]["province"], plan["categories"]["month"]],
        drop="first", handle_unknown="error", sparse_output=False,
    )
    transformer = ColumnTransformer([
        ("categories", encoder, ["province", "month"]),
        ("numeric", "passthrough", numeric),
    ], remainder="drop")
    return Pipeline([("features", transformer), ("regression", LinearRegression(fit_intercept=True))])


def fit_pipeline(plan, name, train):
    model = make_pipeline(plan, name)
    model.fit(train[plan[f"features_{name}"]], train[plan["target"]])
    design = model.named_steps["features"].transform(train[plan[f"features_{name}"]])
    full_design = np.column_stack([np.ones(len(train)), design])
    rank = int(np.linalg.matrix_rank(full_design))
    columns = full_design.shape[1]
    assert rank == columns, f"{name}: design matrix is rank deficient ({rank}/{columns})."
    diagnostic = {
        "model": name, "train_rows": len(train), "design_columns_including_intercept": columns,
        "design_rank": rank, "train_first_month": str(train.year_month.min()),
        "train_last_month": str(train.year_month.max()),
    }
    return model, diagnostic


def coefficient_rows(model, name, stage):
    reg = model.named_steps["regression"]
    names = model.named_steps["features"].get_feature_names_out()
    rows = [{"stage": stage, "model": name, "feature": "intercept", "coefficient": reg.intercept_}]
    rows.extend({"stage": stage, "model": name, "feature": feature, "coefficient": value}
                for feature, value in zip(names, reg.coef_))
    return rows


def prediction_table(plan, evaluation, models, stage):
    tables = []
    for name in MODELS:
        result = evaluation.copy()
        result["stage"] = stage
        result["model"] = name
        result["actual"] = result[plan["target"]]
        if name == "SeasonalNaive":
            result["prediction"] = evaluation["visitors_lag12"].to_numpy()
        else:
            result["prediction"] = models[name].predict(evaluation[plan[f"features_{name}"]])
        assert np.isfinite(result["prediction"]).all()
        result["error"] = result["prediction"] - result["actual"]
        result["absolute_error"] = result["error"].abs()
        tables.append(result)
    combined = pd.concat(tables, ignore_index=True)
    keys = ["province", "year_month"]
    keysets = [set(t[keys].itertuples(index=False, name=None)) for t in tables]
    assert keysets[0] == keysets[1] == keysets[2]
    return combined


def metrics(predictions, stage):
    rows = []
    for name in MODELS:
        model_rows = predictions.loc[predictions.model.eq(name)]
        groups = [("ALL", model_rows)] + list(model_rows.groupby("province", sort=True))
        for province, part in groups:
            rows.append({
                "stage": stage, "model": name, "province": province, "n": len(part),
                "MAE": mean_absolute_error(part.actual, part.prediction),
                "RMSE": np.sqrt(mean_squared_error(part.actual, part.prediction)),
                "negative_predictions": int(part.prediction.lt(0).sum()),
            })
    return pd.DataFrame(rows)


def plot_predictions(predictions, title, path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for axis, (province, label) in zip(axes.flat, PROVINCE_LABELS.items()):
        part = predictions.loc[predictions.province.eq(province)].sort_values("year_month")
        actual = part.loc[part.model.eq("A")]
        axis.plot(actual.year_month.dt.to_timestamp(), actual.actual, "ko-", label="Actual", linewidth=1.8, markersize=3)
        for name in MODELS:
            subset = part.loc[part.model.eq(name)]
            axis.plot(subset.year_month.dt.to_timestamp(), subset.prediction, marker=".", label=name)
        axis.set_title(label)
        axis.set_ylabel("Visitors (reported count)")
        axis.tick_params(axis="x", rotation=35)
        axis.grid(alpha=0.25)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def versions():
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__, "joblib": joblib.__version__, "matplotlib": matplotlib.__version__}
