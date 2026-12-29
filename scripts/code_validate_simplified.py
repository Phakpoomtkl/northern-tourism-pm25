"""ทดลอง A2/B2 บน Validation เดิมเท่านั้น โดยไม่แตะผลทดลองหลักหรือประเมิน Test ใหม่."""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from experiment_common import (
    ROOT, PROVINCE_LABELS, read_plan, load_data, sha256,
    save_csv, coefficient_rows, versions,
)

NEW_PLAN_PATH = ROOT / "docs" / "experiment_plan_simplified.json"
METHODS = ["A", "B", "A2", "B2", "SeasonalNaive"]


def measure(predictions, stage):
    rows = []
    for name, model_rows in predictions.groupby("model", sort=False):
        for province, part in [("ALL", model_rows)] + list(model_rows.groupby("province")):
            error = part.prediction.to_numpy() - part.actual.to_numpy()
            rows.append({
                "stage": stage, "model": name, "province": province, "n": len(part),
                "MAE": np.abs(error).mean(), "RMSE": np.sqrt(np.mean(error ** 2)),
                "negative_predictions": int(part.prediction.lt(0).sum()),
            })
    return pd.DataFrame(rows)


def plot_comparison(predictions, title, path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    styles = {"A": ":", "B": ":", "A2": "-", "B2": "-", "SeasonalNaive": "--"}
    for axis, (province, label) in zip(axes.flat, PROVINCE_LABELS.items()):
        part = predictions.loc[predictions.province.eq(province)].sort_values("year_month")
        actual = part.loc[part.model.eq("A")]
        axis.plot(pd.PeriodIndex(actual.year_month, freq="M").to_timestamp(), actual.actual,
                  color="black", marker="o", label="Actual", linewidth=2, markersize=3)
        for name in METHODS:
            subset = part.loc[part.model.eq(name)]
            axis.plot(pd.PeriodIndex(subset.year_month, freq="M").to_timestamp(), subset.prediction,
                      linestyle=styles[name], label=name, linewidth=1.3)
        axis.set_title(label)
        axis.set_ylabel("Visitors (reported count)")
        axis.tick_params(axis="x", rotation=35)
        axis.grid(alpha=0.25)
    axes.flat[0].legend(fontsize=8, ncol=2)
    fig.suptitle(title)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def make_comparisons(scores):
    rows = []
    for (stage, province), part in scores.groupby(["stage", "province"]):
        part = part.set_index("model")
        for reference, candidate in [("A", "A2"), ("B", "B2"), ("A2", "B2"),
                                     ("SeasonalNaive", "A2"), ("SeasonalNaive", "B2")]:
            row = {"stage": stage, "province": province, "reference": reference, "candidate": candidate}
            for metric in ["MAE", "RMSE"]:
                old, new = part.loc[reference, metric], part.loc[candidate, metric]
                row[f"{metric}_reduction_pct"] = 100 * (old - new) / old if old else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def write_report(result_dir, scores, comparisons, errors):
    overall = scores.loc[scores.province.eq("ALL")]
    pooled = overall.loc[overall.stage.eq("validation_pooled")].set_index("model")
    lines = [
        "# การทดลองเพิ่มเติม A2 และ B2 บน Validation เดิม", "",
        "เป็นการวิเคราะห์เพิ่มเติมหลังเห็นผล Test ของการทดลองหลักแล้ว "
        "ครั้งนี้ประเมินเฉพาะ Validation ปี 2567 และ 2568 ไม่ทำนายหรือคำนวณคะแนน Test ปี 2569 ใหม่ "
        "และไม่เปลี่ยนไฟล์ผลทดลองหลัก", "",
        "## ตัวแปรและแถวข้อมูล", "",
        "- A2: จังหวัด + visitors_lag12",
        "- B2: จังหวัด + visitors_lag12 + pm25_lag1",
        "- ตัด month และ visitors_lag1 ออกจากตัวแปรทั้งคู่ ใช้ Linear Regression แบบ OLS เดิม",
        "- จังหวัดทำ one-hot โดยเชียงใหม่เป็นหมวดอ้างอิง ไม่มี scaling, imputation, regularization หรือ clipping",
        "- ใช้แถวเดิมทุกแถว รวมเงื่อนไขความพร้อม lag1 ของการทดลองหลัก แม้ไม่ได้ใช้ lag1 ในสมการ "
        "เพื่อไม่ให้ผลจากการเปลี่ยนตัวแปรปะปนกับผลจากการเปลี่ยนตัวอย่าง",
        "- รอบ 1: Train 95 / Validation 48; รอบ 2: Train 143 / Validation 48",
        "- ข้อมูลและสมมติฐานวันเผยแพร่เหมือนการทดลองหลัก ยังไม่ได้ยืนยันการใช้งานจริง ณ วันพยากรณ์", "",
        "## ผลภาพรวม", "",
        "| ช่วง | วิธี | จำนวนแถว | MAE | RMSE | ค่าทำนายติดลบ |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in overall.itertuples(index=False):
        lines.append(f"| {row.stage} | {row.model} | {row.n} | {row.MAE:,.2f} | {row.RMSE:,.2f} | {row.negative_predictions} |")
    lines += ["", "validation_pooled คำนวณจากคำทำนาย 96 แถวใหม่ ไม่ใช่การเฉลี่ย RMSE ของสองรอบ", "",
              "## ผลของการลดตัวแปรและการเพิ่มฝุ่น", ""]
    for reference, candidate in [("A", "A2"), ("B", "B2"), ("A2", "B2"), ("SeasonalNaive", "B2")]:
        percentage = 100 * (pooled.loc[reference, "MAE"] - pooled.loc[candidate, "MAE"]) / pooled.loc[reference, "MAE"]
        lines.append(f"- {candidate} เทียบ {reference}: MAE Validation รวมลดลง {percentage:.2f}% "
                     "(ค่าลบหมายถึงผิดพลาดมากขึ้น)")
    for stage in ["validation_2567", "validation_2568"]:
        part = overall.loc[overall.stage.eq(stage)].set_index("model")
        best = part.MAE.idxmin()
        lines.append(f"- {stage}: วิธีที่มี MAE ต่ำสุดคือ {best} ({part.loc[best, 'MAE']:,.2f})")
    lines += ["", "## แถวที่คลาดเคลื่อนสูงสำหรับ A2/B2", "",
              "| วิธี | จังหวัด | เดือน | ค่าจริง | ค่าทำนาย | ทำนาย − จริง |",
              "|---|---|---|---:|---:|---:|"]
    for name in ["A2", "B2"]:
        for row in errors.loc[errors.model.eq(name)].head(3).itertuples(index=False):
            lines.append(f"| {name} | {row.province} | {row.year_month} | {row.actual:,.0f} | {row.prediction:,.2f} | {row.error:,.2f} |")
    lines += ["", "## ขอบเขตการสรุป", "",
              "- ผลนี้ใช้ตรวจความไวต่อการลดตัวแปร ไม่ใช่หลักฐานทดสอบอิสระของโมเดลใหม่ เพราะเลือกแนวทางหลังเห็นผลครั้งแรกแล้ว",
              "- แม้คะแนนดีขึ้น ก็ยังห้ามนำคะแนน Test เดิมของ A/B มาอ้างว่าเป็นคะแนน Test ของ A2/B2",
              "- ยังไม่ได้ฝึกโมเดลสุดท้ายใหม่หรือประเมินปี 2569 ซ้ำ",
              "- ยังมีข้อมูลช่วงโควิด จำนวนช่วงปีจำกัด และหลายจังหวัดในเดือนเดียวกันไม่ได้เป็นอิสระทั้งหมด",
              "- การตัดสองกลุ่มตัวแปรพร้อมกันยังแยกไม่ได้ว่าการเปลี่ยนคะแนนเกิดจาก month หรือ lag1 โดยเฉพาะ",
              "- การลดตัวแปรไม่เพิ่มข้อมูลปี 2564 และไม่แก้ข้อจำกัดวันเผยแพร่หรือฉบับปรับปรุง",
              "- ค่าแฮชข้อมูลและต้นฉบับผล Validation ถูกล็อกไว้ก่อนคำนวณคะแนนของ A2/B2",
              "- ดู metrics_comparison.csv สำหรับคะแนนรายจังหวัด และ improvements.csv สำหรับเปอร์เซ็นต์เปรียบเทียบ", ""]
    (result_dir / "report_th.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    original_plan = read_plan()
    plan = json.loads(NEW_PLAN_PATH.read_text(encoding="utf-8"))
    assert plan["input_sha256"] == original_plan["input_sha256"]
    assert sha256(ROOT / plan["original_validation_predictions"]) == plan["original_validation_sha256"]
    assert plan["folds"] == original_plan["folds"]
    protected_path = ROOT / "docs" / "simplified_experiment_original_files.json"
    protected = json.loads(protected_path.read_text(encoding="utf-8"))
    for path, expected in protected.items():
        assert sha256(ROOT / path) == expected, f"Original artifact changed: {path}"

    result_dir = ROOT / "results" / plan["run_id"]
    model_dir = ROOT / "models" / plan["run_id"]
    result_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    lock = {"plan_sha256": sha256(NEW_PLAN_PATH), "plan": plan, "versions": versions()}
    lock_path = result_dir / "locked_plan.json"
    if lock_path.exists():
        assert json.loads(lock_path.read_text(encoding="utf-8"))["plan_sha256"] == lock["plan_sha256"]
    else:
        lock_path.write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8")

    _, eligible = load_data(original_plan)
    development = eligible.loc[eligible.year_month.lt(pd.Period("2026-01", freq="M"))].copy()
    # ไม่มีการสร้างชุด Test หรือ predict ปี 2569 ในสคริปต์นี้
    old_predictions = pd.read_csv(ROOT / plan["original_validation_predictions"])
    old_predictions["year_month"] = pd.PeriodIndex(old_predictions["year_month"], freq="M")
    new_predictions, coefficients, diagnostics, membership = [], [], [], []

    for fold in plan["folds"]:
        train = development.loc[development.year_month.le(pd.Period(fold["train_end"], freq="M"))].copy()
        validation = development.loc[development.year_month.between(
            pd.Period(fold["validation_start"], freq="M"), pd.Period(fold["validation_end"], freq="M")
        )].copy()
        assert len(train) == fold["expected_train_rows"]
        assert len(validation) == fold["expected_validation_rows"]
        assert train.year_month.max() < validation.year_month.min()
        old = old_predictions.loc[old_predictions.stage.eq(fold["name"]) & old_predictions.model.eq("A")]
        key = ["province", "year_month"]
        pd.testing.assert_frame_equal(
            validation[key + ["visitors_total"]].sort_values(key).reset_index(drop=True),
            old[key + ["actual"]].rename(columns={"actual": "visitors_total"}).sort_values(key).reset_index(drop=True),
        )
        for role, part in [("train", train), ("validation", validation)]:
            member = part[key].copy()
            member["stage"], member["role"] = fold["name"], role
            membership.append(member)
        for name in ["A2", "B2"]:
            numeric = [column for column in plan[f"features_{name}"] if column != "province"]
            transformer = ColumnTransformer([
                ("province", OneHotEncoder(categories=[original_plan["categories"]["province"]],
                    drop="first", sparse_output=False, handle_unknown="error"), ["province"]),
                ("numeric", "passthrough", numeric),
            ])
            model = Pipeline([("features", transformer), ("regression", LinearRegression())])
            model.fit(train[plan[f"features_{name}"]], train["visitors_total"])
            design = transformer.transform(train[plan[f"features_{name}"]])
            full = np.column_stack([np.ones(len(train)), design])
            rank = int(np.linalg.matrix_rank(full))
            assert rank == full.shape[1]
            diagnostics.append({"stage": fold["name"], "model": name, "train_rows": len(train),
                "design_columns_including_intercept": full.shape[1], "design_rank": rank})
            coefficients.extend(coefficient_rows(model, name, fold["name"]))
            model_path = model_dir / f"{fold['name']}_{name}.sav"
            joblib.dump({"pipeline": model, "features": plan[f"features_{name}"], "plan_sha256": lock["plan_sha256"],
                "scope": "validation_fold_only", "train_end": fold["train_end"], "train_rows": len(train)}, model_path)
            loaded = joblib.load(model_path)
            predicted = model.predict(validation[plan[f"features_{name}"]])
            np.testing.assert_allclose(predicted, loaded["pipeline"].predict(validation[loaded["features"]]), rtol=0, atol=0)
            assert np.isfinite(predicted).all()
            result = validation.copy()
            result["stage"], result["model"] = fold["name"], name
            result["actual"], result["prediction"] = result["visitors_total"], predicted
            result["error"] = result["prediction"] - result["actual"]
            result["absolute_error"] = result["error"].abs()
            new_predictions.append(result)

    new_predictions = pd.concat(new_predictions, ignore_index=True)
    combined = pd.concat([old_predictions, new_predictions], ignore_index=True)
    assert not combined.duplicated(["stage", "province", "year_month", "model"]).any()
    assert combined.year_month.lt(pd.Period("2026-01", freq="M")).all()
    assert combined.groupby("model").size().eq(96).all()
    for name in METHODS:
        current = combined.loc[combined.model.eq(name), ["stage", "province", "year_month", "actual"]]
        reference = combined.loc[combined.model.eq("A"), ["stage", "province", "year_month", "actual"]]
        pd.testing.assert_frame_equal(current.sort_values(["stage", "province", "year_month"]).reset_index(drop=True),
                                      reference.sort_values(["stage", "province", "year_month"]).reset_index(drop=True))
    scores = pd.concat([measure(combined.loc[combined.stage.eq(fold["name"])], fold["name"])
                        for fold in plan["folds"]] + [measure(combined, "validation_pooled")], ignore_index=True)
    original_scores = pd.read_csv(ROOT / "results" / original_plan["run_id"] / "validation_metrics.csv")
    check = scores.merge(original_scores, on=["stage", "model", "province"], suffixes=("_now", "_original"), validate="one_to_one")
    assert len(check) == len(original_scores)
    np.testing.assert_allclose(check[["MAE_now", "RMSE_now"]], check[["MAE_original", "RMSE_original"]], rtol=1e-12)
    members = pd.concat(membership, ignore_index=True)
    old_members = pd.read_csv(ROOT / "results" / original_plan["run_id"] / "train_validation_membership.csv")
    old_members = old_members.loc[old_members.stage.ne("final")].copy()
    members["year_month"] = members["year_month"].astype(str)
    order = ["stage", "role", "province", "year_month"]
    pd.testing.assert_frame_equal(members[order].sort_values(order).reset_index(drop=True),
                                  old_members[order].sort_values(order).reset_index(drop=True))
    comparisons = make_comparisons(scores)
    errors = pd.concat([new_predictions.loc[new_predictions.model.eq(name)].nlargest(10, "absolute_error")
                        for name in ["A2", "B2"]], ignore_index=True)
    save_csv(new_predictions, result_dir / "validation_predictions_A2_B2.csv")
    save_csv(combined, result_dir / "validation_predictions_comparison.csv")
    save_csv(scores, result_dir / "metrics_comparison.csv")
    save_csv(comparisons, result_dir / "improvements.csv")
    save_csv(members, result_dir / "split_membership.csv")
    save_csv(pd.DataFrame(coefficients), result_dir / "coefficients.csv")
    save_csv(pd.DataFrame(diagnostics), result_dir / "fit_diagnostics.csv")
    save_csv(errors, result_dir / "validation_errors_largest.csv")
    for fold in plan["folds"]:
        plot_comparison(combined.loc[combined.stage.eq(fold["name"])],
                        f"Exploratory comparison: {fold['name']}", result_dir / f"{fold['name']}.png")
    write_report(result_dir, scores, comparisons, errors)
    for path, expected in protected.items():
        assert sha256(ROOT / path) == expected, f"Original artifact changed: {path}"
    print(scores.loc[scores.province.eq("ALL")].to_string(index=False))
    print("Original files unchanged; no Test predictions or scores calculated.")
    print("Report:", result_dir / "report_th.md")


if __name__ == "__main__":
    main()
