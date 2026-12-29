"""ฝึกและตรวจ validation สองรอบ แล้วบันทึกโมเดลสุดท้าย โดยไม่ให้คะแนน Test.

รันจากที่ใดก็ได้: python <project>/scripts/code_train.py
"""

import json

import joblib
import numpy as np
import pandas as pd

from experiment_common import (
    ROOT, read_plan, plan_hash, paths, load_data, fit_pipeline,
    coefficient_rows, prediction_table, metrics, plot_predictions, save_csv, versions,
)


def main():
    plan = read_plan()
    result_dir, model_dir = paths(plan)
    # เก็บแผนและเวอร์ชันก่อนคำนวณคะแนนใด ๆ
    lock_path = result_dir / "locked_plan.json"
    locked_record = {"plan_sha256": plan_hash(), "plan": plan, "versions": versions()}
    if lock_path.exists():
        existing = json.loads(lock_path.read_text(encoding="utf-8"))
        if existing["plan_sha256"] != plan_hash():
            raise ValueError("Plan changed for an existing run. Create a separately named experiment.")
    else:
        lock_path.write_text(json.dumps(locked_record, ensure_ascii=False, indent=2), encoding="utf-8")

    _, eligible = load_data(plan)
    all_predictions, all_metrics, coefficients, diagnostics, membership = [], [], [], [], []

    for fold in plan["folds"]:
        train = eligible.loc[eligible.year_month.le(pd.Period(fold["train_end"], freq="M"))].copy()
        validation = eligible.loc[eligible.year_month.between(
            pd.Period(fold["validation_start"], freq="M"), pd.Period(fold["validation_end"], freq="M")
        )].copy()
        assert len(train) == fold["expected_train_rows"]
        assert len(validation) == fold["expected_validation_rows"]
        assert train.year_month.max() < validation.year_month.min()
        for role, table in [("train", train), ("validation", validation)]:
            member = table[["province", "year_month"]].copy()
            member["stage"], member["role"] = fold["name"], role
            membership.append(member)
        models = {}
        for name in ["A", "B"]:
            models[name], diagnostic = fit_pipeline(plan, name, train)
            diagnostic["stage"] = fold["name"]
            diagnostics.append(diagnostic)
            coefficients.extend(coefficient_rows(models[name], name, fold["name"]))
        predictions = prediction_table(plan, validation, models, fold["name"])
        scores = metrics(predictions, fold["name"])
        all_predictions.append(predictions)
        all_metrics.append(scores)
        plot_predictions(predictions, fold["name"], result_dir / f"{fold['name']}.png")

    oof = pd.concat(all_predictions, ignore_index=True)
    assert not oof.duplicated(["province", "year_month", "model"]).any()
    all_metrics.append(metrics(oof, "validation_pooled"))

    final_train = eligible.loc[eligible.year_month.le(pd.Period(plan["final_train_end"], freq="M"))].copy()
    assert len(final_train) == plan["expected_final_train_rows"]
    assert final_train.year_month.max() < pd.Period(plan["test_start"], freq="M")
    member = final_train[["province", "year_month"]].copy()
    member["stage"], member["role"] = "final", "train"
    membership.append(member)

    for name in ["A", "B"]:
        model, diagnostic = fit_pipeline(plan, name, final_train)
        diagnostic["stage"] = "final"
        diagnostics.append(diagnostic)
        coefficients.extend(coefficient_rows(model, name, "final"))
        bundle = {
            "pipeline": model, "model": name, "features": plan[f"features_{name}"],
            "plan_sha256": plan_hash(), "data_sha256": plan["input_sha256"],
            "train_end": plan["final_train_end"], "train_rows": len(final_train),
            "availability_assumption": plan["availability_assumption"], "versions": versions(),
        }
        model_path = model_dir / f"model_{name}.sav"
        joblib.dump(bundle, model_path)
        loaded = joblib.load(model_path)
        # ตรวจการบันทึก–โหลดด้วยข้อมูลฝึก โดยยังไม่ให้คะแนน Test
        np.testing.assert_allclose(
            model.predict(final_train[bundle["features"]]),
            loaded["pipeline"].predict(final_train[bundle["features"]]), rtol=0, atol=0,
        )

    score_table = pd.concat(all_metrics, ignore_index=True)
    save_csv(oof, result_dir / "validation_predictions.csv")
    save_csv(score_table, result_dir / "validation_metrics.csv")
    save_csv(pd.DataFrame(coefficients), result_dir / "coefficients.csv")
    save_csv(pd.DataFrame(diagnostics), result_dir / "fit_diagnostics.csv")
    save_csv(pd.concat(membership, ignore_index=True), result_dir / "train_validation_membership.csv")
    print(score_table.loc[score_table.province.eq("ALL")].to_string(index=False))
    print("Final A/B models saved with 191 training rows. No test metrics calculated by code_train.py.")
    print("Results:", result_dir)


if __name__ == "__main__":
    main()
