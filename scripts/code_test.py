"""โหลดโมเดลที่ล็อกไว้และประเมิน Test มกราคม–กรกฎาคม 2569 โดยไม่ฝึกใหม่."""

import json

import joblib
import numpy as np
import pandas as pd

from experiment_common import (
    ROOT, read_plan, plan_hash, paths, load_data,
    prediction_table, metrics, plot_predictions, save_csv,
)


def write_report(result_dir, plan, test_scores, predictions):
    validation = pd.read_csv(result_dir / "validation_metrics.csv")
    lines = [
        "# ผลทดลองพยากรณ์ผู้เยี่ยมเยือนด้วย Linear Regression",
        "",
        "ดำเนินการตามแผน expanding-window สองรอบ โดยล็อกตัวแปรก่อนคำนวณคะแนน "
        "A และ B ใช้แถวฝึกและแถวประเมินเดียวกัน ต่างกันเฉพาะการเพิ่ม PM2.5 ย้อนหลังหนึ่งเดือน",
        "",
        "## สมมติฐานและขอบเขต",
        "",
        "เป็นการทดสอบย้อนหลังด้วยข้อมูลฉบับปัจจุบัน สมมติว่าทราบยอดผู้เยี่ยมเยือนและ PM2.5 "
        "ของเดือนก่อน ณ วันพยากรณ์ ยังไม่ได้ตรวจวันเผยแพร่จริงหรือสร้างชุดข้อมูลฉบับที่รู้ได้ในอดีต",
        "",
        "โมเดลแต่ละรอบคงที่ตลอดช่วงประเมิน แต่ปรับค่าตัวแปรย้อนหลังจากยอดจริงที่สังเกตได้ทีละเดือน "
        "จึงไม่ใช่การทำนายทุกเดือนพร้อมกันจากวันเริ่มต้นปี ไม่ได้นำยอด Test ไป fit โมเดล",
        "",
        "## จำนวนแถว",
        "",
        "- รอบ 1: Train 95 แถว / Validation ปี 2567 จำนวน 48 แถว",
        "- รอบ 2: Train 143 แถว / Validation ปี 2568 จำนวน 48 แถว",
        "- โมเดลสุดท้าย: Train ถึงปี 2568 จำนวน 191 แถว",
        "- Test มกราคม–กรกฎาคม 2569: 28 แถว หรือจังหวัดละ 7 เดือน",
        "",
        "## คะแนนภาพรวม",
        "",
        "MAE และ RMSE มีหน่วยเดียวกับยอดผู้เยี่ยมเยือนตามต้นทาง ค่ายิ่งต่ำยิ่งดี "
        "คะแนนรวมจังหวัดให้น้ำหนักแต่ละแถวเท่ากัน จังหวัดที่มียอดมากจึงอาจมีอิทธิพลต่อความคลาดเคลื่อนรวมมาก",
        "",
        "| ช่วง | วิธี | จำนวนแถว | MAE | RMSE | ค่าทำนายติดลบ |",
        "|---|---|---:|---:|---:|---:|",
    ]
    overall = pd.concat([validation.loc[validation.province.eq("ALL")],
                         test_scores.loc[test_scores.province.eq("ALL")]], ignore_index=True)
    for row in overall.itertuples(index=False):
        lines.append(f"| {row.stage} | {row.model} | {row.n} | {row.MAE:,.2f} | {row.RMSE:,.2f} | {row.negative_predictions} |")
    lines += ["", "คะแนน validation_pooled คำนวณจากคำทำนาย 96 แถวรวมกันใหม่ "
              "ไม่ใช่ค่าเฉลี่ย RMSE ของสองรอบ", "", "## ประโยชน์เพิ่มเติมของ PM2.5", ""]
    for stage in [fold["name"] for fold in plan["folds"]] + ["validation_pooled", "test_2569"]:
        rows = overall.loc[overall.stage.eq(stage)].set_index("model")
        a, b = rows.loc["A"], rows.loc["B"]
        improvement = 100 * (a.MAE - b.MAE) / a.MAE if a.MAE else float("nan")
        lines.append(f"- {stage}: MAE ของ B เทียบกับ A ลดลง {improvement:.2f}% "
                     f"(หากเป็นค่าลบหมายถึง B ผิดพลาดมากขึ้น); RMSE A = {a.RMSE:,.2f}, B = {b.RMSE:,.2f}")
    lines += ["", "## เดือนที่คลาดเคลื่อนสูงใน Test", "",
              "ตารางนี้ใช้ตรวจอธิบายผลภายหลังประเมิน ไม่ใช้เปลี่ยนแผนหรือปรับโมเดล", "",
              "| วิธี | จังหวัด | เดือน | ค่าจริง | ค่าทำนาย | ทำนาย − จริง |",
              "|---|---|---|---:|---:|---:|"]
    for name in ["A", "B", "SeasonalNaive"]:
        for row in predictions.loc[predictions.model.eq(name)].nlargest(3, "absolute_error").itertuples(index=False):
            lines.append(f"| {name} | {row.province} | {row.year_month} | {row.actual:,.0f} | "
                         f"{row.prediction:,.2f} | {row.error:,.2f} |")
    lines += [
        "", "ตัวเลขนี้เป็นผลเชิงพรรณนา ยังไม่ได้ทดสอบนัยสำคัญทางสถิติ "
        "และไม่ใช้คะแนน Test ย้อนกลับไปปรับตัวแปรหรือเลือกวิธี", "",
        "## การตรวจสอบและไฟล์ประกอบ", "",
        "- validation_metrics.csv และ test_metrics.csv: คะแนนรวมและแยกจังหวัด",
        "- validation_predictions.csv และ test_predictions.csv: ค่าจริง ค่าทำนาย ความคลาดเคลื่อน และที่มารายแถว",
        "- test_errors_largest.csv: 10 แถวที่คลาดเคลื่อนสูงสุดต่อวิธี สำหรับอธิบายผลโดยไม่ปรับโมเดลตาม Test",
        "- fit_diagnostics.csv: จำนวนแถวและอันดับเมทริกซ์ของแต่ละโมเดล",
        "- coefficients.csv: สัมประสิทธิ์และ intercept; หมวดอ้างอิงคือเชียงใหม่และมกราคม",
        "- train_validation_membership.csv และ test_membership.csv: จังหวัด–เดือนในแต่ละชุด",
        "- locked_plan.json และ test_run.json: แผน ค่าแฮช และข้อมูลเวอร์ชันสำหรับตรวจซ้ำ",
        "", "ไม่มีการปัดหรือบังคับค่าทำนายให้ไม่ติดลบ หากเกิดค่าติดลบเก็บไว้และนับในคะแนน", "",
        "## ข้อจำกัด", "",
        "- ขาดผู้เยี่ยมเยือนปี 2564 ทำให้ปี 2565 ไม่มี lag 12 และข้อมูลฝึกไม่ต่อเนื่อง",
        "- มีข้อมูลช่วงโควิดใน Train; ยังไม่ได้ทดลองตัดช่วงโควิดหรือใส่ตัวแปรนโยบาย",
        "- Validation มีเพียงสองช่วงปี และข้อมูลหลายจังหวัดในเดือนเดียวกันไม่เป็นอิสระทั้งหมด",
        "- Test มีเพียง 7 เดือน จึงยังสรุปความแม่นยำตลอดทั้งปีไม่ได้",
        "- ไม่ใช่การยืนยันว่า PM2.5 เป็นสาเหตุของการเปลี่ยนแปลงการท่องเที่ยว",
        "- หากเปลี่ยนวันพยากรณ์หรือระยะเผยแพร่ ต้องทบทวนตัวแปร lag และจำนวนแถวก่อนออกแผนทดลองใหม่",
    ]
    (result_dir / "report_th.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    plan = read_plan()
    result_dir, model_dir = paths(plan)
    lock_path = result_dir / "locked_plan.json"
    if not lock_path.is_file():
        raise FileNotFoundError("Run code_train.py first.")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    assert lock["plan_sha256"] == plan_hash()
    _, eligible = load_data(plan)
    test = eligible.loc[eligible.year_month.between(
        pd.Period(plan["test_start"], freq="M"), pd.Period(plan["test_end"], freq="M")
    )].copy()
    assert len(test) == plan["expected_test_rows"]
    assert test.groupby("province").size().eq(7).all()
    models = {}
    for name in ["A", "B"]:
        model_path = model_dir / f"model_{name}.sav"
        bundle = joblib.load(model_path)
        assert bundle["model"] == name
        assert bundle["plan_sha256"] == plan_hash()
        assert bundle["data_sha256"] == plan["input_sha256"]
        assert bundle["train_rows"] == plan["expected_final_train_rows"]
        assert pd.Period(bundle["train_end"], freq="M") < test.year_month.min()
        models[name] = bundle["pipeline"]

    predictions = prediction_table(plan, test, models, "test_2569")
    scores = metrics(predictions, "test_2569")
    save_csv(predictions, result_dir / "test_predictions.csv")
    save_csv(scores, result_dir / "test_metrics.csv")
    membership = test[["province", "year_month"]].copy()
    membership["stage"], membership["role"] = "final", "test"
    save_csv(membership, result_dir / "test_membership.csv")
    errors = pd.concat([
        predictions.loc[predictions.model.eq(name)].nlargest(10, "absolute_error")
        for name in ["A", "B", "SeasonalNaive"]
    ], ignore_index=True)
    save_csv(errors, result_dir / "test_errors_largest.csv")
    plot_predictions(predictions, "Test: January-July 2026 (one-month-ahead)", result_dir / "test_2569.png")
    write_report(result_dir, plan, scores, predictions)
    (result_dir / "test_run.json").write_text(json.dumps({
        "plan_sha256": plan_hash(), "input_sha256": plan["input_sha256"],
        "test_rows": len(test), "models": ["A", "B"], "training_performed_in_test_script": False,
        "fixed_prediction_policy": plan["prediction_postprocessing"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(scores.loc[scores.province.eq("ALL")].to_string(index=False))
    print("Report:", result_dir / "report_th.md")


if __name__ == "__main__":
    main()
