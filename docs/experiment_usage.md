# วิธีรันการทดลอง expanding window

## การทดลองเพิ่มเติมแบบลดตัวแปร

เปิด `notebooks/modeling/simplified_validation_experiment.ipynb` หรือรัน `python scripts/code_validate_simplified.py`

แผนแยกอยู่ใน `docs/experiment_plan_simplified.json` ผลอยู่ใน `results/simplified_validation_v1/` และโมเดลประจำรอบอยู่ใน `models/simplified_validation_v1/`

A2 ใช้จังหวัดกับ lag12 ส่วน B2 เพิ่ม PM2.5 lag1 ใช้ Train/Validation เดิมและเก็บ A/B/Seasonal Naive เดิมไว้เปรียบเทียบบนแถวเดียวกัน ประเมินเฉพาะปี 2567–2568 ไม่มีการฝึกโมเดลสุดท้ายใหม่หรือประเมิน Test ปี 2569 ซ้ำ เป็นการทดลองเพิ่มเติมหลังเห็น Test ของงานหลักแล้ว จึงไม่ใช่การยืนยันผลแบบอิสระของโมเดลใหม่

ใช้แผนที่ล็อกไว้ใน `docs/experiment_plan.json` โดยทดสอบย้อนหลังตามสมมติฐานว่าข้อมูลเดือนก่อนพร้อมใช้ ยังไม่ใช่การรับรองการพยากรณ์จริง ณ ต้นเดือน

## เปิดดูผ่าน Notebook

เปิด `notebooks/modeling/expanding_window_experiment.ipynb` และรันจากบนลงล่าง มีคำอธิบายภาษาไทยพร้อมตาราง กราฟ และลิงก์ไปยังโค้ดที่ใช้จริง

## รันผ่าน Python

เปิด Terminal ที่โฟลเดอร์หลักของโครงการ ใช้ Python 3.12 และสภาพแวดล้อมที่มีไลบรารีตาม `requirements.txt`

```powershell
python -m pip install -r requirements.txt
python scripts/code_train.py
python scripts/code_test.py
```

โค้ดหาตำแหน่งโครงการจากตำแหน่งสคริปต์ จึงไม่ต้องแก้ชื่อผู้ใช้หรือไดรฟ์ในไฟล์ Python

`code_train.py` ตรวจชุดข้อมูลและค่าแฮช แล้วฝึก/ประเมิน Validation สองรอบ และฝึกโมเดลสุดท้ายตามตัวแปรคงที่ โดยไม่คำนวณคะแนน Test

`code_test.py` โหลดโมเดลที่ฝึกไว้ ไม่เรียก fit และไม่สุ่มแบ่งข้อมูลใหม่ ประเมินมกราคม–กรกฎาคม 2569 จำนวน 28 แถว ใช้ข้อมูลจริงเดือนก่อนปรับตัวแปรย้อนหลังทีละเดือนภายใต้สมมติฐานที่ระบุ ไม่มีการฝึกซ้ำภายในช่วง Test

โมเดล A ใช้จังหวัด เดือน visitors_lag1 และ visitors_lag12 โมเดล B เพิ่ม pm25_lag1 ส่วน Seasonal Naive ใช้ visitors_lag12 เป็นคำทำนายโดยไม่ฝึก

## ผลลัพธ์

- `models/expanding_window_v1/model_A.sav` และ `model_B.sav`: Pipeline พร้อม metadata ของแผนและข้อมูล เปิดด้วย joblib
- `results/expanding_window_v1/report_th.md`: รายงานผลภาษาไทยและข้อจำกัด
- `validation_metrics.csv` และ `test_metrics.csv`: MAE/RMSE รวมและแยกจังหวัด
- `validation_predictions.csv` และ `test_predictions.csv`: ค่าจริง ค่าทำนาย error และที่มารายแถว
- `validation_2567.png`, `validation_2568.png`, `test_2569.png`: กราฟค่าจริงเทียบคำทำนาย
- `fit_diagnostics.csv` และ `coefficients.csv`: จำนวนแถว อันดับเมทริกซ์ และสัมประสิทธิ์
- `train_validation_membership.csv` และ `test_membership.csv`: รายการจังหวัด–เดือนในแต่ละชุด
- `locked_plan.json`: สำเนาแผนก่อนคำนวณคะแนนพร้อมเวอร์ชันไลบรารี

ไฟล์ CSV และ PNG ในรายการนี้อยู่ในโฟลเดอร์ results/expanding_window_v1 เว้นแต่ระบุเป็นอย่างอื่น

## การรันซ้ำและการตีความ

การรันซ้ำใช้แผนเดิมและเขียนทับผลลัพธ์ชื่อเดิม ไม่มีการสุ่ม ชุดข้อมูลที่เปลี่ยนจะถูกตรวจพบด้วย SHA-256 แล้วหยุด เพื่อให้ทบทวนข้อมูลและกำหนดแผนใหม่ก่อน ไม่ใช่สลับฉบับข้อมูลเงียบ ๆ

แผนนี้ประเมินทั้ง A/B ตามที่กำหนดล่วงหน้า แม้ Validation จะพบว่า Seasonal Naive ดีกว่า ไม่มีการเลือกตัวแปร เปลี่ยนวิธีเติมค่าขาด หรือตัดช่วงโควิดตามคะแนน Test

หากต้องเปลี่ยนวิธีภายหลังดู Test แล้ว คะแนนเดิมไม่ใช่หลักฐานทดสอบอิสระของวิธีใหม่ ต้องเปิดเผยการเปลี่ยนแปลงและใช้ข้อมูลทดสอบใหม่เมื่อมี

เก็บ Notebook เตรียมข้อมูลไว้ประกอบการอธิบายขั้นตอนทำงาน เอกสารชุดส่งรายวิชาเป็นไฟล์แยกในเครื่องและไม่รวมใน repository ดูภาพรวมผลงานที่ [README](../README.md) และรายละเอียดแหล่งข้อมูลที่ [ข้อมูลและที่มา](data_sources.md)
