# โครงงานท่องเที่ยวภาคเหนือและ PM2.5

## ชุดไฟล์สำหรับส่งงานในเครื่อง

ชุดส่งในเครื่องอยู่ใน `submission/dsi311_tourism_pm25/` มีรายงาน `present.docx` และ `present.pdf` โค้ดฝึก/ทดสอบ โมเดล ข้อมูล วิธีรัน และแนวทางนำเสนอ พร้อม ZIP ในโฟลเดอร์ submission

เว้นชื่อ รหัสนักศึกษา ชื่อผู้สอน และรูปหน้าปกไว้ให้เติมตามที่ผู้จัดทำขอ ก่อนส่งให้แก้ Word แล้วส่งออก PDF ใหม่ และเติม URL/วันที่ของแหล่งข้อมูลเมื่อมีหลักฐาน

โฟลเดอร์ `submission/`, `backups/` และ `tmp/` เป็นไฟล์ในเครื่องและไม่ได้รวมไว้ใน Git repository ดูวิธีรันจาก `docs/experiment_usage.md` และใช้โค้ดกับข้อมูลในโฟลเดอร์หลักของ repository

## การทดลองโมเดล

ดำเนินการ expanding-window สองรอบตามแผนที่ล็อกแล้ว ดู [วิธีรันและรายการผลลัพธ์](docs/experiment_usage.md)

- Notebook ภาษาไทย: `notebooks/modeling/expanding_window_experiment.ipynb`
- โค้ดฝึก: `scripts/code_train.py`
- โค้ดทดสอบ: `scripts/code_test.py`
- รายงานผล: `results/expanding_window_v1/report_th.md`

ใช้ Python 3.12 และไลบรารีใน requirements.txt ผลเป็นการประเมินย้อนหลังตามสมมติฐานว่าข้อมูลเดือนก่อนพร้อมใช้ ไม่ใช่การยืนยันวันเผยแพร่จริง

## ตำแหน่งไฟล์

| โฟลเดอร์ | เนื้อหา |
|---|---|
| data_raw/pm25 | Excel PM2.5 ต้นฉบับ รวมปีที่ยังไม่ได้ประมวลผล |
| data_raw/tourism | Excel ท่องเที่ยวต้นฉบับ |
| notebooks/pm25 | บทเรียนเตรียม PM2.5 รายปีและรวม 7 ปี |
| notebooks/tourism | บทเรียนเตรียมข้อมูลท่องเที่ยวแต่ละไฟล์ |
| notebooks/integration | รวมข้อมูลท่องเที่ยวและสร้างปฏิทินจังหวัด–เดือน |
| data_processed/pm25 | CSV PM2.5 รายวัน รายเดือน และตารางรวม |
| data_processed/tourism | CSV ผู้เยี่ยมเยือนรายเดือนและตารางรวม |
| data_processed/checks | ผลตรวจยอดสะสมและผลเทียบข้อมูลซ้ำ |
| data_processed/integration | ปฏิทินจังหวัด–เดือน และตารางที่เชื่อมข้อมูลในขั้นถัดไป |
| backups/file_organization_2026-11-10/notebooks | สำเนา Notebook ในเครื่อง ไม่รวมใน repository |
| docs/file_organization_manifest.json | รายการตำแหน่งเก่า–ใหม่และค่า SHA-256 สำหรับตรวจความครบถ้วน |

## วิธีใช้งาน

เปิดโฟลเดอร์โครงการนี้ใน VS Code แล้วเปิด Notebook จากหมวดที่ต้องการ รันเซลล์ตั้งตำแหน่งไฟล์ที่เพิ่มไว้บนสุดก่อนเซลล์อื่นทุกครั้ง โดยเฉพาะเมื่อเริ่ม Kernel ใหม่

ตัวแปรตำแหน่งไฟล์ที่ใช้:
- RAW_PM25_DIR: Excel ฝุ่นต้นฉบับ
- RAW_TOURISM_DIR: Excel ท่องเที่ยวต้นฉบับ
- PROCESSED_PM25_DIR: CSV ฝุ่น
- PROCESSED_TOURISM_DIR: CSV ท่องเที่ยว
- CHECKS_DIR: ผลตรวจสอบ
- INTEGRATION_DIR: ปฏิทินและตารางเชื่อมข้อมูล

ตัวอย่างโค้ดสำหรับขั้นตอนถัดไป หลังรันเซลล์ตั้งตำแหน่งไฟล์:

```python
tourism_calendar = pd.read_csv(INTEGRATION_DIR / "tourism_monthly_calendar.csv")
pm25_all = pd.read_csv(PROCESSED_PM25_DIR / "pm25_monthly_all.csv")
```

ตัวอย่างการบันทึกตารางที่เชื่อมแล้วในบทเรียนถัดไป:

```python
panel.to_csv(INTEGRATION_DIR / "tourism_pm25_panel.csv", index=False, encoding="utf-8-sig")
```

ยังไม่ได้สร้างตาราง panel หรือฝึกโมเดลระหว่างจัดไฟล์ครั้งนี้

## การเปลี่ยนแปลงครั้งนี้

ย้ายไฟล์ตามหมวดและปรับเฉพาะเส้นทางใน Notebook พร้อมเก็บผลลัพธ์เดิมไว้ ไม่เปลี่ยนค่าใน Excel หรือ CSV ต้นฉบับ
เปลี่ยนหัวข้อ “28. ตรวจเดือนที่ข้อมูลไม่ครบ” ใน pm25_2569.ipynb จากช่องโค้ดเป็น Markdown เพื่อให้ไม่เกิด SyntaxError เมื่อต้องการรันทุกเซลล์

ปี 2564 ยังไม่ได้เตรียมข้อมูล และปี 2561 ยังเก็บเป็นต้นฉบับไว้ตามเดิม การจัดหมวดไฟล์ไม่ได้เปลี่ยนการเลือกปีหรือข้อมูลสำหรับโครงงาน
