<div align="center">

# ⚡ Household Power Consumption Clustering
**จัดกลุ่มพฤติกรรมการใช้ไฟฟ้าในครัวเรือนด้วย K-Means Clustering & PCA**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-KMeans%20%7C%20PCA-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Processing-150458?style=flat-square&logo=pandas&logoColor=white)

</div>

> **📝 หมายเหตุ:**
> * อัปเดตการจัดการ Path ทุกไฟล์เป็นแบบอัตโนมัติด้วย `os.path.dirname(os.path.abspath(__file__))` แล้ว — ไม่ต้องแก้ที่อยู่ไฟล์แบบ Hardcode และสามารถย้ายโฟลเดอร์หรือ `git clone` ไปรันบนเครื่องอื่นได้ทันที
> * สัดส่วนการทำงาน: **70% AI / 30% มือสด**

---

## 📌 ภาพรวมและขั้นตอนการทำงาน (Pipeline)

วิเคราะห์และแบ่งกลุ่มช่วงเวลาการใช้ไฟฟ้า (Load Profiling) จากข้อมูลรายนาที (>2 ล้านแถว) ที่ยุบรวมเป็นรายชั่วโมง (**34,589 แถว**) ออกแบบโค้ดแบบ **Modular Pipeline** แยกหน้าที่ชัดเจนและรันรวดเดียวผ่าน `run.py`

```mermaid
flowchart LR
    A[Raw Data<br/>results/result.csv] --> B[load_data.py<br/>Clean & Resample 1H]
    B --> C[ClearResult.csv]
    C --> D[kmeans_model.py<br/>Scaler + Elbow + KMeans + PCA]
    C --> E[evaluation.py<br/>EDA Plots]
    D --> F[plot_result.py<br/>Visualizations]
```

---

## 📊 ตัวแปรในชุดข้อมูล (Features)

| Feature | หน่วย | คำอธิบาย |
| :--- | :---: | :--- |
| `Global_active_power` | kW | กำลังไฟฟ้าจริงรวม |
| `Global_reactive_power` | kW | กำลังไฟฟ้ารีแอกทีฟรวม |
| `Voltage` | V | แรงดันไฟฟ้าเฉลี่ย |
| `Global_intensity` | A | ความเข้มกระแสไฟฟ้าเฉลี่ย |
| `Sub_metering_1` | Wh | พลังงานย่อยส่วนห้องครัว (เตาอบ, ไมโครเวฟ, เครื่องล้างจาน) |
| `Sub_metering_2` | Wh | พลังงานย่อยส่วนห้องซักล้าง (เครื่องซักผ้า, ตู้เย็น) |
| `Sub_metering_3` | Wh | พลังงานย่อยส่วนเครื่องทำน้ำอุ่นและเครื่องปรับอากาศ |

---

## 📁 โครงสร้างโปรเจกต์

```text
ML-02 Data Preprocessing/
├── load_data.py        # โหลดและ Clean ข้อมูล (Auto Path ด้วย os) -> results/ClearResult.csv
├── preprocess.py       # เตรียมและปรับสเกลข้อมูล
├── kmeans_model.py     # StandardScaler, หาค่า k (Elbow/Silhouette), K-Means และ PCA
├── evaluation.py       # วาดกราฟ EDA รายสัปดาห์ และ Jointplot ความสัมพันธ์ตัวแปร
├── plot_result.py      # สร้างกราฟผลลัพธ์ทั้งหมด -> figures/*.png
├── run.py              # ไฟล์หลักสำหรับรันทุกขั้นตอน
├── results/            # เก็บไฟล์ผลลัพธ์ (.csv)
└── figures/            # เก็บไฟล์รูปกราฟ (.png)
```

---

## 🚀 วิธีติดตั้งและรันโปรเจกต์

```bash
git clone [https://github.com/PuritVeerasin/Machine-Learning-Course.git](https://github.com/PuritVeerasin/Machine-Learning-Course.git)
cd "Machine-Learning-Course/ML-02 Data Preprocessing"
pip install pandas numpy scikit-learn matplotlib seaborn
python run.py
```

*วางไฟล์ข้อมูลดิบ `result.csv` ไว้ที่ `results/result.csv` ก่อนรัน (ไม่ถูกอัปโหลดขึ้น GitHub เนื่องจากขนาดเกิน 100 MB) จากนั้นทุกสคริปต์จะหาโฟลเดอร์ `results/` และ `figures/` ให้เองอัตโนมัติผ่านโมดูล `os`*

---

## 📈 ผลลัพธ์ (Results)

| Elbow Method & Silhouette Score | K-Means Clusters (PCA 2D) |
| :---: | :---: |
| ![Elbow](figures/3_elbow_silhouette.png) | ![PCA](figures/4_cluster_pca.png) |

### สรุปพฤติกรรมแต่ละกลุ่ม (`results/cluster_profile.csv`)

| Cluster | พฤติกรรมการใช้ไฟ | Active Power เฉลี่ย (kW) | Intensity เฉลี่ย (A) | จำนวนชั่วโมง |
| :---: | :--- | :---: | :---: | :---: |
| **Cluster 0** | 🟡 ช่วงใช้ไฟปานกลาง (เปิดเครื่องทำน้ำอุ่น/แอร์เป็นหลัก) | `1.7933` | `7.5014` | `11,006` (31.82%) |
| **Cluster 1** | 🟢 ช่วงใช้ไฟต่ำ (ช่วงดึก / ไม่มีคนอยู่บ้าน) | `0.5281` | `2.2857` | `21,321` (61.64%) |
| **Cluster 2** | 🔴 ช่วงใช้ไฟสูง / พีค (ใช้ห้องครัว ซักล้าง และแอร์/น้ำอุ่นพร้อมกัน) | `2.9896` | `12.7232` | `2,262` (6.54%) |

---
<div align="center">
  By <a href="https://github.com/PuritVeerasin">Purit Veerasin</a>
</div>
