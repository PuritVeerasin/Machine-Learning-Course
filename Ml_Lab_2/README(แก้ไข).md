## หมายเหต !!!!!!!
## ย้ายที่อยู่โฟลเดอร์ครับ Lab หน้าเดี๋ยวแก้วิธี load data ใหม่ให้ครับ Desktop\ML\Machine-Learning-Course\Ml_Lab_2\results\result.csv
## 70 Ai 30 มือสด


<div align="center">

# ⚡ Household Power Consumption Clustering
**จัดกลุ่มพฤติกรรมการใช้ไฟฟ้าในครัวเรือนด้วย K-Means Clustering & PCA**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-KMeans%20%7C%20PCA-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Processing-150458?style=flat-square&logo=pandas&logoColor=white)

</div>

---

## 📌 ภาพรวมและขั้นตอนการทำงาน (Pipeline)

วิเคราะห์และแบ่งกลุ่มช่วงเวลาการใช้ไฟฟ้า (Load Profiling) จากข้อมูลรายนาที (>2 ล้านแถว) ที่ยุบรวมเป็นรายชั่วโมง (**34,589 แถว**) ออกแบบโค้ดแบบ **Modular Pipeline** แยกหน้าที่ชัดเจนและรันรวดเดียวผ่าน `run.py`

```mermaid
flowchart LR
    A[Raw Data] --> B[load_data.py<br/>Clean & Resample 1H]
    B --> C[ClearResult.csv]
    C --> D[kmeans_model.py<br/>Scaler + Elbow + KMeans + PCA]
    D --> E[evaluation.py<br/>Metrics]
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
Machine-Learning-Course/
├── load_data.py        # ทำความสะอาดข้อมูลและยุบเป็นรายชั่วโมง -> results/ClearResult.csv
├── preprocess.py       # เตรียมและปรับสเกลข้อมูล
├── kmeans_model.py     # หาค่า k (Elbow), จัดกลุ่ม K-Means และลดมิติ PCA
├── evaluation.py       # ประเมินผลการจัดกลุ่ม (Inertia, Silhouette Score)
├── plot_result.py      # สร้างกราฟทั้งหมด -> figures/*.png
├── run.py              # ไฟล์หลักสำหรับรันทุกขั้นตอน
├── results/            # เก็บไฟล์ผลลัพธ์ (.csv)
└── figures/            # เก็บไฟล์รูปกราฟ (.png)
```

---

## 🚀 วิธีติดตั้งและรันโปรเจกต์

```bash
git clone [https://github.com/PuritVeerasin/Machine-Learning-Course.git](https://github.com/PuritVeerasin/Machine-Learning-Course.git)
cd Machine-Learning-Course
pip install pandas numpy scikit-learn matplotlib seaborn
python run.py
```

---

## 📈 ผลลัพธ์ (Results)

| Elbow Method & Silhouette Score | K-Means Clusters (PCA 2D) |
| :---: | :---: |
| ![Elbow](figures/3_elbow_silhouette.png) | ![PCA](figures/4_cluster_pca.png) |

### สรุปพฤติกรรมแต่ละกลุ่ม (`results/cluster_profile.csv`)

| Cluster | พฤติกรรมการใช้ไฟ | Active Power เฉลี่ย (kW) | Intensity เฉลี่ย (A) | จำนวนชั่วโมง |
| :---: | :--- | :---: | :---: | :---: |
| **Cluster 0** | 🟢 ช่วงใช้ไฟต่ำ (ช่วงดึก / ไม่มีคนอยู่บ้าน) | `-` | `-` | `-` |
| **Cluster 1** | 🟡 ช่วงใช้ไฟปานกลาง (กิจกรรมทั่วไป) | `-` | `-` | `-` |
| **Cluster 2** | 🔴 ช่วงใช้ไฟสูง / พีค (เปิดแอร์และเครื่องใช้ไฟฟ้าหนัก) | `-` | `-` | `-` |

---
<div align="center">
  By <a href="https://github.com/PuritVeerasin">Purit Veerasin</a>
</div>
