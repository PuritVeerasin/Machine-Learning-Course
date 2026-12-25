import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Change "results.csv" below to match your actual file name (e.g., "results/data.csv" if "results" is a folder)
csv_path = os.path.join(BASE_DIR, "results", "ClearResult.csv")
figures_dir = os.path.join(BASE_DIR, "figures")


def evaluate_clustering(show=False):
    df = pd.read_csv(
        csv_path,
        index_col="dt",
        parse_dates=True,
    )

    os.makedirs(figures_dir, exist_ok=True)

    # --- กราฟที่ 1: แนวโน้มการใช้ไฟรายสัปดาห์ ('W') 4 ตัวแปร ---
    plt.figure(figsize=(12, 5))
    df.Global_reactive_power.resample("W").mean().plot(color="y", legend=True)  # กำลังไฟฟ้ารีแอกทีฟ
    df.Global_active_power.resample("W").mean().plot(color="r", legend=True)    # กำลังไฟฟ้าใช้งานรวม
    df.Sub_metering_1.resample("W").mean().plot(color="b", legend=True)         # ปริมาณการใช้ไฟฟ้าย่อย
    df.Global_intensity.resample("W").mean().plot(color="g", legend=True)       # ความเข้มข้นการใช้ไฟฟ้า
    plt.title("Weekly Mean Power Consumption")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "1_weekly_trend.png"), dpi=150)
    if show:
        plt.show()
    plt.close()

    # เตรียมข้อมูลอัตราการเปลี่ยนแปลง (pct_change) พร้อมล้างค่า NaN และ inf ที่เกิดจากการหารด้วย 0
    data_returns = df.pct_change().replace([np.inf, -np.inf], np.nan).dropna()

    # (Intensity) (Active Power)
    g1 = sns.jointplot(x="Global_intensity", y="Global_active_power", data=data_returns)
    g1.savefig(os.path.join(figures_dir, "2_jointplot_intensity.png"), dpi=150)
    if show:
        plt.show()
    plt.close("all")

    # (Voltage) (Active Power)
    g2 = sns.jointplot(x="Voltage", y="Global_active_power", data=data_returns)
    g2.savefig(os.path.join(figures_dir, "3_jointplot_voltage.png"), dpi=150)
    if show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    evaluate_clustering(show=True)