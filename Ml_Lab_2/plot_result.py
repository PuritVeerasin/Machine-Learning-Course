# plot_result.py
# Step 5: Plot EDA & K-Means Clustering results from results/*.csv -> save to figures/*.png
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

RESULTS_DIR = r"C:\Users\usEr\Desktop\ML\Machine-Learning-Course\Ml_Lab_2\results"
FIG_DIR = r"C:\Users\usEr\Desktop\ML\Machine-Learning-Course\Ml_Lab_2\figures"


def plot_eda(df, fig_dir=FIG_DIR, show=True):
    """1. วาดกราฟสำรวจข้อมูลเบื้องต้น (แนวโน้มรายสัปดาห์ และความสัมพันธ์ตัวแปร)"""
    # กราฟที่ 1: แนวโน้มการใช้ไฟเฉลี่ยรายสัปดาห์ ('W')
    plt.figure(figsize=(12, 5))
    df["Global_reactive_power"].resample("W").mean().plot(color="y", legend=True)
    df["Global_active_power"].resample("W").mean().plot(color="r", legend=True)
    df["Sub_metering_1"].resample("W").mean().plot(color="b", legend=True)
    df["Global_intensity"].resample("W").mean().plot(color="g", legend=True)
    plt.title("Weekly Mean Power Consumption")
    plt.xlabel("Date")
    plt.ylabel("Value")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "1_weekly_trend.png"), dpi=150)
    if show:
        plt.show()
    plt.close()

    # กราฟที่ 2: Jointplot อัตราการเปลี่ยนแปลง (ดักค่า inf จากการหารด้วย 0)
    data_returns = df.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    g = sns.jointplot(
        x="Global_intensity",
        y="Global_active_power",
        data=data_returns,
        kind="scatter",
        alpha=0.3,
    )
    g.fig.suptitle("Pct Change: Global Intensity vs Global Active Power", y=1.02)
    g.savefig(os.path.join(fig_dir, "2_jointplot_intensity.png"), dpi=150)
    if show:
        plt.show()
    plt.close("all")


def plot_elbow(elbow_df, fig_dir=FIG_DIR, show=True):
    """2. วาดกราฟ Elbow Method (Inertia) คู่กับ Silhouette Score เพื่อดูจุดหักมุมของค่า k"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # กราฟซ้าย: Inertia (ยิ่งน้อยยิ่งเกาะกลุ่ม แต่ให้ดูตรงจุดหักศอก)
    axes[0].plot(elbow_df["k"], elbow_df["inertia"], marker="o", color="royalblue", linewidth=2)
    axes[0].set_title("Elbow Method (Inertia vs k)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (SSE)")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # กราฟขวา: Silhouette Score (ยิ่งเข้าใกล้ 1 ยิ่งแยกกลุ่มได้ชัดเจน)
    axes[1].plot(elbow_df["k"], elbow_df["silhouette"], marker="s", color="darkorange", linewidth=2)
    axes[1].set_title("Silhouette Score vs k")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "3_elbow_silhouette.png"), dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_cluster_pca(cluster_df, fig_dir=FIG_DIR, show=True):
    """3. วาดกราฟการกระจายตัวของกลุ่มด้วยพิกัด PCA 2 มิติ (PC1 vs PC2)"""
    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=cluster_df,
        x="pc1",
        y="pc2",
        hue="cluster",
        palette="viridis",
        alpha=0.4,
        s=15,
    )
    plt.title("K-Means Clusters Visualization (PCA 2D)")
    plt.xlabel("Principal Component 1 (PC1)")
    plt.ylabel("Principal Component 2 (PC2)")
    plt.legend(title="Cluster")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "4_cluster_pca.png"), dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_cluster_profile(profile_df, fig_dir=FIG_DIR, show=True):
    """4. วาดกราฟแท่งเปรียบเทียบค่าเฉลี่ยการใช้ไฟของแต่ละกลุ่ม (ดูว่ากลุ่มไหนใช้ไฟเยอะ/น้อย)"""
    cols_to_plot = ["Global_active_power", "Global_reactive_power", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
    available_cols = [c for c in cols_to_plot if c in profile_df.columns]

    ax = profile_df[available_cols].plot(kind="bar", figsize=(10, 5), width=0.75)
    plt.title("Average Power Consumption by Cluster")
    plt.xlabel("Cluster")
    plt.ylabel("Mean Value")
    plt.xticks(rotation=0)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.legend(title="Features", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "5_cluster_profile.png"), dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_all_results(results_dir=RESULTS_DIR, fig_dir=FIG_DIR, show=True):
    os.makedirs(fig_dir, exist_ok=True)

    # โหลดไฟล์ผลลัพธ์ที่ kmeans_model.py สร้างไว้
    elbow_df = pd.read_csv(os.path.join(results_dir, "elbow_result.csv"))
    cluster_df = pd.read_csv(os.path.join(results_dir, "cluster_result.csv"), index_col=0, parse_dates=True)
    profile_df = pd.read_csv(os.path.join(results_dir, "cluster_profile.csv"), index_col=0)

    print("กำลังวาดกราฟทั้งหมดลงโฟลเดอร์ figures...")
    plot_eda(cluster_df, fig_dir=fig_dir, show=show)
    plot_elbow(elbow_df, fig_dir=fig_dir, show=show)
    plot_cluster_pca(cluster_df, fig_dir=fig_dir, show=show)
    plot_cluster_profile(profile_df, fig_dir=fig_dir, show=show)
    print("บันทึกกราฟทั้ง 5 รูปลงโฟลเดอร์ figures สำเร็จ!")


if __name__ == "__main__":
    # ตั้ง show=True เพื่อเปิดดูกราฟทีละรูป (หรือเปลี่ยนเป็น False ถ้าอยากให้เซฟลงโฟลเดอร์อย่างเดียวโดยไม่เด้งหน้าต่าง)
    plot_all_results(show=True)