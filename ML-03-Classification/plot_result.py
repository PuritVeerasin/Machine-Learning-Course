# plot_data
import os # จัดการสร้างโฟลเดอร์และเชื่อม path ไฟล์
import pandas as pd # อ่านไฟล์ CSV และจัดกลุ่มข้อมูลสำหรับพล็อต
import matplotlib.pyplot as plt # สร้างกระดาษกราฟ จัดขอบ เซฟ .png และปิดรูปคืน RAM
import seaborn as sns # วาดกราฟสถิติ (histplot, heatmap) และตั้งธีมกราฟ

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) # หาโฟลเดอร์ที่ไฟล์ plot_data.py วางอยู่จริง
DATA_PATH = os.path.join(BASE_DIR, "data", "ClearCovidData.csv") # path ไฟล์ข้อมูลที่ Clean แล้ว
FIGURES_DIR = os.path.join(BASE_DIR, "figures") # โฟลเดอร์ปลายทางสำหรับเซฟรูปกราฟ
FIGURES_DIR = os.path.join(BASE_DIR, "result_plot") # โฟลเดอร์ปลายทางสำหรับเซฟรูปกราฟ

# plot_data.py:
# สำรวจข้อมูล (EDA) จากไฟล์ data/ClearCovidData.csv ก่อนเข้าโมเดล
# วาดกราฟแจกแจงคลาส DIED, อายุ, อัตราการเสียชีวิตแยกตามเพศ/กลุ่มอายุ/ผลตรวจ และ Correlation Heatmap
# แล้วเซฟทั้งหมดเป็นไฟล์ .png ลงในโฟลเดอร์ figures/


def _add_bar_labels(ax, values, fmt="{:.2f}%", fontsize=9):
    # ฟังก์ชันช่วยใส่ตัวเลขกำกับบนยอดแท่งกราฟทุกแท่ง
    for p, val in zip(ax.patches, values):
        if pd.notna(val):
            ax.annotate(
                fmt.format(val),
                (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center",
                va="bottom",
                fontsize=fontsize,
            )


def plot_dataset(data_path=DATA_PATH, show_plots=False):
    os.makedirs(FIGURES_DIR, exist_ok=True) # สร้างโฟลเดอร์ figures/ ถ้ายังไม่มี
    sns.set_theme(style="whitegrid") # ตั้งพื้นหลังกราฟเป็นตารางขาวอ่านง่าย

    df = pd.read_csv(data_path) # อ่านข้อมูลที่ผ่าน load_data.py แล้ว
    df.columns = df.columns.str.strip() # ตัดช่องว่างแฝงหน้า-หลังชื่อคอลัมน์

    # สำเนาตารางพร้อมป้ายข้อความภาษาอังกฤษสำหรับกราฟ (กันฟอนต์ไทยกลายเป็นกล่องสี่เหลี่ยม)
    plot_df = df.copy()
    plot_df["Outcome"] = plot_df["DIED"].map({0: "Alive (0)", 1: "Died (1)"})

    # 1. กราฟแท่งสัดส่วนคลาสเป้าหมาย (DIED: 0 = รอด, 1 = เสียชีวิต) ดูความไม่สมดุลของข้อมูล
    died_counts = df["DIED"].value_counts().reindex([0, 1], fill_value=0)
    total = int(died_counts.sum())
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        ["Alive (0)", "Died (1)"],
        died_counts.values,
        color=["#4C72B0", "#C44E52"],
        width=0.55,
    )
    for bar, count in zip(bars, died_counts.values): # ใส่จำนวนคนและเปอร์เซ็นต์บนยอดแท่ง
        pct = (count / total) * 100 if total > 0 else 0
        ax.annotate(
            f"{int(count):,}\n({pct:.2f}%)",
            (bar.get_x() + bar.get_width() / 2, count),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title("Class Distribution (DIED)")
    ax.set_xlabel("Outcome")
    ax.set_ylabel("Count")
    ax.set_ylim(0, max(died_counts.values) * 1.18 if total > 0 else 1) # เว้นที่ด้านบนกันตัวเลขชนขอบ
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "eda_died_distribution.png"), dpi=120)
    if show_plots:
        plt.show()
    plt.close(fig) # ปิดรูปคืน RAM

    # 2. กราฟการกระจายอายุ (AGE) แยกเทียบระหว่างกลุ่มรอดกับเสียชีวิต
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(
        data=plot_df,
        x="AGE",
        hue="Outcome",
        hue_order=["Alive (0)", "Died (1)"],
        bins=22, # แบ่งช่วงละ ~5 ปี (0-110)
        stat="density", # แปลงเป็นความหนาแน่นเพื่อเทียบทรงกราฟได้ แม้คนรอดจะเยอะกว่ามาก
        common_norm=False, # ปรับสเกลแยกกลุ่ม (พื้นที่ใต้กราฟของแต่ละกลุ่ม = 1)
        element="step",
        alpha=0.35,
        palette={"Alive (0)": "#4C72B0", "Died (1)": "#C44E52"},
        ax=ax,
    )
    ax.set_title("Age Distribution by Outcome (Normalized Density)")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Density")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "eda_age_by_outcome.png"), dpi=120)
    if show_plots:
        plt.show()
    plt.close(fig)

    # 3. อัตราการเสียชีวิต (%) แยกตามเพศ และแยกตามผลตรวจยืนยัน (CLASIFFICATION_FINAL 1-3)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    gender_rate = df.groupby("GENDERS")["DIED"].mean().mul(100).reindex([1, 2])
    axes[0].bar(
        ["Female (1)", "Male (2)"],
        gender_rate.fillna(0).values,
        color=["#DD8452", "#4C72B0"],
        width=0.55,
    )
    _add_bar_labels(axes[0], gender_rate.values, fmt="{:.2f}%", fontsize=9)
    axes[0].set_title("Mortality Rate by Gender")
    axes[0].set_xlabel("Gender")
    axes[0].set_ylabel("Mortality Rate (%)")
    axes[0].set_ylim(0, max(gender_rate.fillna(0).max() * 1.18, 1))

    cls_rate = df.groupby("CLASIFFICATION_FINAL")["DIED"].mean().mul(100).sort_index()
    cls_labels = [str(k) for k in cls_rate.index]
    axes[1].bar(
        cls_labels,
        cls_rate.values,
        color=["#2E6DA4", "#4C72B0", "#7DA0C4"][: len(cls_labels)],
        width=0.55,
    )
    _add_bar_labels(axes[1], cls_rate.values, fmt="{:.2f}%", fontsize=9)
    axes[1].set_title("Mortality Rate by CLASIFFICATION_FINAL (1-3)")
    axes[1].set_xlabel("CLASIFFICATION_FINAL")
    axes[1].set_ylabel("Mortality Rate (%)")
    axes[1].set_ylim(0, max(cls_rate.max() * 1.18, 1))

    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "eda_mortality_rates.png"), dpi=120)
    if show_plots:
        plt.show()
    plt.close(fig)

    # 4. กราฟอัตราการเสียชีวิต (%) แยกตามช่วงอายุ (ทีละ 10 ปี)
    age_bins = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 111]
    age_labels = ["0-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89", "90-110"]
    plot_df["Age_Group"] = pd.cut(plot_df["AGE"], bins=age_bins, labels=age_labels, right=False)
    age_rate = plot_df.groupby("Age_Group", observed=False)["DIED"].mean().mul(100).reindex(age_labels)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = plt.cm.Reds(0.25 + 0.65 * (age_rate.fillna(0).values / max(age_rate.fillna(0).max(), 1)))
    ax.bar(age_labels, age_rate.fillna(0).values, color=colors)
    _add_bar_labels(ax, age_rate.values, fmt="{:.1f}%", fontsize=8.5)
    ax.set_title("Mortality Rate by Age Group")
    ax.set_xlabel("Age Group (years)")
    ax.set_ylabel("Mortality Rate (%)")
    ax.set_ylim(0, max(age_rate.fillna(0).max() * 1.15, 1))
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "eda_mortality_by_age_group.png"), dpi=120)
    if show_plots:
        plt.show()
    plt.close(fig)

    # 5. Correlation Heatmap ดูความสัมพันธ์เชิงเส้นระหว่างทั้ง 4 คอลัมน์
    corr_cols = ["GENDERS", "AGE", "CLASIFFICATION_FINAL", "DIED"]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".3f", # ทศนิยม 3 ตำแหน่ง
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap (4 Selected Columns)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "eda_correlation_heatmap.png"), dpi=120)
    if show_plots:
        plt.show()
    plt.close(fig)

# ทำงานหลักเมื่อกด Run ไฟล์ plot_result.py เดี่ยว ๆ
if __name__ == "__main__":
    plot_dataset(show_plots=False)