#load data
import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "data")
DATASET_DIR = os.path.join(BASE_DIR, "data")
DEFAULT_DATA_PATH = os.path.join(RESULTS_DIR, "Covid.csv")

KEEP_COLS = ["GENDERS", "DATE_DIED", "AGE", "CLASIFFICATION_FINAL"]

def load_dataset(
    data_path=DEFAULT_DATA_PATH,
    save_summary=False,
    save_cleaned=False,
):
    # 3. Data Cleaning
    df = pd.read_csv(data_path, usecols=KEEP_COLS, low_memory=False)
    df = df[KEEP_COLS].copy()
    # ตัดข้อมูล และคัด
    df = df[df["CLASIFFICATION_FINAL"].isin([1, 2, 3])]        # ติดเชื้อยืนยัน (1–3)
    # df = df[df["DATE_DIED"] != "9999-99-99"]                 # ผู้เสียชีวิต (ปิดไว้ กันเหลือแต่ DIED=1)
    df = df[(df["AGE"] >= 0) & (df["AGE"] <= 110)].copy()      # ตัดอายุเกิน 110 ปี
    # df = df[df["GENDERS"] == 1]                              # หญิง (1) หรือชาย (2) (ปิดไว้ กันเหลือแต่เพศเดียว)

    # DATE_DIED เป็นตัวเลข 0=รอด, 1=เสียชีวิต แล้วลบ DATE_DIED เดิม
    df["DIED"] = (df["DATE_DIED"].astype(str).str.strip() != "9999-99-99").astype(int)
    df = df.drop(columns=["DATE_DIED"])

    df = df.reset_index(drop=True)

    #บันทึกไฟล์ข้อมูลที่ Clean เสร็จแล้ว
    if save_cleaned or save_summary:
        os.makedirs(DATASET_DIR, exist_ok=True)

    if save_cleaned:
        df.to_csv(os.path.join(DATASET_DIR, "ClearCovidData.csv"), index=False)
    #บันทึกตาราง
    if save_summary:
        df.describe().round(4).to_csv(os.path.join(DATASET_DIR, "data_summary.csv"))
    return df

#ทำงานหลักเมื่อกด Run ไฟล์ load_data.py
if __name__ == "__main__":
    df = load_dataset(
        save_summary=True,
        save_cleaned=True,
    )