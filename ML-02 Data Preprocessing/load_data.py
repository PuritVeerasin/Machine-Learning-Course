#load data
import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DEFAULT_DATA_PATH = os.path.join(RESULTS_DIR, "result.csv")

def load_dataset(
    data_path=DEFAULT_DATA_PATH,
    resample_rule="h",
    save_summary=False,
    save_cleaned=False,
):
    df = pd.read_csv(
        data_path,
        sep=";",
        low_memory=False,
        na_values=["nan", "?"],
    )

    df['dt'] = pd.to_datetime(df['Date'] + ' ' + df['Time'],format='%d/%m/%Y %H:%M:%S') 
    #ลบคอลัมน์ Date และ Time ตัวเก่าทิ้ง สร้างแถวใหม่ 
    df = df.drop(columns=['Date', 'Time']).set_index('dt')

    # 3. Data Cleaning
    df = df.astype("float32")
    df = df.fillna(df.mean())

    #ยุบช่วงเวลาตามที่กำหนด
    if resample_rule:
        df = df.resample(resample_rule).mean()

    #บันทึกไฟล์ข้อมูลที่ Clean เสร็จแล้ว
    if save_cleaned:
        os.makedirs("results", exist_ok=True)
        df.to_csv(r"C:\Users\usEr\Desktop\ML\Ml\results\ClearResult.csv")

    #บันทึกตาราง
    if save_summary:
        os.makedirs("results", exist_ok=True)
        df.describe().round(4).to_csv(r"C:\Users\usEr\Desktop\ML\Ml\results\data_summary.csv")

    return df

#ทำงานหลักเมื่อกด Run ไฟล์ load_data.py
if __name__ == "__main__":
    df = load_dataset(resample_rule="h",
                      save_summary=True,
                      save_cleaned=True,
                      )
    #print(df.describe())
    #print(df.head())