import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "data", "ClearCovidData.csv")

def preprocess_data(
        data_path=DATASET_PATH,
        test_size=0.2,
        random_state=42
):
    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()  # ตัดช่องว่างที่อาจติดชื่อคอลัมน์

    # สร้างเฉลย DIED (0 = รอด, 1 = เสียชีวิต) เฉพาะกรณีที่ยังมี DATE_DIED อยู่
    if "DATE_DIED" in df.columns:
        df["DIED"] = (df["DATE_DIED"].astype(str).str.strip() != "9999-99-99").astype(int)
        df = df.drop(columns=["DATE_DIED"])
    elif "DIED" not in df.columns:
        raise ValueError(f"ไม่พบทั้ง 'DATE_DIED' และ 'DIED' (คอลัมน์ที่มีจริง: {list(df.columns)})")

    # แปลง GENDERS จาก 1/2 -> 0/1
    if set(df["GENDERS"].dropna().unique()).issubset({1, 2}):
        df["GENDERS"] = df["GENDERS"].map({1: 0, 2: 1})

    # แยก Features (X) และ Target (y)
    feature_cols = ["GENDERS", "AGE", "CLASIFFICATION_FINAL"]
    X = df[feature_cols]
    y = df["DIED"]

    # แบ่ง Train / Test แบบคงสัดส่วนคลาส
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    # Scale ข้อมูล (fit เฉพาะ X_train เท่านั้น)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_cols


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler, feature_cols = preprocess_data()