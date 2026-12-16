import numpy as np
from sklearn.preprocessing import MinMaxScaler

def create_sequences(data, n_steps=24):
    X, y = [], []
    for i in range(len(data) - n_steps):
        X.append(data[i : i + n_steps,])
        y.append(data[i + n_steps, 0]) #n_step = next step
    return np.array(X), np.array(y)

def prepare_data(df, n_steps=24, train_ratio=0.8):
    target_col = "Global_active_power"
    cols = [target_col] + [c for c in df.columns if c != target_col]
    df = df[cols]

    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    # 3. ปรับสเกลข้อมูลทุกคอลัมน์ให้อยู่ในช่วง 0 ถึง 1 ด้วย MinMaxScaler
    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_df)
    test_scaled = scaler.transform(test_df)

    # 4. จัดรูปข้อมูลเป็น 3 มิติ [samples, timesteps, features]
    train_X, train_y = create_sequences(train_scaled, n_steps=n_steps)
    test_X, test_y = create_sequences(test_scaled, n_steps=n_steps)

    return train_X, train_y, test_X, test_y, scaler

if __name__ == "__main__":
    from load_data import load_dataset

    df = load_dataset(resample_rule="h")
    train_X, train_y, test_X, test_y, scaler = prepare_data(df, n_steps=24, train_ratio=0.8)
