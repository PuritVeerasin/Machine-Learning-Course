import os
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

def prepare_data(df):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)
    return X_scaled, scaler

if __name__ == "__main__":
    df = pd.read_csv(os.path.join(RESULTS_DIR, "ClearResult.csv"), index_col="dt", parse_dates=True)
    X_scaled, scaler = prepare_data(df)