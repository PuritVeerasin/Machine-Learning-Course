# run pipeline
import os
from load_data import load_dataset
from plot_result import plot_dataset
from preprocess import preprocess_data
from train_model import train_models
from evaluation import evaluate_models

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLEANED_PATH = os.path.join(BASE_DIR, "data", "ClearCovidData.csv")


def main():
    load_dataset(save_cleaned=True, save_summary=True)

    plot_dataset(data_path=CLEANED_PATH, show_plots=False)

    X_train, X_test, y_train, y_test, scaler, feature_cols = preprocess_data(
        data_path=CLEANED_PATH
    )
    trained_models = train_models(X_train, y_train, scaler=scaler)

    evaluate_models(
        trained_models,
        X_test,
        y_test,
        X_train=X_train,
        y_train=y_train,
        save_plots=True,
    )


if __name__ == "__main__":
    main()