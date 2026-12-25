# tune_model
import os
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from preprocess import preprocess_data

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# tune_model.py:
# ใช้ GridSearchCV ค้นหาค่าตั้งต้น (Hyperparameter) ที่ดีที่สุดของแต่ละโมเดล
# โดยแบ่งข้อมูล Train เป็น 3 ส่วนย่อย (3-Fold CV) เพื่อวัดผลแบบไม่แอบเห็น X_test


def tune_models(X_train, y_train, random_state=42, save_models=True, scaler=None):
    # แบ่งชุด Train เป็น 3 ส่วน โดยคงสัดส่วนคนรอด/เสียชีวิตเท่ากันทุกส่วน
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)

    # กำหนดโมเดลและตารางค่าพารามิเตอร์ที่ต้องการลองจูน
    tuning_configs = {
        "Logistic Regression": {
            "model": LogisticRegression(
                class_weight="balanced",
                max_iter=500,
                random_state=random_state,
            ),
            "params": {
                "C": [0.01, 0.1, 1.0, 10.0], # ค่าน้อย = กัน Overfitting มากขึ้น, ค่ามาก = ยอมตามข้อมูลมากขึ้น
            },
        },
        "Decision Tree": {
            "model": DecisionTreeClassifier(
                class_weight="balanced",
                random_state=random_state,
            ),
            "params": {
                "max_depth": [4, 6, 8, 10], # ความลึกสูงสุดของต้นไม้
                "min_samples_leaf": [10, 50, 100], # จำนวนคนขั้นต่ำในใบสุดท้าย กันต้นไม้จำข้อมูลยิบย่อย
            },
        },
    }

    if save_models:
        os.makedirs(MODELS_DIR, exist_ok=True)
        if scaler is not None:
            with open(os.path.join(MODELS_DIR, "scaler.pkl"), "wb") as f:
                pickle.dump(scaler, f)

    best_models = {}
    for name, cfg in tuning_configs.items():
        grid = GridSearchCV(
            estimator=cfg["model"],
            param_grid=cfg["params"],
            scoring="roc_auc", # เลือกค่าที่ดีที่สุดจาก ROC-AUC (เหมาะกับข้อมูลไม่สมดุล 86% / 14%)
            cv=cv,
            n_jobs=-1, # ใช้ CPU ทุกคอร์ช่วยรันให้เร็วขึ้น
        )
        grid.fit(X_train, y_train)

        best_models[name] = grid.best_estimator_
        if save_models:
            filename = name.lower().replace(" ", "_") + "_tuned.pkl"
            with open(os.path.join(MODELS_DIR, filename), "wb") as f:
                pickle.dump(grid.best_estimator_, f)

    return best_models


# ทำงานหลักเมื่อกด Run ไฟล์ tune_model.py เดี่ยว ๆ
if __name__ == "__main__":
    from evaluation import evaluate_models

    X_train, X_test, y_train, y_test, scaler, feature_cols = preprocess_data()
    best_models = tune_models(X_train, y_train, scaler=scaler)
    evaluate_models(
        best_models,
        X_test,
        y_test,
        X_train=X_train,
        y_train=y_train,
        save_plots=True,
    )