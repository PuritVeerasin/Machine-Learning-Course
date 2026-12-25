# evaluation
import os
import pandas as pd
import matplotlib.pyplot as plt # สร้างกระดาษกราฟ .png 
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) # หาโฟลเดอร์ที่ไฟล์ evaluation.py วางอยู่จริง
FIGURES_DIR = os.path.join(BASE_DIR, "figures") # ต่อชื่อเป็นโฟลเดอร์ figures/ กันเซฟผิดที่เวลารันจากที่อื่น


def evaluate_models(
    trained_models,
    X_test,
    y_test,
    X_train=None,
    y_train=None,
    save_plots=True,
):
    # สร้างโฟลเดอร์ figures ถ้ายังไม่มี (เมื่อเลือกบันทึกกราฟ)
    if save_plots:
        os.makedirs(FIGURES_DIR, exist_ok=True) # สร้างโฟลเดอร์ figures

    results = []
    fig_roc, ax_roc = plt.subplots(figsize=(7, 5)) # เปิดหน้ากราฟเปล่าและแกนไว้นอกลูป เพื่อวาดเส้น ROC ซ้อนเทียบกันในรูปเดียว

    for name, model in trained_models.items(): # ลูปวัดผลทีละโมเดล
        # ทำนายผลบนชุดสอบ (X_test) ที่โมเดลไม่เคยเห็นตอนเทรน
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]  # ความน่าจะเป็นของคลาส 1 (เสียชีวิต)

        # คำนวณคะแนนวัดผลบนชุด Test
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_proba)

        # เช็ก F1 บนชุด Train ไว้เทียบอาการ Overfitting (โดยเฉพาะ Decision Tree ที่ตั้ง max_depth=10)
        train_f1 = None
        if X_train is not None and y_train is not None:
            train_pred = model.predict(X_train)
            train_f1 = f1_score(y_train, train_pred, zero_division=0)


        row = {
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-score": round(f1, 4),
            "ROC-AUC": round(auc, 4),
        }
        if train_f1 is not None:
            row["Train_F1"] = round(train_f1, 4)
        results.append(row)

        # วาดและเซฟ Confusion Matrix แยกทีละโมเดล + วาด ROC Curve รวมกราฟเดียว
        if save_plots:
            cm = confusion_matrix(y_test, y_pred)
            plt.figure(figsize=(5, 4))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["Pred Alive (0)", "Pred Died (1)"],
                yticklabels=["Actual Alive (0)", "Actual Died (1)"],
            )
            plt.title(f"Confusion Matrix - {name}")
            plt.tight_layout()
            safe_name = name.lower().replace(" ", "_")
            plt.savefig(os.path.join(FIGURES_DIR, f"cm_{safe_name}.png"), dpi=120)
            plt.close()

            RocCurveDisplay.from_predictions(y_test, y_proba, name=name, ax=ax_roc)

    results_df = pd.DataFrame(results)

    if save_plots:
        # วาดเส้นประอ้างอิงกรณีเดาแบบสุ่ม (AUC = 0.50)
        ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random (0.50)")
        ax_roc.set_title("ROC Curve Comparison")
        ax_roc.legend()
        fig_roc.tight_layout()
        fig_roc.savefig(os.path.join(FIGURES_DIR, "roc_curve.png"), dpi=120)
        plt.close(fig_roc)

        # บันทึกตารางสรุปคะแนนเป็น CSV
        results_df.to_csv(os.path.join(FIGURES_DIR, "model_metrics.csv"), index=False)
    else:
        plt.close(fig_roc)

    return results_df


# ทำงานหลักเมื่อกด Run ไฟล์ evaluation.py เดี่ยว ๆ
if __name__ == "__main__":
    from preprocess import preprocess_data
    from train_model import train_models

    X_train, X_test, y_train, y_test, scaler, feature_cols = preprocess_data()
    trained_models = train_models(X_train, y_train)
    evaluate_models(
        trained_models,
        X_test,
        y_test,
        X_train=X_train,
        y_train=y_train,
        save_plots=True,
    )