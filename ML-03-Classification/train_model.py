import os
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from preprocess import preprocess_data

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# LogisticRegression: 
# โมเดลเชิงเส้นที่คำนวณความน่าจะเป็น 0–1 (เช่น โอกาสที่ DIED = 1) 
# เหมาะเป็นโมเดลตั้งต้น (Baseline) เพราะรันเร็วและดูค่าน้ำหนักของ 
# GENDERS, AGE, CLASIFFICATION_FINAL ได้ตรง ๆ ว่าตัวไหนดันความเสี่ยงเพิ่มหรือลด


# DecisionTreeClassifier: 
# โมเดลต้นไม้ตัดสินใจที่สร้างเงื่อนไขแบบ if-else 
# จับความสัมพันธ์ที่ไม่เป็นเส้นตรงได้ดีกว่าสมการเส้นตรง

def train_models(X_train, y_train, random_state=42, save_models=True, scaler=None): #รับเฉพาะ X_train, y_train เท่านั้น ไม่รับ X_test และ y_test เพื่อป้องกันไม่ให้โมเดล train ซ้ำ
    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=500, # เพิ่มจำนวนรอบสูงสุดที่ยอมให้โมเดลปรับค่า
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier( # สร้างโมเดลเปล่า + ตั้งค่าก่อนเทรน
            max_depth=10,
            class_weight="balanced",
            random_state=random_state,
        ),
    }

    if save_models:
        os.makedirs(MODELS_DIR, exist_ok=True)
        if scaler is not None:
            with open(os.path.join(MODELS_DIR, "scaler.pkl"), "wb") as f:
                pickle.dump(scaler, f)

    trained_models = {} 
    for name, model in models.items(): # ลูปเทรนและการ
        model.fit(X_train, y_train)
        trained_models[name] = model

        if save_models:
            filename = name.lower().replace(" ", "_") + ".pkl"
            with open(os.path.join(MODELS_DIR, filename), "wb") as f:
                pickle.dump(model, f)

    return trained_models


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler, feature_cols = preprocess_data()
    trained_models = train_models(X_train, y_train, scaler=scaler)