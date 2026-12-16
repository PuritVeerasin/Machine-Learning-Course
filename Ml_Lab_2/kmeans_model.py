import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

DATA_PATH = r"C:\Users\usEr\Desktop\ML\Machine-Learning-Course\Ml_Lab_2\results\ClearResult.csv"
OUT_DIR = r"C:\Users\usEr\Desktop\ML\Machine-Learning-Course\Ml_Lab_2\results"
BEST_K = 3 


def run_kmeans(data_path=DATA_PATH, out_dir=OUT_DIR, best_k=BEST_K):
    os.makedirs(out_dir, exist_ok=True)

    #โหลดข้อมูลที่ Clean แล้วจาก ClearResult
    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    feature_cols = df.columns.tolist()

    #ปรับสเกลข้อมูล 2 มิติด้วย StandardScaler 
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)

    #วนลูปหาจำนวนกลุ่ม k ที่เหมาะสม (k = 2 ถึง 7) -> เซฟลง elbow_result.csv
    print("คำนวณ Elbow Method และ Silhouette Score (k = 2 ถึง 7)...")
    elbow_rows = []
    for k in range(2, 8):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        # สุ่ม 5,000 จุดมาคำนวณ Silhouette 
        sil = silhouette_score(X_scaled, labels, sample_size=5000, random_state=42)
        elbow_rows.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette": sil,
        })

    elbow_df = pd.DataFrame(elbow_rows)
    elbow_df.to_csv(os.path.join(out_dir, "elbow_result.csv"), index=False)

    #เทรน K-Means ตัวหลักด้วยค่า best_k
    print(f"กำลังจัดกลุ่มข้อมูลด้วย K-Means (k = {best_k})...")
    final_km = KMeans(n_clusters=best_k, init="k-means++", n_init=10, random_state=42)
        
    clusters = final_km.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)

    #บันทึกผลการจัดกลุ่มลง cluster_result.csv
    res_df = df.copy()
    res_df["pc1"] = coords[:, 0]
    res_df["pc2"] = coords[:, 1]
    res_df["cluster"] = clusters
    res_df.to_csv(os.path.join(out_dir, "cluster_result.csv"))

    #สรุปค่าเฉลี่ยของแต่ละกลุ่มลง cluster_profile.csv เพื่อใช้อ่านพฤติกรรมแต่ละ Cluster
    profile_df = res_df.groupby("cluster")[feature_cols].mean().round(4)
    profile_df["count"] = res_df["cluster"].value_counts().sort_index()
    profile_df.to_csv(os.path.join(out_dir, "cluster_profile.csv"))

    print(profile_df[["Global_active_power", "Voltage", "Global_intensity", "count"]])
    print("\nบันทึกไฟล์ elbow_result.csv, cluster_result.csv และ cluster_profile.csv สำเร็จ!")

    return res_df, elbow_df, profile_df


if __name__ == "__main__":
    run_kmeans()