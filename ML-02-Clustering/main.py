
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.metrics import adjusted_rand_score


# ==========================================
# 1. กำหนดตำแหน่งไฟล์
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "dataset")
RESULT_DIR = os.path.join(BASE_DIR, "result")

NORMAL_PATH = os.path.join(
    DATA_DIR,
    "ptbdb_normal.csv"
)

ABNORMAL_PATH = os.path.join(
    DATA_DIR,
    "ptbdb_abnormal.csv"
)

os.makedirs(RESULT_DIR, exist_ok=True)


# ==========================================
# 2. อ่านข้อมูล ECG
# ==========================================

print("================================")
print(" ECG CLUSTERING PROJECT")
print("================================")

print("\nReading ECG datasets...")

if not os.path.exists(NORMAL_PATH):
    raise FileNotFoundError(
        f"ไม่พบไฟล์: {NORMAL_PATH}"
    )

if not os.path.exists(ABNORMAL_PATH):
    raise FileNotFoundError(
        f"ไม่พบไฟล์: {ABNORMAL_PATH}"
    )

# อ่าน CSV โดยไม่มีหัวตาราง
normal_df = pd.read_csv(
    NORMAL_PATH,
    header=None
)

abnormal_df = pd.read_csv(
    ABNORMAL_PATH,
    header=None
)

print("\nNormal Dataset Shape:", normal_df.shape)
print("Abnormal Dataset Shape:", abnormal_df.shape)


# ==========================================
# 3. รวมข้อมูลและกำหนดประเภทข้อมูล
# ==========================================

print("\n================================")
print(" DATA PREPARATION")
print("================================")

# กำหนดประเภทข้อมูลจากไฟล์
# 0 = Normal
# 1 = Abnormal

normal_df["Actual_Label"] = 0
abnormal_df["Actual_Label"] = 1

normal_df["Source"] = "Normal"
abnormal_df["Source"] = "Abnormal"

# รวมข้อมูลทั้งสองชุด
df = pd.concat(
    [normal_df, abnormal_df],
    ignore_index=True
)

# แยกข้อมูลจริงออกจากข้อมูลสำหรับจัดกลุ่ม
# รูปแบบ PTBDB โดยทั่วไป:
# 187 คอลัมน์แรก = ค่าสัญญาณ ECG
# คอลัมน์สุดท้ายเดิม = Label
# คอลัมน์ที่เพิ่ม = Actual_Label และ Source

original_columns = normal_df.shape[1] - 2

if original_columns != abnormal_df.shape[1] - 2:
    raise ValueError(
        "จำนวนคอลัมน์ของข้อมูล Normal และ Abnormal ไม่ตรงกัน"
    )

# ใช้เฉพาะค่าสัญญาณ ECG
X = df.iloc[:, :original_columns].copy()

# เปลี่ยนชื่อคอลัมน์
X.columns = [
    f"ECG_{i+1}"
    for i in range(X.shape[1])
]

# แปลงข้อมูลเป็นตัวเลข
X = X.apply(
    pd.to_numeric,
    errors="coerce"
)

# แทนค่า Infinity ด้วย NaN
X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

# ลบแถวที่ไม่มีข้อมูลสัญญาณเลย
X = X.dropna(
    axis=0,
    how="all"
)

# เติมข้อมูลที่หายไปด้วยค่ามัธยฐาน
X = X.fillna(
    X.median()
)

# ลบคอลัมน์ที่ยังมีค่าว่าง
X = X.dropna(
    axis=1,
    how="any"
)

# ลบคอลัมน์ที่มีค่าเหมือนกันทั้งหมด
X = X.loc[
    :,
    X.nunique(dropna=True) > 1
]

if X.empty:
    raise ValueError(
        "ไม่พบข้อมูล ECG ที่สามารถนำมาจัดกลุ่มได้"
    )

if len(X) < 3:
    raise ValueError(
        "ข้อมูลมีน้อยเกินไปสำหรับการจัดกลุ่ม"
    )

if X.shape[1] < 2:
    raise ValueError(
        "ต้องมีคุณลักษณะ ECG อย่างน้อย 2 คอลัมน์"
    )

# จัด Label และ Source ให้ตรงกับแถวที่เหลือ
df = df.loc[X.index].copy()

print("\nSelected ECG Features:", X.shape[1])
print("Total ECG Samples:", len(X))

print("\nDataset Preview:")
print(X.head())


# ==========================================
# 4. ปรับมาตรฐานข้อมูล
# ==========================================

print("\n================================")
print(" DATA SCALING")
print("================================")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("StandardScaler completed!")


# ==========================================
# 5. จัดกลุ่มด้วย K-Means
# ==========================================

print("\n================================")
print(" K-MEANS CLUSTERING")
print("================================")

N_CLUSTERS = 2

kmeans = KMeans(
    n_clusters=N_CLUSTERS,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

print("Clustering completed!")


# ==========================================
# 6. สรุปจำนวนข้อมูลแต่ละกลุ่ม
# ==========================================

print("\n================================")
print(" CLUSTER SUMMARY")
print("================================")

cluster_counts = (
    pd.Series(clusters)
    .value_counts()
    .sort_index()
)

for cluster_id, count in cluster_counts.items():
    print(
        f"Cluster {cluster_id}: {count} samples"
    )


# ==========================================
# 7. ลดมิติข้อมูลด้วย PCA
# ==========================================

print("\n================================")
print(" PCA")
print("================================")

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

explained_variance = (
    pca.explained_variance_ratio_.sum() * 100
)

print(
    "PCA Explained Variance:",
    round(explained_variance, 2),
    "%"
)


# ==========================================
# 8. สร้างกราฟ K-Means Clustering
# ==========================================

print("\nCreating ECG clustering graph...")

plt.figure(figsize=(10, 7))

scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=clusters,
    cmap="viridis",
    s=25,
    alpha=0.7
)

plt.title(
    "ECG Data Clustering using K-Means",
    fontsize=14
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.colorbar(
    scatter,
    label="Cluster"
)

plt.grid(alpha=0.3)
plt.tight_layout()

graph_path = os.path.join(
    RESULT_DIR,
    "ecg_clustering_graph.png"
)

plt.savefig(
    graph_path,
    dpi=300,
    bbox_inches="tight"
)

print("Clustering graph saved:", graph_path)

# แสดงกราฟบนหน้าจอ
plt.show()

plt.close()


# ==========================================
# 9. ประเมินผลการจัดกลุ่ม
# ==========================================

print("\n================================")
print(" MODEL EVALUATION")
print("================================")

unique_clusters = len(np.unique(clusters))

if unique_clusters >= 2 and unique_clusters < len(X):

    score = silhouette_score(
        X_scaled,
        clusters,
        sample_size=min(5000, len(X)),
        random_state=42
    )

    print(
        "Silhouette Score:",
        round(score, 4)
    )

else:
    score = None
    print("Cannot calculate Silhouette Score")


# ==========================================
# 10. เปรียบเทียบกับประเภทข้อมูลจริง
# ==========================================

print("\n================================")
print(" CLUSTER COMPARISON")
print("================================")

actual_labels = df["Actual_Label"].to_numpy()

# เปรียบเทียบการจัดกลุ่มกับประเภทข้อมูลจริง
# Label ไม่ได้ถูกนำไปใช้ฝึก K-Means

ari_score = adjusted_rand_score(
    actual_labels,
    clusters
)

print(
    "Adjusted Rand Index:",
    round(ari_score, 4)
)

comparison = pd.crosstab(
    actual_labels,
    clusters,
    rownames=["Actual Class"],
    colnames=["Cluster"]
)

print("\nActual Class vs Cluster:")
print(comparison)


# ==========================================
# 11. บันทึกผลลัพธ์ CSV
# ==========================================

print("\nSaving results...")

result_df = X.copy()

result_df["Actual_Label"] = actual_labels
result_df["Source"] = df["Source"].to_numpy()
result_df["Cluster"] = clusters

result_csv = os.path.join(
    RESULT_DIR,
    "ecg_clustering_result.csv"
)

result_df.to_csv(
    result_csv,
    index=False
)

print("CSV saved:", result_csv)


# ==========================================
# 12. แสดงผลลัพธ์
# ==========================================

print("\n================================")
print(" FINAL RESULTS")
print("================================")

print("Dataset: PTBDB Normal and Abnormal")

print("Total Samples:", len(X))

print("Number of Features:", X.shape[1])

print("Number of Clusters:", unique_clusters)

if score is not None:
    print("Silhouette Score:", round(score, 4))

print("Adjusted Rand Index:", round(ari_score, 4))

print("\nOutput Files:")
print("1.", graph_path)
print("2.", result_csv)

print("\n================================")
print(" ECG CLUSTERING COMPLETED!")
print("================================")
