# ==========================================
# PART 1: Project Setup and Imports [cite: 14]
# ==========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, confusion_matrix, classification_report, silhouette_score

# إعداد الشكل العام للرسومات
sns.set(style="whitegrid")
print("Libraries Installed and Imported Successfully.")

# ==========================================
# PART 2: Data Acquisition & Preprocessing
# ==========================================

# --- TASK 1: Data Loading [cite: 19, 21, 22] ---
# تحميل البيانات (California Housing)
data = fetch_california_housing(as_frame=True)
df = data.frame

# إضافة شرح بسيط للأعمدة:
# MedInc: الدخل المتوسط، HouseAge: عمر المنزل، AveRooms: متوسط الغرف...
# Target: MedHouseVal (متوسط سعر المنزل)
print("Data Shape:", df.shape)
print(df.head())

# --- TASK 2: Data Cleaning & Inspection [cite: 23, 25] ---
# التحقق من القيم المفقودة
print("\nMissing Values:\n", df.isnull().sum())
# (ملاحظة: هذه البيانات عادة نظيفة، لكن الخطوة ضرورية حسب الدليل)

# --- TASK 3: Feature Preparation for Classification [cite: 43] ---
# الدليل يطلب مهمة تصنيف (Classification). بما أن البيانات رقمية بالكامل (Regression)،
# سنقوم بإنشاء عمود هدف جديد (Target) للتصنيف:
# إذا كان سعر المنزل أعلى من المتوسط نعتبره "High Value" (1)، وإلا "Low Value" (0).
median_price = df['MedHouseVal'].median()
df['Price_Category'] = (df['MedHouseVal'] > median_price).astype(int)
print(f"\nCreated Binary Target 'Price_Category' based on median price: {median_price}")

# --- TASK 4: Feature Scaling [cite: 29] ---
# نقوم بعمل Scaling للميزات الرقمية (مهم جداً لـ KMeans و Regression)
scaler = StandardScaler()
features = data.feature_names
X_scaled = scaler.fit_transform(df[features])
X_scaled_df = pd.DataFrame(X_scaled, columns=features)

# --- TASK 5: Data Splitting [cite: 31] ---
# تقسيم البيانات: 80% تدريب، 20% اختبار
# سنستخدم 'MedHouseVal' كهدف للـ Regression
# وسنستخدم 'Price_Category' كهدف للـ Classification
X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
    X_scaled_df, 
    df['MedHouseVal'], 
    df['Price_Category'], 
    test_size=0.2, 
    random_state=42
)
print("Data Split Completed: 80% Train, 20% Test.")

# ==========================================
# PART 3: Model Implementation and Evaluation
# ==========================================

# ------------------------------------------
# MODEL 1: Regression Task (Linear Regression) [cite: 34]
# Goal: Predict House Price (Continuous Value)
# ------------------------------------------
print("\n--- Running Regression Task ---")

# 1. Initialize and Train [cite: 36]
reg_model = LinearRegression()
reg_model.fit(X_train, y_reg_train)

# 2. Make Predictions [cite: 37]
y_reg_pred = reg_model.predict(X_test)

# 3. Evaluation (MSE, RMSE, R2) [cite: 38, 39, 40, 41]
mse = mean_squared_error(y_reg_test, y_reg_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_reg_test, y_reg_pred)
    
print(f"Regression Results:\n - MSE: {mse:.4f}\n - RMSE: {rmse:.4f}\n - R2 Score: {r2:.4f}")

# ------------------------------------------
# MODEL 2: Classification Task (Logistic Regression) [cite: 42]
# Goal: Predict High/Low Price Category (Binary 0/1)
# ------------------------------------------
print("\n--- Running Classification Task ---")

# 1. Initialize and Train [cite: 46]
clf_model = LogisticRegression()
clf_model.fit(X_train, y_clf_train)   
# 2. Make Predictions [cite: 47]
y_clf_pred = clf_model.predict(X_test)

# 3. Evaluation (Accuracy, Confusion Matrix) [cite: 48, 49, 50]
accuracy = accuracy_score(y_clf_test, y_clf_pred)
conf_matrix = confusion_matrix(y_clf_test, y_clf_pred)

print(f"Classification Results:\n - Accuracy: {accuracy:.4f}")
print(" - Confusion Matrix:\n", conf_matrix)
print("\nClassification Report:\n", classification_report(y_clf_test, y_clf_pred))

# Visualization of Confusion Matrix [cite: 50]
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix (Logistic Regression)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# ------------------------------------------
# MODEL 3: Clustering Task (K-Means) [cite: 53]
# Goal: Cluster neighborhoods based on features
# ------------------------------------------
print("\n--- Running Clustering Task ---")

# 1. Elbow Method to find optimal K [cite: 55]
inertia = []
K_range = range(1, 11)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled_df) # Use full dataset for clustering logic
    inertia.append(kmeans.inertia_)

# Plotting Elbow Curve
plt.figure(figsize=(8, 4))
plt.plot(K_range, inertia, marker='o')
plt.title('Elbow Method For Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.show()

# 2. Fit K-Means with chosen K (Let's assume K=3 based on typical plots) [cite: 56]
optimal_k = 3
kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
clusters = kmeans_final.fit_predict(X_scaled_df)

# 3. Evaluation (Silhouette Score) [cite: 59]
# Note: Computing silhouette for the whole dataset can be slow, taking a sample for speed if needed
sil_score = silhouette_score(X_scaled_df, clusters)
print(f"Clustering Results (K={optimal_k}):\n - Silhouette Score: {sil_score:.4f}")

# 4. Visualization of Clusters [cite: 60]
# Plotting 'MedInc' vs 'AveRooms' colored by Cluster
plt.figure(figsize=(8, 6))
sns.scatterplot(x=df['MedInc'], y=df['AveRooms'], hue=clusters, palette='viridis', alpha=0.6)
plt.title(f'K-Means Clustering (K={optimal_k})')
plt.xlabel('Median Income')
plt.ylabel('Average Rooms')
plt.ylim(0, 10) # Limiting y-axis for better visibility as AveRooms has outliers
plt.legend(title='Cluster')
plt.show()

print("\n--- Project Execution Completed ---")