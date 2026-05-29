import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from sklearn.metrics import r2_score, mean_squared_error, accuracy_score

# ===================================================================
# 1. Load and Clean Data
# ===================================================================
df = pd.read_csv(r"C:\Users\Manik Prabhu\Downloads\city_day.csv")
df = df.dropna(subset=["AQI"])                     # Drop rows without AQI
df = df.fillna(df.median(numeric_only=True))      # Simple numeric imputation
print("Data shape:", df.shape)

# ===================================================================
# 2. Feature Selection
# ===================================================================
pollutants = ['PM2.5','PM10','NO2','CO','SO2','O3']
pollutants = [c for c in pollutants if c in df.columns]

df["month"] = pd.to_datetime(df["Date"]).dt.month

features = pollutants + ["month"]
if "City" in df.columns:
    features = ["City"] + features

X = df[features]
y_reg = df["AQI"]

# ===================================================================
# 3. Preprocessing Pipeline
# ===================================================================
numeric_features = [c for c in X.columns if X[c].dtype != "object"]
categorical_features = ["City"] if "City" in X.columns else []

preprocess = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
])

X_prep = preprocess.fit_transform(X)
X_prep = X_prep.toarray()  # Convert sparse to dense for classifiers

# Split for Regression & Classification
X_train, X_test, y_train, y_test = train_test_split(X_prep, y_reg, test_size=0.2, random_state=42)

# ===================================================================
# 4. Regression
# ===================================================================
reg_models = {
    "Linear Regression": LinearRegression(),
    "KNN Regressor": KNeighborsRegressor(),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=100)
}

print("\n=== REGRESSION RESULTS ===")
for name, model in reg_models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    print(f"{name}: R2={r2:.3f}, RMSE={rmse:.1f}")

# ===================================================================
# 5. Convert AQI to Classification Labels
# ===================================================================
bins = [0,50,100,200,300,400,10000]
labels = ["Good","Satisfactory","Moderate","Poor","Very Poor","Severe"]
df["AQI_Class"] = pd.cut(df["AQI"], bins=bins, labels=labels)

y_clf = LabelEncoder().fit_transform(df["AQI_Class"])
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_prep, y_clf, test_size=0.2, random_state=42, stratify=y_clf
)

# ===================================================================
# 6. Classification
# ===================================================================
clf_models = {
    "Logistic Regression": LogisticRegression(max_iter=500),
    "KNN Classifier": KNeighborsClassifier(),
    "SVM": SVC(),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(n_estimators=100),
    "MLP Classifier": MLPClassifier(max_iter=300)
}

print("\n=== CLASSIFICATION RESULTS ===")
for name, clf in clf_models.items():
    clf.fit(X_train_c, y_train_c)
    pred = clf.predict(X_test_c)
    acc = accuracy_score(y_test_c, pred)
    print(f"{name}: Accuracy={acc:.3f}")

# ===================================================================
# 7. Simple Plots
# ===================================================================
plt.figure(figsize=(6,4))
plt.scatter(df["PM2.5"], df["AQI"])
plt.xlabel("PM2.5")
plt.ylabel("AQI")
plt.title("PM2.5 vs AQI")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x=df["AQI_Class"])
plt.title("AQI Class Distribution")
plt.xticks(rotation=30)
plt.show()

# ===================================================================
# 8. Additional Plots
# ===================================================================

# Correlation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df[pollutants + ["AQI"]].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap of Pollutants and AQI")
plt.show()

# Boxplots of Pollutants vs AQI
for pollutant in pollutants:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=pd.qcut(df[pollutant], q=4), y=df["AQI"])
    plt.xlabel(f"{pollutant} Quartiles")
    plt.ylabel("AQI")
    plt.title(f"AQI vs {pollutant}")
    plt.show()

# Pairplot
sns.pairplot(df[pollutants + ["AQI"]])
plt.suptitle("Pairplot of Pollutants and AQI", y=1.02)
plt.show()

# AQI Trend Over Months
monthly_aqi = df.groupby("month")["AQI"].mean()
plt.figure(figsize=(7,4))
sns.lineplot(x=monthly_aqi.index, y=monthly_aqi.values, marker="o")
plt.xlabel("Month")
plt.ylabel("Average AQI")
plt.title("Monthly AQI Trend")
plt.show()

# City-wise AQI Boxplot
if "City" in df.columns:
    plt.figure(figsize=(10,5))
    sns.boxplot(x="City", y="AQI", data=df)
    plt.xticks(rotation=45)
    plt.title("AQI Distribution per City")
    plt.show()

# ===================================================================
# 9. Clustering (KMeans)
# ===================================================================
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_prep)
df["Cluster"] = clusters
print("\nCluster counts:", df["Cluster"].value_counts().to_dict())

# Cluster Visualization by Top 2 Pollutants
if len(pollutants) >= 2:
    plt.figure(figsize=(7,5))
    sns.scatterplot(x=df[pollutants[0]], y=df[pollutants[1]], hue=df["Cluster"], palette="viridis", s=50)
    plt.xlabel(pollutants[0])
    plt.ylabel(pollutants[1])
    plt.title("KMeans Clusters by Top 2 Pollutants")
    plt.show()

# ===================================================================
# 10. PCA Visualization
# ===================================================================
pca = PCA(n_components=2)
pca_data = pca.fit_transform(X_prep)

plt.figure(figsize=(7,5))
plt.scatter(pca_data[:,0], pca_data[:,1], c=clusters, cmap="viridis", s=20)
plt.title("PCA (2D) with KMeans Clusters")
plt.show()

# ===================================================================
# 11. Cross Validation
# ===================================================================
kf = KFold(n_splits=5, shuffle=True, random_state=42)
rf = RandomForestRegressor(n_estimators=100)
cv_r2 = cross_val_score(rf, X_prep, y_reg, cv=kf, scoring="r2")

print("\n5-fold CV R2 (Random Forest):", cv_r2.mean())
print("Pipeline Completed.")