# heart_disease_pipeline.py

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from joblib import dump

# --------------------------
# 1. Load Dataset
# --------------------------
DATA_PATH = "data/heart_disease.csv"

df = pd.read_csv(DATA_PATH)

NUMERIC_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_COLS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
TARGET_COL = "target"

X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]

# --------------------------
# 2. Preprocessing
# --------------------------
numeric_tf = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_tf = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_tf, NUMERIC_COLS),
    ("cat", categorical_tf, CATEGORICAL_COLS)
])

# --------------------------
# 3. PCA
# --------------------------
pca = PCA()
pipe_pca = Pipeline([("pre", preprocessor), ("pca", pca)])
pipe_pca.fit(X)

cum_var = np.cumsum(pipe_pca.named_steps["pca"].explained_variance_ratio_)
plt.plot(range(1, len(cum_var)+1), cum_var, marker="o")
plt.xlabel("Components")
plt.ylabel("Cumulative Variance")
plt.title("PCA Variance Explained")
os.makedirs("results", exist_ok=True)
plt.savefig("results/pca_variance.png")
plt.close()

# --------------------------
# 4. Supervised Learning
# --------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

models = {
    "LogReg": LogisticRegression(max_iter=1000),
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
    "SVM": SVC(probability=True, random_state=42)
}

results = {}
best_model = None
best_auc = -1

for name, model in models.items():
    pipe = Pipeline([("pre", preprocessor), ("clf", model)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    results[name] = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auc": auc
    }

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"{name} AUC={auc:.2f}")

    if auc > best_auc:
        best_auc, best_model = auc, pipe

plt.legend()
plt.title("ROC Curves")
plt.savefig("results/roc_curves.png")
plt.close()

print("Supervised Results:", results)

# --------------------------
# 5. Unsupervised Learning
# --------------------------
inertias = []
for k in range(2, 6):  # عشان الداتا صغيرة هنخليها لحد 5
    km = Pipeline([
        ("pre", preprocessor),
        ("km", KMeans(n_clusters=k, random_state=42, n_init=10))
    ])
    km.fit(X)
    inertias.append(km.named_steps["km"].inertia_)

plt.plot(range(2, 6), inertias, marker="o")
plt.title("KMeans Elbow")
plt.savefig("results/kmeans_elbow.png")
plt.close()

Xp = preprocessor.fit_transform(X)
if hasattr(Xp, "toarray"):
    Xp = Xp.toarray()
       
Z = linkage(Xp, method="ward")
dendrogram(Z, truncate_mode="level", p=3)
plt.title("Hierarchical Clustering")
plt.savefig("results/hierarchical.png")
plt.close()

# --------------------------
# 6. Hyperparameter Tuning (RF مثال)
# --------------------------
grid = GridSearchCV(
    Pipeline([("pre", preprocessor), ("rf", RandomForestClassifier(random_state=42))]),
    {"rf__n_estimators": [50, 100, 200], "rf__max_depth": [None, 5, 10]},
    cv=3, scoring="roc_auc"
)
grid.fit(X_train, y_train)
print("Best RF params:", grid.best_params_, "Score:", grid.best_score_)

# --------------------------
# 7. Save Final Model
# --------------------------
os.makedirs("models", exist_ok=True)
dump(best_model, "models/final_model.pkl")
print("Final model saved to models/final_model.pkl")
