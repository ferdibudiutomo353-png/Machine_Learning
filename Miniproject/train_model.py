"""Latih 3 model (GridSearchCV), pilih terbaik berdasarkan recall lalu F1, simpan ke .pkl.
Jalankan sekali:  python train_model.py
Penulis: Bagas Pratama (202343500161)"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FITUR = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
         "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
NOL_ARTINYA_KOSONG = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

def add_features(d):
    """Fitur turunan (harus sama persis di training dan di aplikasi)."""
    d = d.copy()
    d["bmi_kelas"] = pd.cut(d["BMI"], bins=[0, 18.5, 25, 30, 200], labels=[0, 1, 2, 3]).astype(float)
    d["glukosa_tinggi"] = (d["Glucose"] >= 140).astype(float).where(d["Glucose"].notna())
    return d

df = pd.read_csv("data/diabetes.csv")
df[NOL_ARTINYA_KOSONG] = df[NOL_ARTINYA_KOSONG].replace(0, np.nan)  # 0 = data hilang
print("Ukuran data:", df.shape)
print("Missing value:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("Sebaran Outcome:\n", df["Outcome"].value_counts())

X, y = add_features(df[FITUR]), df["Outcome"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
cv = StratifiedKFold(5, shuffle=True, random_state=42)

def pipe(clf, scale=True):
    langkah = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        langkah.append(("sc", StandardScaler()))
    return Pipeline(langkah + [("clf", clf)])

kandidat = {
    "Logistic Regression": (pipe(LogisticRegression(max_iter=2000, class_weight="balanced")),
                            {"clf__C": [0.1, 1, 10]}),
    "Random Forest": (pipe(RandomForestClassifier(random_state=42, class_weight="balanced"), scale=False),
                      {"clf__n_estimators": [100, 200], "clf__max_depth": [None, 6],
                       "clf__min_samples_leaf": [1, 4]}),
    "SVM (RBF)": (pipe(SVC(probability=True, random_state=42, class_weight="balanced")),
                  {"clf__C": [0.5, 5], "clf__gamma": ["scale", 0.05]}),
}

hasil, laporan = {}, {}
for nama, (est, grid) in kandidat.items():
    gs = GridSearchCV(est, grid, cv=cv, scoring="f1", n_jobs=-1).fit(X_tr, y_tr)
    yp, pr = gs.predict(X_te), gs.predict_proba(X_te)[:, 1]
    hasil[nama] = gs.best_estimator_
    laporan[nama] = {"akurasi": accuracy_score(y_te, yp), "precision": precision_score(y_te, yp),
                     "recall": recall_score(y_te, yp), "f1": f1_score(y_te, yp),
                     "roc_auc": roc_auc_score(y_te, pr), "param": gs.best_params_}
    print(nama, {k: round(v, 3) for k, v in laporan[nama].items() if k != "param"})

terbaik = max(laporan, key=lambda n: (laporan[n]["recall"], laporan[n]["f1"]))
print("\nModel terbaik:", terbaik)
joblib.dump(hasil[terbaik], "model_diabetes.pkl")
with open("metrik.json", "w") as f:
    json.dump({"terbaik": terbaik, "metrik": laporan, "n_data": len(df)}, f, indent=2, default=str)
print("Tersimpan: model_diabetes.pkl, metrik.json")
