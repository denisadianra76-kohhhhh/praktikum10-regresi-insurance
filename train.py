"""Latih, evaluasi, dan simpan pipeline regresi biaya asuransi."""
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIK = ["age", "bmi", "children"]
KATEGORIKAL = ["sex", "smoker", "region"]
TARGET = "charges"

df = pd.read_csv("insurance.csv").drop_duplicates()
X, y = df[NUMERIK + KATEGORIKAL], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


def buat_pipeline(model):
    preprocessing = ColumnTransformer([
        ("num", StandardScaler(), NUMERIK),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), KATEGORIKAL),
    ])
    return Pipeline([("preprocessing", preprocessing), ("model", model)])


kandidat = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=200, max_depth=6, min_samples_leaf=5, random_state=42
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42
    ),
}

# Pemilihan model hanya memakai data latih (cross-validation)
skor_cv = {}
for nama, model in kandidat.items():
    skor = cross_val_score(buat_pipeline(model), X_train, y_train, cv=5, scoring="r2")
    skor_cv[nama] = skor.mean()

perbandingan = []
for nama, model in kandidat.items():
    pipe = buat_pipeline(model).fit(X_train, y_train)
    pred = pipe.predict(X_test)
    perbandingan.append({
        "model": nama,
        "cv_r2": round(skor_cv[nama], 4),
        "mae": round(mean_absolute_error(y_test, pred), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 2),
        "r2": round(r2_score(y_test, pred), 4),
    })
print(pd.DataFrame(perbandingan).to_string(index=False))

terbaik = max(skor_cv, key=skor_cv.get)
pipeline = buat_pipeline(kandidat[terbaik]).fit(X_train, y_train)
joblib.dump(pipeline, "model.joblib", compress=3)

info = {
    "algoritma": terbaik,
    "dataset": "insurance.csv (biaya asuransi kesehatan)",
    "jumlah_data": len(df),
    "fitur": NUMERIK + KATEGORIKAL,
    "perbandingan": perbandingan,
    "versi": {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    },
}
with open("model_info.json", "w") as f:
    json.dump(info, f, indent=2)
print("Model terpilih:", terbaik)
