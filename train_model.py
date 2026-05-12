"""
train_model.py — Student Lifestyle → Stress Level
===================================================
Dataset : student_lifestyle_100k.csv  (100,000 оюутан)
Target  : Stress_Level (2–10)
Split   : 70% Train / 30% Test
Загварууд: Linear Regression, Ridge, Decision Tree,
           Random Forest, SVR, K-Neighbors, Gradient Boosting

Ажиллуулах:  python3 train_model.py
"""

import os, pickle, time
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "student_lifestyle_100k.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 66)
print("  STUDENT LIFESTYLE → STRESS LEVEL  |  7 ЗАГВАР ХАРЬЦУУЛАХ")
print("=" * 66)

# ── 1. Өгөгдөл ──────────────────────────────────────────────────
print("\n Өгөгдөл ачааллаж байна...")
df = pd.read_csv(DATA_PATH)
df = df.drop(columns=["Student_ID"])
print(f"    {df.shape[0]:,} мөр, {df.shape[1]} багана")

# ── 2. Encoding ──────────────────────────────────────────────────
encoders = {}
for col in ["Gender", "Department"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

df["Depression"] = df["Depression"].astype(int)

# ── 3. Feature / Target ──────────────────────────────────────────
FEATURES = ["Age", "Gender", "Department", "CGPA",
            "Sleep_Duration", "Study_Hours",
            "Social_Media_Hours", "Physical_Activity", "Depression"]
TARGET   = "Stress_Level"

X, y = df[FEATURES], df[TARGET]

# ── 4. 70/30 хуваах ──────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)
print(f"\n 70/30 хуваарилалт:")
print(f"   Train : {len(X_train):>7,} мөр  (70%)")
print(f"   Test  : {len(X_test):>7,} мөр  (30%)")

# SVR, KNN-д ашиглах бага дэд өгөгдөл (хурд хэмнэх)
X_train_small, _, y_train_small, _ = train_test_split(
    X_train, y_train, train_size=10000, random_state=42
)
print(f"   SVR/KNN сургалт: 10,000 мөр (хурд хэмнэх)")

# ── 5. Загварууд тодорхойлох ─────────────────────────────────────
models = {
    "Linear Regression" : (LinearRegression(),              X_train,       y_train),
    "Ridge Regression"  : (Ridge(alpha=1.0),                X_train,       y_train),
    "Decision Tree"     : (DecisionTreeRegressor(
                              max_depth=10, min_samples_leaf=5,
                              random_state=42),              X_train,       y_train),
    "Random Forest"     : (RandomForestRegressor(
                              n_estimators=200, max_depth=12,
                              min_samples_leaf=5,
                              random_state=42, n_jobs=-1),   X_train,       y_train),
    "SVR"               : (SVR(kernel="rbf", C=1.0,
                              epsilon=0.5),                  X_train_small, y_train_small),
    "K-Neighbors"       : (KNeighborsRegressor(
                              n_neighbors=10, n_jobs=-1),    X_train_small, y_train_small),
    "Gradient Boosting" : (GradientBoostingRegressor(
                              n_estimators=200, learning_rate=0.1,
                              max_depth=5, random_state=42), X_train,       y_train),
}

print(f"\n{'─'*66}")
print(f"{'Загвар':<20} {'Train MAE':>9} {'Test MAE':>9} {'R²':>7} {'±1 Acc':>8} {'Хугацаа':>8}")
print(f"{'─'*66}")

best_model, best_mae = None, 999
results = {}

for name, (mdl, Xtr, ytr) in models.items():
    t0 = time.time()
    mdl.fit(Xtr, ytr)
    elapsed = time.time() - t0

    ytr_p = mdl.predict(Xtr).clip(2, 10)
    yte_p = mdl.predict(X_test).clip(2, 10)

    tr_mae = mean_absolute_error(ytr,    ytr_p)
    te_mae = mean_absolute_error(y_test, yte_p)
    te_r2  = r2_score(y_test, yte_p)
    acc1   = (np.abs(np.round(yte_p) - y_test.values) <= 1).mean()

    flag = " *" if name in ["SVR", "K-Neighbors"] else ""
    print(f"  {name:<18}{flag:<2} {tr_mae:>9.3f} {te_mae:>9.3f} {te_r2:>7.3f} {acc1*100:>7.1f}%  {elapsed:>6.1f}с")

    results[name] = dict(model=mdl, tr_mae=tr_mae, te_mae=te_mae,
                         te_r2=te_r2, acc1=acc1, pred=yte_p, time=elapsed)
    if te_mae < best_mae:
        best_mae, best_model = te_mae, name

print(f"{'─'*66}")
print(f"  * SVR, K-Neighbors: 10,000 дэд өгөгдөл дээр сургасан")
print(f"\n  🏆 Хамгийн сайн загвар: {best_model}  (MAE={best_mae:.3f})")

# ── 6. Шилдэг загварын дэлгэрэнгүй үнэлгээ ──────────────────────
mdl   = results[best_model]["model"]
yte_p = results[best_model]["pred"]

rmse   = np.sqrt(mean_squared_error(y_test, yte_p))
acc_ex = (np.round(yte_p) == y_test.values).mean()
acc_1  = (np.abs(np.round(yte_p) - y_test.values) <= 1).mean()
acc_2  = (np.abs(np.round(yte_p) - y_test.values) <= 2).mean()

print(f"\n [{best_model}] Дэлгэрэнгүй үнэлгээ (Test: {len(X_test):,} мөр):")
print(f"   MAE            : {results[best_model]['te_mae']:.4f}")
print(f"   RMSE           : {rmse:.4f}")
print(f"   R² Score       : {results[best_model]['te_r2']:.4f}")
print(f"   Яг таасан      : {acc_ex*100:.1f}%")
print(f"   ±1 нарийвчлал  : {acc_1*100:.1f}%")
print(f"   ±2 нарийвчлал  : {acc_2*100:.1f}%")

# Overfitting шалгалт
tr_mae = results[best_model]["tr_mae"]
diff   = abs(tr_mae - results[best_model]["te_mae"])
if diff < 0.3:
    print(f"   Overfitting байхгүй  (Train MAE={tr_mae:.3f}  |  зөрүү={diff:.3f})")
else:
    print(f"     Overfitting анзаарагдлаа  (Train MAE={tr_mae:.3f}  |  зөрүү={diff:.3f})")

# ── 7. Feature importance ─────────────────────────────────────────
if hasattr(mdl, "feature_importances_"):
    fi = pd.Series(mdl.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print(f"\n Feature importance ({best_model}):")
    for feat, imp in fi.items():
        bar = "█" * int(imp * 50)
        pct = imp * 100
        print(f"   {feat:<24} {bar:<25} {pct:.1f}%")

# ── 8. Хадгалах ───────────────────────────────────────────────────
payload = dict(
    model      = mdl,
    encoders   = encoders,
    features   = FEATURES,
    mae        = results[best_model]["te_mae"],
    r2         = results[best_model]["te_r2"],
    acc1       = acc_1,
    model_name = best_model,
)
path = os.path.join(MODEL_DIR, "stress_model.pkl")
with open(path, "wb") as f:
    pickle.dump(payload, f)

print(f"\nЗагвар хадгалагдлаа → {path}")
print("   Дараагийн алхам: python3 app.py → http://127.0.0.1:5000")
print("=" * 66)
