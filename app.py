"""
app.py — Student Stress Level Detection System
------------------------------------------------
Ажиллуулах: python3 app.py
Нээх      : http://127.0.0.1:5000
"""

import os, pickle
import numpy as np
from flask import Flask, render_template, request, jsonify

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "stress_model.pkl")

app = Flask(__name__)

# ── Загвар ачаалах ──────────────────────────────────────
with open(MODEL_PATH, "rb") as f:
    pkg = pickle.load(f)

MODEL    = pkg["model"]
ENCODERS = pkg["encoders"]
FEATURES = pkg["features"]
MODEL_MAE = pkg["mae"]
MODEL_R2  = pkg["r2"]
MODEL_ACC1 = pkg["acc1"]

# ── Зөвлөмжийн мэдээлэл ────────────────────────────────
TIPS = {
    "Sleep_Duration": {
        "label": "Унтах цаг",
        "risk": lambda v: v < 6,
        "tip_risk": "6 цагаас бага унтах нь стрессийг эрс нэмэгдүүлнэ. 7–9 цаг унтахыг зорь.",
        "tip_ok":   "Унтах цаг хангалттай байна. Үргэлжлүүлж хадгал.",
    },
    "Physical_Activity": {
        "label": "Биеийн идэвх (мин/долоо хоног)",
        "risk": lambda v: v < 90,
        "tip_risk": "Долоо хоногт 90 минутаас бага хөдөлгөөн стрессийг нэмэгдүүлнэ. Өдөрт 15+ мин хөдөлгөөн хий.",
        "tip_ok":   "Биеийн идэвх сайн байна. Тогтмол үргэлжлүүл.",
    },
    "Social_Media_Hours": {
        "label": "Нийгмийн хэрэгсэл (цаг/өдөр)",
        "risk": lambda v: v > 4,
        "tip_risk": "Өдөрт 4+ цаг нийгмийн хэрэгсэл хэрэглэх нь сэтгэл зүйд сөргөөр нөлөөлнэ.",
        "tip_ok":   "Нийгмийн хэрэгслийн хэрэглээ хэвийн байна.",
    },
    "Study_Hours": {
        "label": "Суралцах цаг (цаг/өдөр)",
        "risk": lambda v: v > 8,
        "tip_risk": "Өдөрт 8+ цаг судлах нь шатамхайлалд хүргэж болно. Амралтыг орхигдуулах хэрэггүй.",
        "tip_ok":   "Суралцах цаг тэнцвэртэй байна.",
    },
    "CGPA": {
        "label": "GPA (4.0 системд)",
        "risk": lambda v: v < 2.5,
        "tip_risk": "GPA бага байх нь сурлагын дарамттай холбоотой байдаг.",
        "tip_ok":   "GPA хэвийн буюу сайн байна.",
    },
    "Depression": {
        "label": "Сэтгэл гутрал",
        "risk": lambda v: v == 1,
        "tip_risk": "Сэтгэл гутрал стресстэй шууд холбоотой. Мэргэжилтэнтэй зөвлөлдөхийг зөвлөж байна.",
        "tip_ok":   "Сэтгэл гутралын шинж тэмдэг байхгүй байна.",
    },
}


def predict_stress(data: dict) -> dict:
    row = []
    for feat in FEATURES:
        val = data.get(feat, 0)
        if feat in ENCODERS:
            try:
                val = int(ENCODERS[feat].transform([str(val)])[0])
            except Exception:
                val = 0
        row.append(float(val))

    score = float(np.clip(MODEL.predict([row])[0], 2, 10))

    # Категори
    if score <= 3:
        level, color, emoji = "Бага",  "#4CAF50", "😊"
        advice = "Стрессийн түвшин бага байна. Одоогийн амьдралын хэв маягаа хадгалаарай."
    elif score <= 5:
        level, color, emoji = "Дунд", "#FF9800", "😐"
        advice = "Стресс дунд зэрэг байна. Унтах болон биеийн идэвхэд анхаарлаа хандуул."
    elif score <= 7:
        level, color, emoji = "Өндөр", "#FF5722", "😟"
        advice = "Стресс өндөр байна. Амралт, биеийн тамир, нийгмийн хэрэгслийн хэрэглээг тохируул."
    else:
        level, color, emoji = "Маш өндөр", "#F44336", "😰"
        advice = "Стресс маш өндөр байна. Яаралтай амрах, мэргэжилтэнтэй зөвлөлдөхийг зөвлөж байна."

    # Хүчин зүйлс
    factors = []
    for key, cfg in TIPS.items():
        val  = float(data.get(key, 0))
        high = cfg["risk"](val)
        factors.append({
            "key":   key,
            "label": cfg["label"],
            "value": val,
            "high":  high,
            "tip":   cfg["tip_risk"] if high else cfg["tip_ok"],
        })

    return {
        "score":       round(score, 1),
        "level":       level,
        "color":       color,
        "emoji":       emoji,
        "advice":      advice,
        "factors":     factors,
        "risk_count":  sum(1 for f in factors if f["high"]),
        "model_info":  {
            "mae":  round(MODEL_MAE, 3),
            "r2":   round(MODEL_R2,  3),
            "acc1": round(MODEL_ACC1 * 100, 1),
        },
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    return jsonify(predict_stress(data))


if __name__ == "__main__":
    print(f"Загвар: MAE={MODEL_MAE:.3f}  R²={MODEL_R2:.3f}  ±1Acc={MODEL_ACC1*100:.1f}%")
    print("http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
