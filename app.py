"""
app.py — Student Stress Level Detection System
------------------------------------------------
Ажиллуулах: python3 app.py
Нээх      : http://127.0.0.1:5000
"""

import os, pickle, sys
import numpy as np
from flask import Flask, render_template, request, jsonify

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "stress_model.pkl")

app = Flask(__name__)

try:
    with open(MODEL_PATH, "rb") as f:
        pkg = pickle.load(f)
except FileNotFoundError:
    sys.stderr.write(
        f"model/stress_model.pkl байхгүй байна ({MODEL_PATH}). "
        f"Эхлээд: python3 train_model.py\n"
    )
    sys.exit(1)

MODEL       = pkg["model"]
ENCODERS    = pkg["encoders"]
FEATURES    = pkg["features"]
MODEL_MAE   = pkg["mae"]
MODEL_R2    = pkg["r2"]
MODEL_ACC1  = pkg["acc1"]
MODEL_EXACT = pkg.get("acc_exact", 0.25)
MODEL_NAME  = pkg.get("model_name", type(MODEL).__name__)

# ── Загварын feature importance жин (загвараас динамикаар авна) ─
if hasattr(MODEL, "feature_importances_"):
    _fi = MODEL.feature_importances_
    FEATURE_WEIGHTS = {feat: float(w) for feat, w in zip(FEATURES, _fi)}
else:
    # Regression загварт feature_importances_ байхгүй бол тэгш жин
    FEATURE_WEIGHTS = {feat: 1.0 / len(FEATURES) for feat in FEATURES}

# ── Хүчин зүйлсийн тайлбар ──────────────────────────────────────
TIPS = {
    "Sleep_Duration": {
        "label": "Унтах цаг",
        "risk":     lambda v: v < 6,
        "tip_risk": "7–9 цаг унтах нь стрессийг эрс бууруулна",
        "tip_ok":   "Унтах цаг хангалттай байна",
    },
    "Physical_Activity": {
        "label": "Биеийн идэвх (мин/7 хоног)",
        "risk":     lambda v: v < 90,
        "tip_risk": "Долоо хоногт 150+ мин хөдлөх нь тархины эндорфин нэмэгдүүлнэ",
        "tip_ok":   "Биеийн идэвх хангалттай байна",
    },
    "Social_Media_Hours": {
        "label": "Нийгмийн хэрэгсэл (цаг/өдөр)",
        "risk":     lambda v: v > 4,
        "tip_risk": "Өдөрт 2 цаг хүртэл бууруулах нь сэтгэл зүйд эерэгээр нөлөөлнэ",
        "tip_ok":   "Нийгмийн хэрэгслийн хэрэглээ хэвийн байна",
    },
    "Study_Hours": {
        "label": "Суралцах цаг (цаг/өдөр)",
        "risk":     lambda v: v > 8,
        "tip_risk": "Pomodoro (25+5 мин) аргаар суралцаж амрах завсарлага авах",
        "tip_ok":   "Суралцах цаг тэнцвэртэй байна",
    },
    "CGPA": {
        "label": "GPA (4.0 системд)",
        "risk":     lambda v: v < 2.5,
        "tip_risk": "Багш, зөвлөхтэй уулзаж нэмэлт дэмжлэг авах",
        "tip_ok":   "GPA хэвийн буюу сайн байна",
    },
    "Depression": {
        "label": "Сэтгэл гутрал",
        "risk":     lambda v: v == 1,
        "tip_risk": "Сэтгэл зүйч буюу зөвлөхтэй уулзах нь хамгийн үр дүнтэй",
        "tip_ok":   "Сэтгэл гутралын шинж тэмдэг байхгүй байна",
    },
}


# ── AI шинжилгээний engine ───────────────────────────────────────
def generate_ai_analysis(data: dict, score: float, factors: list) -> dict:
    risk_keys = {f["key"] for f in factors if f["high"]}

    contributions = []
    for f in factors:
        w = FEATURE_WEIGHTS.get(f["key"], 0)
        contributions.append({**f, "weight": w, "pct": round(w * 100, 1)})
    contributions.sort(key=lambda x: -x["weight"])

    risk_contribs  = [c for c in contributions if c["high"]]
    total_risk_pct = round(sum(c["weight"] for c in risk_contribs) * 100, 1)

    # ── Яагаад тайлбар ──────────────────────────────────────────
    why_parts = []

    if "Sleep_Duration" in risk_keys:
        val = float(data.get("Sleep_Duration", 7))
        why_parts.append(
            f"унтах цаг ({val:.1f} цаг/шөнө) хангалтгүй байгаа нь "
            f"загварын шинжилгээгээр стрессийн "
            f"{round(FEATURE_WEIGHTS['Sleep_Duration']*100)}%-д нөлөөлж байна"
        )
    if "Physical_Activity" in risk_keys:
        val = float(data.get("Physical_Activity", 0))
        why_parts.append(
            f"биеийн идэвх ({val:.0f} мин/долоо хоног) хангалтгүй байгаа нь "
            f"стрессийн {round(FEATURE_WEIGHTS['Physical_Activity']*100)}%-д шууд нөлөөлж байна"
        )
    if "Social_Media_Hours" in risk_keys:
        val = float(data.get("Social_Media_Hours", 0))
        why_parts.append(
            f"нийгмийн хэрэгслийн хэрэглээ ({val:.1f} цаг/өдөр) хэт их байгаа нь "
            f"харьцуулалт болон сэтгэлзүйн дарамтыг нэмэгдүүлж байна"
        )
    if "Study_Hours" in risk_keys:
        val = float(data.get("Study_Hours", 0))
        why_parts.append(
            f"суралцах цаг ({val:.1f} цаг/өдөр) хэт их байгаа нь "
            f"шатамхайлалд хүргэж болзошгүй"
        )
    if "Depression" in risk_keys:
        why_parts.append(
            "сэтгэл гутралын шинж тэмдэг байгаа нь стрессийг шууд "
            "нэмэгдүүлэх хамгийн нөлөөтэй хүчин зүйл болж байна"
        )
    if "CGPA" in risk_keys:
        val = float(data.get("CGPA", 3.0))
        why_parts.append(
            f"GPA ({val:.1f}) бага байгаа нь сурлагын дарамт, "
            f"шийдэмгий бус байдлыг нэмэгдүүлж байна"
        )

    if not why_parts:
        why = (
            "Шинжилгээний дүнгээр таны амьдралын хэв маяг нийтдээ эрсдэлгүй "
            "түвшинд байна. Унтах болон биеийн идэвхийн одоогийн дэглэмийг "
            "хадгалснаар стресс доогуур хэвээр байх боломжтой."
        )
    elif len(why_parts) == 1:
        why = (
            f"Шинжилгээний дүнгээр таны {why_parts[0]}. "
            f"Энэ нэг хүчин зүйл таны стрессийн {total_risk_pct}%-ийг тайлбарлаж байна."
        )
    else:
        joined = ", мөн ".join(why_parts)
        why = (
            f"Шинжилгээний дүнгээр таны {joined}. "
            f"Эдгээр хүчин зүйлс нийлэн таны стрессийн {total_risk_pct}%-ийг бүрдүүлж байна."
        )

    # ── Тэргүүлэх зөвлөмжүүд (нөлөөллийн дарааллаар) ──────────
    priorities = []
    for c in risk_contribs[:3]:
        key = c["key"]
        val = float(data.get(key, 0))

        if key == "Sleep_Duration":
            priorities.append({
                "icon":   "",
                "title":  "Унтах цагаа нэмэгдүүл",
                "action": (
                    f"Одоо {val:.1f} цаг унтаж байгаа бол 7.5 цаг болгон нэмэх зорилт тавь. "
                    f"Унтахын өмнө 30 минутын өмнө дэлгэц харахаа болиулж, өрөөний гэрлийг бүдгэрүүл."
                ),
                "impact": f"Стрессэд {c['pct']}% нөлөөтэй",
                "pct":    c["pct"],
            })
        elif key == "Physical_Activity":
            need = max(0, 150 - val)
            priorities.append({
                "icon":   "",
                "title":  "Биеийн идэвхийг нэмэгдүүл",
                "action": (
                    f"Долоо хоногт {val:.0f}→150 мин болгох ({need:.0f} мин нэмэх). "
                    f"Хамгийн хялбар арга: өдөр бүр 20–25 минут хурдан алхах."
                ),
                "impact": f"Стрессэд {c['pct']}% нөлөөтэй",
                "pct":    c["pct"],
            })
        elif key == "Social_Media_Hours":
            priorities.append({
                "icon":   "",
                "title":  "Нийгмийн хэрэгслийн хязгаар тавь",
                "action": (
                    f"Өдөрт {val:.1f}→2 цаг болгон бууруул. "
                    f"Утасны Screen Time тохиргоонд хязгаар тавих нь хамгийн үр дүнтэй."
                ),
                "impact": f"Стрессэд {c['pct']}% нөлөөтэй",
                "pct":    c["pct"],
            })
        elif key == "Study_Hours":
            priorities.append({
                "icon":   "",
                "title":  "Суралцах цагаа тохируул",
                "action": (
                    f"Өдөрт {val:.1f}→6 цаг болгон бууруул. "
                    f"Pomodoro арга (25 мин судалгаа + 5 мин амрах) туршиж үз."
                ),
                "impact": f"Стрессэд {c['pct']}% нөлөөтэй",
                "pct":    c["pct"],
            })
        elif key == "CGPA":
            priorities.append({
                "icon":   "",
                "title":  "Сурлагын дэмжлэг авах",
                "action": (
                    "Багш, зөвлөхтэй нэг-нэгтэй уулзаж нэмэлт дэмжлэг авах. "
                    "Суралцах бүлэгт нэгдэх нь ганцаардлыг бууруулна."
                ),
                "impact": f"Стрессэд {c['pct']}% нөлөөтэй",
                "pct":    c["pct"],
            })
        elif key == "Depression":
            priorities.append({
                "icon":   "",
                "title":  "Сэтгэл зүйн дэмжлэг авах",
                "action": (
                    "Сэтгэл зүйч буюу зөвлөхтэй уулзах нь хамгийн үр дүнтэй арга. "
                    "Сургуулийн психологийн үйлчилгээ ихэвчлэн үнэ төлбөргүй байдаг."
                ),
                "impact": f"Стрессэд {c['pct']}% нөлөөтэй",
                "pct":    c["pct"],
            })

    if not priorities:
        for c in contributions[:2]:
            key = c["key"]
            if key == "Sleep_Duration":
                priorities.append({
                    "icon":   "",
                    "title":  "Унтах дэглэмээ хадгал",
                    "action": "Өдөр бүр ижил цагт унтаж босох нь биоритмийг тогтвортой байлгана.",
                    "impact": f"Хамгийн нөлөөтэй хүчин зүйл ({c['pct']}%)",
                    "pct":    c["pct"],
                })
            elif key == "Physical_Activity":
                priorities.append({
                    "icon":   "",
                    "title":  "Биеийн идэвхийг хадгал",
                    "action": "Долоо хоногт 150+ минутын хөдөлгөөнийг тогтмол үргэлжлүүл.",
                    "impact": f"2 дахь нөлөөтэй хүчин зүйл ({c['pct']}%)",
                    "pct":    c["pct"],
                })

    return {
        "why":            why,
        "priorities":     priorities,
        "contributions":  contributions,
        "risk_total_pct": total_risk_pct,
    }


class PredictInputError(ValueError):
    pass


def predict_stress(data: dict) -> dict:
    if not isinstance(data, dict):
        raise PredictInputError("JSON биет dict байх ёстой")

    missing = [f for f in FEATURES if f not in data]
    if missing:
        raise PredictInputError(
            f"Дутуу талбарууд: {', '.join(missing)}"
        )

    row = []
    for feat in FEATURES:
        val = data[feat]
        if feat in ENCODERS:
            try:
                val = int(ENCODERS[feat].transform([str(val)])[0])
            except ValueError:
                raise PredictInputError(
                    f"'{feat}' талбарт танигдахгүй утга: {val!r}"
                )
        try:
            row.append(float(val))
        except (TypeError, ValueError):
            raise PredictInputError(
                f"'{feat}' талбар тоон утга байх ёстой, ирсэн: {val!r}"
            )

    score = float(np.clip(MODEL.predict([row])[0], 2, 10))

    if score <= 3:
        level, color = "Бага",      "#4CAF50"
        advice = "Стрессийн түвшин бага байна. Одоогийн амьдралын хэв маягаа хадгалаарай."
    elif score <= 5:
        level, color = "Дунд",      "#FF9800"
        advice = "Стресс дунд зэрэг байна. Унтах болон биеийн идэвхэд анхаарлаа хандуул."
    elif score <= 7:
        level, color = "Өндөр",     "#FF5722"
        advice = "Стресс өндөр байна. Амралт, биеийн тамир, нийгмийн хэрэгслийн хэрэглээг тохируул."
    else:
        level, color = "Маш өндөр", "#F44336"
        advice = "Стресс маш өндөр байна. Яаралтай амрах, мэргэжилтэнтэй зөвлөлдөхийг зөвлөж байна."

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

    analysis = generate_ai_analysis(data, score, factors)

    return {
        "score":      round(score, 1),
        "level":      level,
        "color":      color,
        "advice":     advice,
        "factors":    factors,
        "risk_count": sum(1 for f in factors if f["high"]),
        "model_info": {
            "mae":   round(MODEL_MAE,   3),
            "r2":    round(MODEL_R2,    3),
            "acc1":  round(MODEL_ACC1  * 100, 1),
            "exact": round(MODEL_EXACT * 100, 1),
        },
        "analysis":   analysis,
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "JSON биет шаардлагатай"}), 400
    try:
        return jsonify(predict_stress(data))
    except PredictInputError as e:
        return jsonify({"error": str(e)}), 400


@app.route("/info")
def info():
    return jsonify({
        "model_name": MODEL_NAME,
        "features":   FEATURES,
        "mae":        round(MODEL_MAE,   4),
        "r2":         round(MODEL_R2,    4),
        "acc1":       round(MODEL_ACC1,  4),
        "acc_exact":  round(MODEL_EXACT, 4),
    })


if __name__ == "__main__":
    print(f"Загвар: MAE={MODEL_MAE:.3f}  R²={MODEL_R2:.3f}  ±1Acc={MODEL_ACC1*100:.1f}%")
    print("http://127.0.0.1:5000")
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", port=5000)
