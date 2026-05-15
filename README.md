# Оюутны амьдралын хэв маяг ба стрессийн түвшинг таамаглах машин сургалтын систем

### Зорилго

Энэхүү судалгаанд оюутнуудын амьдралын хэв маягийн мэдээлэл ашиглан стрессийн түвшинг таамаглах машин сургалтын загвар боловсруулав. Kaggle платформоос авсан 100,000 оюутны өгөгдлийн санд суурилан Random Forest Regressor алгоритмыг сургасны үр дүнд тест өгөгдөл дээр **±1 нарийвчлал 75.2%, R² = 0.375** үзүүлэлтэд хүрлээ.

Загварын хамгийн нөлөөтэй хүчин зүйл нь **унтах цаг (59.9%)** болон **биеийн идэвх (30.6%)** байсан нь нийгмийн хэрэгслийн хэрэглээнээс илүү амьдралын үндсэн хэв маяг стресст нөлөөлдгийг харуулав. Судалгааны үр дүнд суурилан оюутны мэдээллийг оруулснаар стрессийн түвшинг тодорхойлох Flask веб апп бүтээв.

## Эх сурвалж

Ашигласан өгөгдлийн сан: **Student Depression & Lifestyle (100k)**. Энэхүү датасетийг Kaggle платформоос ([www.kaggle.com/datasets/aldinwhyudii/student-depression-and-lifestyle-100k-data](https://www.kaggle.com/datasets/aldinwhyudii/student-depression-and-lifestyle-100k-data)) татаж авсан. Өгөгдлийн сан нь 100,000 оюутны амьдралын хэв маяг, сэтгэлзүйн байдлыг агуулсан судалгааны зориулалттай датасет юм.

## Суулгах ба ажиллуулах

```bash
# 1. Virtualenv үүсгэх
python3 -m venv .venv
source .venv/bin/activate

# 2. Хамаарлуудыг суулгах
pip install -r requirements.txt

# 3. Загвар сургах (model/stress_model.pkl үүснэ)
python3 train_model.py

# 4. Веб апп ажиллуулах
python3 app.py
# http://127.0.0.1:5000 хаягийг нээнэ үү
```

Хөгжүүлэлтийн горимд ажиллуулахдаа `FLASK_DEBUG=1 python3 app.py`.

## Оролтын шинжүүд

Загвар нь дараах 9 оролтыг хүлээн авч `Stress_Level`-ийг (2–10 хэмжээст) таамаглана:

| Шинж                 | Тайлбар                                  | Утгын төрөл / хязгаар    |
|----------------------|------------------------------------------|--------------------------|
| `Age`                | Нас                                      | бүхэл тоо                |
| `Gender`             | Хүйс                                     | `Female` / `Male`        |
| `Department`         | Суралцах салбар                          | текст (Science, Engineering гэх мэт) |
| `CGPA`               | Нэгдсэн голч оноо                        | 0.0 – 4.0                |
| `Sleep_Duration`     | Өдөрт унтах цаг                          | цаг                      |
| `Study_Hours`        | Өдөрт суралцах цаг                       | цаг                      |
| `Social_Media_Hours` | Өдөрт нийгмийн хэрэгсэлд зарцуулах цаг   | цаг                      |
| `Physical_Activity`  | 7 хоногт биеийн идэвхийн нийт хугацаа    | минут                    |
| `Depression`         | Сэтгэл гутралын шинж тэмдэг              | 0 (үгүй) / 1 (тийм)      |

## API

### `POST /predict`

Хүсэлт (бүх 9 талбар шаардлагатай):

```json
{
  "Age": 22, "Gender": "Female", "Department": "Science",
  "CGPA": 3.5, "Sleep_Duration": 7.3, "Study_Hours": 3.3,
  "Social_Media_Hours": 3.4, "Physical_Activity": 114, "Depression": 0
}
```

Хариу: `score` (2–10), `level` (Бага / Дунд / Өндөр / Маш өндөр), `color`, `advice`, `factors`, `analysis` (нөлөөллийн задаргаа, зөвлөмж), `model_info` (MAE, R², ±1 Acc).

Талбар дутуу эсвэл буруу төрөлтэй ирвэл `HTTP 400` буцна.

### `GET /info`

Үйлдвэрлэлд байгаа загварын мета мэдээллийг буцаана: `model_name`, `features`, `mae`, `r2`, `acc1`, `acc_exact`.

## Үр дүн

7 регрессийн загварыг 70% / 30% хуваарьтай сургаж туршихад дараах үр дүнг авав:

| Загвар             | Test MAE | R²    | ±1 Acc  |
|--------------------|----------|-------|---------|
| **Random Forest**  | 1.00     | 0.375 | 75.2%   |
| Gradient Boosting  | 1.02     | 0.362 | 74.5%   |
| Decision Tree      | 1.05     | 0.339 | 73.1%   |
| K-Neighbors        | 1.14     | 0.213 | 70.6%   |
| Ridge Regression   | 1.18     | 0.176 | 69.4%   |
| Linear Regression  | 1.18     | 0.176 | 69.4%   |
| SVR                | 1.20     | 0.142 | 68.9%   |

Random Forest хамгийн сайн гүйцэтгэлтэй гарсан нь `model/stress_model.pkl`-д хадгалагдаж, веб аппад ашиглагдаж байна. Шугаман загварууд (Linear, Ridge) болон SVR/KNN нь харьцангуй бага гүйцэтгэлтэй гарсан нь стрессийн түвшин нь шугаман бус, харилцан нөлөөтэй хүчин зүйлсээс хамаарч байгааг харуулна.

## Тайлан (Quarto)

Дэлгэрэнгүй академик тайланг `report.qmd` файлд бичсэн (Mongolian, HTML + PDF). Render хийхдээ:

```bash
source .venv/bin/activate           # yaml / nbformat шаардлагатай
quarto render report.qmd            # HTML + PDF хоёуланг
quarto render report.qmd --to html  # зөвхөн HTML
quarto render report.qmd --to pdf   # зөвхөн PDF (report.pdf дарж бичигдэнэ)
```

PDF render хийхэд TeX (lualatex эсвэл xelatex) болон `polyglossia` багц шаардлагатай. Хэрэв `! LaTeX Error: File 'polyglossia.sty' not found` гэх мэт алдаа гарвал TeX багц дутуу байна — дараах командаар нөхнө:

```bash
quarto install tinytex
tlmgr install polyglossia fontspec koma-script scrlayer-scrpage enumitem fvextra
```

## Бүтэц

```
.
├── app.py                 # Flask веб апп
├── train_model.py         # Загвар сургах script
├── report.qmd             # Quarto тайлан
├── references.bib         # Тайлангийн ишлэлүүд
├── requirements.txt       # Бэхэлсэн хувилбартай багцын хамаарал
├── data/
│   └── student_lifestyle_100k.csv
├── model/
│   └── stress_model.pkl   # Сургасан загвар (train_model.py-ээс үүсдэг)
├── templates/index.html
└── static/{css,js}/
```

## Хязгаарлалт

- **R² = 0.375** нь амьдралын хэв маягийн 9 шинж стрессийн вариацын ~37%-ийг л тайлбарлаж байгааг харуулна. Үлдсэн ~63% нь өгөгдөлд багтаагүй гадаад хүчин зүйлс (гэр бүл, санхүү, эрүүл мэндийн нөхцөл байдал гэх мэт)-ээс хамаарна.
- Загварын таамаглалыг **зөвлөмж** болгон ашиглах ёстой ба эмчилгээний шийдвэрт хэрэглэх ёсгүй.
- `Stress_Level`-ийг 2–10 хооронд хязгаарласан (clip) — энэ нь өгөгдлийн хэмжээстэй нийцтэй боловч таамаглал нь яг 2 эсвэл 10 хүртэл хүрэх нь ховор.
