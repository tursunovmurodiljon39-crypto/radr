# 🚓 Radar ANPR — avtomobil raqamini avtomatik aniqlash va tahlil qilish

Mashina rasmini yuklaysiz, tizim **davlat raqamini o'zi topadi, o'qiydi, tekshiradi**, bazaga saqlaydi va
**Data Mining** usullari (statistika, anomaliya, klasterlash) bilan tahlil qiladi.

## Tizim qanday ishlaydi (4 bosqich)
1. **Aniqlash (detection)** — `anpr/detector.py`. OpenCV: grayscale → bilateral filter → Canny → konturlar →
   to'rtburchak shakl bo'yicha baholash. 3 rejim: `canny`, `adaptive`, `morphology` (auto — hammasini sinaydi).
   Agar `models/plate.pt` (YOLOv8) bo'lsa, u avtomatik ishlatiladi.
2. **Qayta ishlash** — `anpr/preprocess.py`. Kesish, kattalashtirish, CLAHE, Otsu threshold.
3. **OCR** — `anpr/ocr.py`. EasyOCR (agar yuklanmasa, avtomatik Tesseract'ga o'tadi).
4. **Tekshirish** — `anpr/validator.py`. Tozalash, O↔0, I↔1, B↔8, S↔5, Z↔2, G↔6 tuzatish (o'rniga qarab),
   `01 A 123 AA` va `01 123 AAA` formatlarini regex/shablon bilan tekshirish, hududni aniqlash.
   Tizim bir nechta nomzod joyni sinab, eng yaxshi (formati to'g'ri + ishonchi yuqori) natijani tanlaydi.

## Sahifalar
| Sahifa | Nima qiladi |
|---|---|
| 🚘 Tezkor aniqlash | **Bitta rasm yuklang → raqam alohida kesib ko'rsatiladi → pastda katta qilib yoziladi** (hudud, ishonch, qo'lda tuzatish, nusxalash) |
| 🔍 Aniqlash | Bir nechta rasm yuklash, 4 bosqich rasmlari, raqam, hudud, ishonch, tezlik buzilishi, qo'lda tuzatish, bazaga saqlash |
| 🗄️ Ma'lumotlar bazasi | Jadval, filtrlar (raqam, sana, buzilish), o'chirish, CSV eksport, rasmni ko'rish |
| 📊 Analitika | KPI, soat/hudud/tezlik grafiklari, TOP-10 raqam, takroriy qoidabuzarlar, anomaliya (IQR / Z-score), KMeans klasterlash, **demo ma'lumot tugmasi** |
| 🧪 Model baholash | Rasmlar + `filename,plate` CSV → aniqlash darajasi, to'liq mos kelish, belgi aniqligi |

## O'rnatish va ishga tushirish
Python **3.10 – 3.12** tavsiya etiladi.

```bash
cd radar-anpr
python -m venv venv
# Windows:  venv\Scripts\activate        Mac/Linux:  source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Brauzerda `http://localhost:8501` ochiladi.
**Birinchi ishga tushirishda** EasyOCR modellarini yuklaydi (internet kerak, ~100 MB), keyin tezroq ishlaydi.

## Tezkor sinash
1. `Analitika` sahifasiga o'ting → **"200 ta demo ma'lumot yaratish"** (grafiklar to'ladi).
2. `Aniqlash` sahifasiga `data/sample_images/` dagi rasmlarni yuklang.
3. `Model baholash` ga shu rasmlar va `data/sample_images/ground_truth.csv` ni yuklang.
Yangi namuna rasmlar yaratish: `python make_samples.py`.

## Loyiha tuzilmasi
```
app.py              Streamlit sayti
anpr/               detector, preprocess, ocr, validator, pipeline, database, analytics, evaluate
data/               plates.db (avtomatik), uploads/, sample_images/
models/             plate.pt (ixtiyoriy YOLOv8 vazni)
make_samples.py     sintetik test rasmlar generatori
```

## Cheklovlar va kelajakdagi yaxshilashlar
- Klassik OpenCV usuli qiya burchak, qorong'i yoki xira rasmlarda xato qilishi mumkin → **YOLOv8'ni** raqam datasetida
  o'qitib `models/plate.pt` ga qo'ying (kod avtomatik ishlatadi).
- Hozir rasm bo'yicha ishlaydi → keyin **video/real vaqt** (RTSP kamera) qo'shish mumkin.
- Tezlik hozir qo'lda kiritiladi → keyin **radar qurilmasidan** avtomatik olish.
- Hudud kodlari taxminiy diapazonlar bo'yicha; rasmiy ro'yxat bilan solishtirib chiqing.
