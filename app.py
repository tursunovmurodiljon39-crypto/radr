"""Radar ANPR - Streamlit web app (recognition + database + analytics + evaluation)."""
from __future__ import annotations

import hashlib
from datetime import date, datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import analytics as an
import database as db
import detector
import evaluate as ev
from ocr import OCREngine
from pipeline import bgr_to_rgb, decode_image, recognize
from validator import parse_plate

st.set_page_config(page_title="Radar ANPR", page_icon="🚓", layout="wide")
db.init_db()
db.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.plate {display:inline-block; background:#fff; color:#111; border:4px solid #111; border-radius:12px;
        padding:6px 26px 6px 12px; font-family:'Courier New',monospace; font-size:2.6rem;
        font-weight:800; letter-spacing:4px; box-shadow:0 2px 10px rgba(0,0,0,.25);}
.plate .uz {background:#1e46a0; color:#fff; font-size:1rem; padding:14px 8px; margin-right:14px;
            border-radius:6px; letter-spacing:0; vertical-align:middle; display:inline-block;}
.bigplate {text-align:center; margin:18px 0 6px;}
.bigplate .plate {font-size:clamp(2.6rem, 9vw, 6.5rem); padding:10px 44px 10px 20px; border-width:6px; border-radius:20px;}
.bigplate .plate .uz {font-size:clamp(1rem, 2.6vw, 1.8rem); padding:26px 14px; margin-right:26px;}
.badge {display:inline-block; padding:4px 12px; border-radius:999px; font-weight:600; font-size:.85rem;}
.ok {background:#dcfce7; color:#166534;} .bad {background:#fee2e2; color:#991b1b;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="OCR model yuklanmoqda (birinchi marta biroz kutish kerak)...")
def get_ocr() -> OCREngine:
    return OCREngine(prefer="easyocr")


@st.cache_data(show_spinner=False, max_entries=64)
def run_pipeline(data: bytes, mode: str, _ocr: OCREngine):
    """Cached so button clicks do not trigger recognition again."""
    return recognize(decode_image(data), _ocr, mode)


def fig_style(w=5.5, h=3.2):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def show(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ------------------------------------------------------------------ sidebar
ocr = get_ocr()
st.sidebar.title("🚓 Radar ANPR")
page = st.sidebar.radio("Bo'lim", ["🚘 Tezkor aniqlash", "🔍 Aniqlash", "🗄️ Ma'lumotlar bazasi",
                                   "📊 Analitika", "🧪 Model baholash"], label_visibility="collapsed")
st.sidebar.divider()
if ocr.ready:
    st.sidebar.success(f"OCR: {ocr.backend}")
else:
    st.sidebar.error("OCR ishlamayapti")
    st.sidebar.caption(ocr.error)
st.sidebar.caption("YOLO: " + ("yoqilgan ✅" if detector.YOLO_WEIGHTS.exists() else "o'chiq (models/plate.pt yo'q)"))



# ------------------------------------------------------------------ page 0 (quick)
def page_quick():
    st.title("🚘 Tezkor aniqlash")
    st.caption("Mashina rasmini yuklang: tizim mashinadagi davlat raqamini topadi, "
               "uni alohida ko'rsatadi va pastda katta qilib yozib beradi.")
    f = st.file_uploader("📷 Mashina rasmini yuklang (jpg, jpeg, png)", type=["jpg", "jpeg", "png"],
                         key="quick_file")
    mode = st.selectbox("Aniqlash rejimi", detector.MODES, key="quick_mode",
                        help="Raqam topilmasa 'adaptive' yoki 'morphology' ni sinab ko'ring")
    if not f:
        st.info("👆 Rasm yuklang. Sinash uchun loyiha ichidagi `sample_*.jpg` rasmlardan foydalaning.")
        return

    data = f.getvalue()
    img = decode_image(data)
    if img is None:
        st.error("Rasm o'qilmadi (fayl buzilgan bo'lishi mumkin).")
        return
    with st.spinner("Mashina va raqam tahlil qilinmoqda..."):
        res = run_pipeline(data, mode, ocr)

    c1, c2 = st.columns(2)
    c1.image(bgr_to_rgb(res.annotated if res.annotated is not None else img),
             caption="Yuklangan rasm (raqam joyi belgilangan)", use_container_width=True)
    if res.crop is not None and res.crop.size:
        c2.image(bgr_to_rgb(res.crop), caption="Ajratib olingan davlat raqami", use_container_width=True)
    else:
        c2.warning("Raqam joyi topilmadi.")

    if not res.found:
        st.error(res.message)
        return

    key = hashlib.md5(data).hexdigest()[:10] + mode
    fixed = st.text_input("✏️ Noto'g'ri o'qilgan bo'lsa, tuzating", value=res.plate.formatted,
                          key=f"quick_fix_{key}")
    plate = parse_plate(fixed) if fixed != res.plate.formatted else res.plate

    st.markdown("### Davlat raqami")
    st.markdown(f'<div class="bigplate"><div class="plate"><span class="uz">UZ</span>{plate.formatted}</div></div>',
                unsafe_allow_html=True)
    ok = plate.valid
    badge_cls = "ok" if ok else "bad"
    badge_txt = "✔ Format to'g'ri" if ok else "✖ Format noto'g'ri"
    st.markdown(f'<div style="text-align:center"><span class="badge {badge_cls}">{badge_txt}</span></div>',
                unsafe_allow_html=True)
    if not ok:
        st.caption(res.message)
    m1, m2, m3 = st.columns(3)
    m1.metric("Hudud", plate.region)
    m2.metric("OCR ishonchi", f"{res.confidence * 100:.0f}%")
    m3.metric("Usul", res.method)
    st.code(plate.formatted, language=None)   # one-click copy button


# ------------------------------------------------------------------ page 1
def page_recognize():
    st.title("🔍 Avtomobil raqamini aniqlash")
    st.caption("Mashina rasmini yuklang, tizim raqamni o'zi topadi, o'qiydi va tekshiradi.")

    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    location = c1.text_input("📍 Joylashuv", placeholder="Masalan: Amir Temur ko'chasi")
    speed = c2.number_input("🚗 Tezlik (km/soat)", 0.0, 400.0, 0.0, 1.0, help="0 = o'lchanmagan")
    limit = c3.number_input("⛔ Tezlik chegarasi", 10.0, 200.0, 60.0, 5.0)
    mode = c4.selectbox("Aniqlash rejimi", detector.MODES,
                        help="Raqam topilmasa 'adaptive' yoki 'morphology' ni sinab ko'ring")
    auto_save = st.toggle("Natijani avtomatik bazaga saqlash", value=False)

    files = st.file_uploader("Rasmlarni yuklang (jpg, jpeg, png)", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True)
    if not files:
        st.info("👆 Rasm yuklang. Sinash uchun `data/sample_images/` papkasidagi rasmlardan foydalaning.")
        return

    saved = st.session_state.setdefault("saved_keys", set())
    for f in files:
        data = f.getvalue()
        key = hashlib.md5(data).hexdigest()[:10] + mode
        st.divider()
        st.subheader(f"📄 {f.name}")
        with st.spinner("Tahlil qilinmoqda..."):
            res = run_pipeline(data, mode, ocr)

        if res.annotated is None:
            st.error(res.message)
            continue

        img = decode_image(data)
        cols = st.columns(4)
        cols[0].image(bgr_to_rgb(img), caption="Asl rasm", use_container_width=True)
        cols[1].image(bgr_to_rgb(res.annotated), caption="Topilgan raqam", use_container_width=True)
        cols[2].image(bgr_to_rgb(res.crop), caption="Kesilgan raqam", use_container_width=True)
        if res.processed is not None:
            cols[3].image(res.processed, caption="Qayta ishlangan (OCR uchun)", use_container_width=True)

        if not res.found:
            st.warning(res.message)
            continue

        left, right = st.columns([2, 1])
        with left:
            st.markdown(f'<div class="plate"><span class="uz">UZ</span>{res.plate.formatted}</div>',
                        unsafe_allow_html=True)
            ok = res.plate.valid
            badge_cls = "ok" if ok else "bad"
            badge_txt = "✔ Format to'g'ri" if ok else "✖ Format noto'g'ri"
            st.markdown(f'<span class="badge {badge_cls}">{badge_txt}</span>', unsafe_allow_html=True)
            if not ok:
                st.caption(res.message)
        with right:
            st.metric("Hudud", res.plate.region)
            st.metric("OCR ishonchi", f"{res.confidence * 100:.0f}%")
            st.caption(f"Usul: {res.method} · tuzatilgan belgilar: {res.plate.fixes}")

        # allow manual correction before saving
        fixed = st.text_input("✏️ Kerak bo'lsa raqamni tuzating", value=res.plate.formatted, key=f"t_{key}")
        final = parse_plate(fixed) if fixed != res.plate.formatted else res.plate
        sp = float(speed) if speed > 0 else None
        if sp is not None:
            if sp > limit:
                st.error(f"🚨 Tezlik buzilishi: {sp:.0f} km/s (chegara {limit:.0f})")
            else:
                st.success(f"Tezlik normal: {sp:.0f} km/s")

        def save():
            suffix = Path(f.name).suffix or ".jpg"
            path = db.UPLOAD_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{final.cleaned}{suffix}"
            path.write_bytes(data)
            db.insert(final.formatted, final.region, f"{datetime.now():%Y-%m-%d %H:%M:%S}",
                      location, sp, float(limit) if sp is not None else None,
                      float(res.confidence), str(path.relative_to(db.BASE_DIR)))

        if auto_save and key not in saved:
            save(); saved.add(key)
            st.toast(f"Saqlandi: {final.formatted}", icon="✅")
        if st.button("💾 Bazaga saqlash", key=f"s_{key}"):
            save(); saved.add(key)
            st.success("Saqlandi ✅")

        with st.expander("🛠 Texnik ma'lumot (barcha nomzodlar)"):
            for cand, txt in res.tried:
                st.write(f"`{cand.method}` box={cand.box} score={cand.score:.2f} → **{txt or '—'}**")


# ------------------------------------------------------------------ page 2
def page_database():
    st.title("🗄️ Ma'lumotlar bazasi")
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    plate = c1.text_input("Raqam bo'yicha qidirish")
    d_from = c2.date_input("Dan", value=None)
    d_to = c3.date_input("Gacha", value=None)
    only_v = c4.checkbox("Faqat buzilishlar")
    df = db.fetch(plate, d_from.isoformat() if d_from else None,
                  d_to.isoformat() if d_to else None, only_v)
    if df.empty:
        st.info("Ma'lumot yo'q. 'Aniqlash' bo'limida saqlang yoki 'Analitika'da demo ma'lumot yarating.")
        return
    view = df.copy()
    view["violation"] = view["violation"].map({1: "Ha", 0: "Yo'q"})
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.caption(f"Jami: {len(df)} ta yozuv")

    a, b, c = st.columns(3)
    a.download_button("⬇️ CSV yuklab olish", df.to_csv(index=False).encode("utf-8-sig"),
                      "plates.csv", "text/csv")
    rid = b.number_input("O'chiriladigan ID", min_value=0, step=1, value=0)
    if b.button("🗑️ Yozuvni o'chirish") and rid > 0:
        db.delete(int(rid)); st.rerun()
    with c:
        if st.checkbox("Hammasini o'chirishni tasdiqlayman") and st.button("⚠️ Bazani tozalash"):
            db.clear_all(); st.rerun()

    with st.expander("🖼 Yozuv rasmini ko'rish"):
        withimg = df[df["image_path"].fillna("") != ""]
        if withimg.empty:
            st.caption("Rasmli yozuv yo'q.")
        else:
            pick = st.selectbox("Yozuv", withimg["id"].tolist(),
                                format_func=lambda i: f"#{i} · {withimg.loc[withimg.id == i, 'plate'].iloc[0]}")
            p = db.BASE_DIR / withimg.loc[withimg.id == pick, "image_path"].iloc[0]
            if p.exists():
                st.image(str(p), use_container_width=True)
            else:
                st.caption("Rasm fayli topilmadi.")


# ------------------------------------------------------------------ page 3
def page_analytics():
    st.title("📊 Analitika (Data Mining)")
    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("🎲 200 ta demo ma'lumot yaratish"):
        db.insert_many(an.generate_demo(200)); st.rerun()
    if b2.button("🧹 Bazani tozalash"):
        db.clear_all(); st.rerun()

    df = db.fetch()
    if df.empty:
        st.info("Baza bo'sh. Yuqoridagi tugma bilan demo ma'lumot yarating.")
        return
    d = an.prepare(df)

    k = an.kpis(df)
    m = st.columns(4)
    m[0].metric("Jami mashinalar", k["total"])
    m[1].metric("Noyob raqamlar", k["unique"])
    m[2].metric("Tezlik buzilishlari", k["violations"])
    m[3].metric("O'rtacha tezlik", f"{k['avg_speed']:.1f} km/s")

    r1 = st.columns(2)
    with r1[0]:
        st.subheader("Soatlar bo'yicha mashinalar")
        hrs = d.groupby("hour").size().reindex(range(24), fill_value=0)
        fig, ax = fig_style(); ax.bar(hrs.index, hrs.values, color="#2563eb")
        ax.set_xlabel("Soat"); ax.set_ylabel("Mashinalar soni"); ax.set_xticks(range(0, 24, 2))
        show(fig)
    with r1[1]:
        st.subheader("Hududlar bo'yicha")
        reg = d.groupby("region").size().sort_values()
        fig, ax = fig_style(); ax.barh(reg.index, reg.values, color="#0ea5e9")
        ax.set_xlabel("Mashinalar soni"); show(fig)

    r2 = st.columns(3)
    with r2[0]:
        st.subheader("Tezlik taqsimoti")
        sp = d["speed"].dropna()
        fig, ax = fig_style(4.5, 3.2); ax.hist(sp, bins=20, color="#8b5cf6", edgecolor="white")
        ax.set_xlabel("km/soat"); ax.set_ylabel("Soni"); show(fig)
    with r2[1]:
        st.subheader("Buzilish / normal")
        v = int(d["violation"].sum()); n = len(d) - v
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        ax.pie([n, v], labels=["Normal", "Buzilish"], autopct="%1.0f%%",
               colors=["#22c55e", "#ef4444"], startangle=90)
        show(fig)
    with r2[2]:
        st.subheader("Eng ko'p uchragan 10 raqam")
        tp = an.top_plates(d).iloc[::-1]
        fig, ax = fig_style(4.5, 3.2); ax.barh(tp["plate"], tp["count"], color="#f59e0b")
        ax.set_xlabel("Soni"); show(fig)

    st.subheader("🔁 Takroriy qoidabuzarlar")
    ro = an.repeat_offenders(d)
    if ro.empty:
        st.caption("Takroriy qoidabuzarlar yo'q.")
    else:
        st.dataframe(ro.round(1), use_container_width=True, hide_index=True)

    st.subheader("⚠️ Anomaliya (g'ayrioddiy tezliklar)")
    method = st.radio("Usul", ["iqr", "zscore"], horizontal=True,
                      format_func=lambda x: "IQR" if x == "iqr" else "Z-score (|z| > 3)")
    out = an.speed_outliers(d, method)
    if out.empty:
        st.caption("G'ayrioddiy tezlik topilmadi (yoki ma'lumot kam).")
    else:
        st.dataframe(out[["id", "plate", "datetime", "location", "speed", "speed_limit"]],
                     use_container_width=True, hide_index=True)

    st.subheader("🧩 Klasterlash (KMeans): tezlik va soat bo'yicha")
    kc = st.slider("Klasterlar soni", 2, 6, 3)
    cd, summary = an.cluster_vehicles(d, kc)
    if cd is None:
        st.caption("Klasterlash uchun kamida 10 ta tezlikli yozuv kerak.")
    else:
        cc = st.columns([3, 2])
        with cc[0]:
            fig, ax = fig_style(6, 3.6)
            jitter = np.random.default_rng(0).uniform(-0.3, 0.3, len(cd))   # spread equal hours
            sc = ax.scatter(cd["hour"] + jitter, cd["speed"], c=cd["cluster"],
                            cmap="viridis", alpha=.8, s=28)
            ax.set_xlabel("Soat"); ax.set_ylabel("Tezlik (km/s)")
            ax.legend(*sc.legend_elements(), title="Klaster"); show(fig)
        with cc[1]:
            st.dataframe(summary, use_container_width=True, hide_index=True)
            st.caption("KMeans mashinalarni tezlik va kun vaqti bo'yicha o'xshash guruhlarga bo'ladi. "
                       "Yuqori tezlik va ko'p buzilishli klaster xavfli guruh hisoblanadi.")


# ------------------------------------------------------------------ page 4
def page_evaluate():
    st.title("🧪 Model baholash")
    st.caption("Rasmlar va to'g'ri javoblar (CSV: `filename`, `plate`) yuklang. "
               "Tizim aniqlik ko'rsatkichlarini hisoblaydi.")
    imgs = st.file_uploader("Rasmlar", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="ev_i")
    csv = st.file_uploader("Ground-truth CSV", type=["csv"], key="ev_c")
    mode = st.selectbox("Aniqlash rejimi", detector.MODES, key="ev_m")
    if not (imgs and csv):
        st.info("Rasm va CSV yuklang. Namuna: `data/sample_images/ground_truth.csv`.")
        return
    try:
        gt = pd.read_csv(csv)
        gt.columns = [c.strip().lower() for c in gt.columns]
        truth = dict(zip(gt["filename"].astype(str), gt["plate"].astype(str)))
    except Exception as e:
        st.error(f"CSV o'qilmadi: {e}"); return

    if not st.button("▶️ Baholashni boshlash"):
        return
    rows, bar = [], st.progress(0.0)
    for i, f in enumerate(imgs):
        if f.name in truth:
            res = run_pipeline(f.getvalue(), mode, ocr)
            rows.append({"filename": f.name, "truth": truth[f.name],
                         "pred": res.plate.formatted if res.found else "", "detected": res.found})
        bar.progress((i + 1) / len(imgs))
    if not rows:
        st.warning("CSV dagi fayl nomlari yuklangan rasmlarga mos kelmadi."); return
    metrics, table = ev.summarize(rows)
    m = st.columns(4)
    m[0].metric("Rasmlar", metrics["images"])
    m[1].metric("Aniqlash darajasi", f"{metrics['detection_rate'] * 100:.0f}%")
    m[2].metric("To'liq mos kelish", f"{metrics['exact_match'] * 100:.0f}%")
    m[3].metric("Belgi aniqligi", f"{metrics['char_accuracy'] * 100:.0f}%")
    show_t = table[["filename", "truth", "pred", "correct", "char_acc"]].copy()
    show_t["char_acc"] = (show_t["char_acc"] * 100).round(0)
    st.dataframe(show_t, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Natijalarni CSV", show_t.to_csv(index=False).encode("utf-8-sig"),
                       "evaluation.csv", "text/csv")


{"🚘 Tezkor aniqlash": page_quick, "🔍 Aniqlash": page_recognize, "🗄️ Ma'lumotlar bazasi": page_database,
 "📊 Analitika": page_analytics, "🧪 Model baholash": page_evaluate}[page]()
