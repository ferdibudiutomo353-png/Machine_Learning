import json
import os

import joblib
import pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))


def add_features(d):
    d = d.copy()
    d["sisa_uang"] = d.pemasukan - d.harga_kos - d.pengeluaran_lain
    d["rasio_kos"] = d.harga_kos / d.pemasukan
    return d


def cari(*nama):
    """File boleh di folder data/ atau sejajar dengan app.py."""
    for n in nama:
        if os.path.exists(os.path.join(BASE, n)):
            return os.path.join(BASE, n)
    return os.path.join(BASE, nama[0])


@st.cache_resource(show_spinner="Memuat model...")
def muat_model():
    try:
        return joblib.load(cari("model_kos.pkl"))
    except Exception:  # pkl hilang atau versi tidak cocok: latih ulang
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        from sklearn.linear_model import LogisticRegression
        df = pd.read_csv(cari("data/kos.csv", "kos.csv"))
        pipe = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced"))])
        return pipe.fit(add_features(df.drop(columns="telat")), df.telat)


def rp(v):
    return f"Rp{v:,.0f}".replace(",", ".")


st.set_page_config(page_title="KosCheck", page_icon="🏠")
st.markdown("""<style>
.hero{background:linear-gradient(135deg,#0ea5e9,#6366f1);border-radius:20px;padding:24px 28px;margin-bottom:16px;color:#fff}
.res{border-radius:16px;padding:20px;color:#fff;margin:12px 0}
.res .p{font-size:2.4rem;font-weight:800}
.bar{height:10px;background:#ffffff40;border-radius:8px;overflow:hidden}
.bar div{height:100%;background:#fff}
</style>
<div class="hero"><h2 style="margin:0;color:#fff">🏠 KosCheck</h2>Deteksi dini risiko telat bayar kos.</div>""",
            unsafe_allow_html=True)

PRESET = {"Aman": (4000, 800, 1200, 1500, 0, True), "Pas-pasan": (2500, 900, 1200, 300, 1, False),
          "Rawan": (1500, 900, 1000, 0, 4, False)}  # ribuan rupiah
KUNCI = ["pemasukan", "harga", "lain", "tabungan", "riwayat", "kerja"]
for k, v in zip(KUNCI, PRESET["Pas-pasan"]):
    st.session_state.setdefault(k, v)


def terapkan(nama):
    for k, v in zip(KUNCI, PRESET[nama]):
        st.session_state[k] = v


tab1, tab2, tab3 = st.tabs(["🔍 Cek Risiko", "📖 Panduan", "📊 Tentang Model"])
with tab1:
    for c, nama in zip(st.columns(3), PRESET):
        c.button(nama, on_click=terapkan, args=(nama,), use_container_width=True)
    st.caption("Nominal dalam ribuan rupiah.")
    pemasukan = st.slider("Pemasukan per bulan", 1000, 6000, step=100, key="pemasukan")
    harga = st.slider("Harga kos per bulan", 500, 2000, step=100, key="harga")
    lain = st.slider("Pengeluaran lain", 500, 3500, step=100, key="lain")
    tabungan = st.slider("Tabungan", 0, 3000, step=100, key="tabungan")
    riwayat = st.slider("Telat bayar 6 bulan terakhir (kali)", 0, 6, key="riwayat")
    kerja = st.toggle("Punya kerja sampingan", key="kerja")
    x = pd.DataFrame([{"pemasukan": pemasukan * 1000, "harga_kos": harga * 1000, "pengeluaran_lain": lain * 1000,
                       "tabungan": tabungan * 1000, "riwayat_telat": riwayat, "kerja_sampingan": int(kerja)}])
    p = float(muat_model().predict_proba(add_features(x))[0, 1])
    if p >= 0.5:
        warna, judul, aksi = "#be123c", "🚨 Risiko tinggi", "Sisihkan uang kos sekarang."
    elif p >= 0.25:
        warna, judul, aksi = "#b45309", "⚠️ Perlu waspada", "Kurangi pengeluaran bulan ini."
    else:
        warna, judul, aksi = "#059669", "✅ Aman", "Pertahankan pola keuanganmu."
    st.markdown(f'<div class="res" style="background:{warna}"><h3 style="color:#fff">{judul}</h3>'
                f'<div class="p">{p:.1%}</div>peluang telat bayar · {aksi}'
                f'<div class="bar"><div style="width:{p*100:.0f}%"></div></div></div>', unsafe_allow_html=True)
    st.write(f"Sisa uang per bulan: **{rp((pemasukan - harga - lain) * 1000)}**")
    st.caption("Model dilatih pada data simulasi. Hanya untuk pembelajaran.")
with tab2:
    st.markdown("""
| Masukan | Arti |
|---|---|
| Pemasukan | Uang masuk per bulan |
| Harga kos | Biaya sewa per bulan |
| Pengeluaran lain | Makan, transportasi, kuota, dan lainnya |
| Tabungan | Dana cadangan |
| Riwayat telat | Berapa kali telat dalam 6 bulan |
| Kerja sampingan | Sumber pemasukan tambahan |
""")
with tab3:
    st.caption("Model dipilih dari recall tertinggi, lalu F1.")
    with open(cari("metrik.json")) as f:
        m = json.load(f)
    st.write(f"🏆 Model terbaik: **{m['terbaik']}**")
    st.dataframe(pd.DataFrame(m["metrik"]).T.drop(columns="param").astype(float).round(3))
