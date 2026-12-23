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


st.set_page_config(page_title="KosCheck", page_icon="🏠", layout="wide")
st.markdown("""<style>
.hero{background:linear-gradient(135deg,#0ea5e9,#6366f1);border-radius:20px;padding:24px 28px;margin-bottom:16px;color:#fff}
.res{border-radius:16px;padding:20px;color:#fff;margin:12px 0}
.res .p{font-size:2.4rem;font-weight:800}
.bar{height:10px;background:#ffffff40;border-radius:8px;overflow:hidden}
.bar div{height:100%;background:#fff}
.hero{animation:naik .7s ease both}
@keyframes naik{from{opacity:0;transform:translateY(24px)}to{opacity:1;transform:none}}
@property --v{syntax:"<number>";initial-value:0;inherits:true}
.ring{width:190px;height:190px;border-radius:50%;margin:8px auto;display:grid;place-items:center;
 background:conic-gradient(#fff calc(var(--v)*1%),#ffffff33 0)}
.ring div{width:150px;height:150px;border-radius:50%;display:grid;place-items:center;font-size:2.3rem;font-weight:800}
.ring div::after{counter-reset:n var(--i);content:counter(n) "%";--i:calc(var(--v) - .5)}
.ikon{font-size:3rem;display:inline-block;animation:goyang 1.2s ease-in-out infinite}
@keyframes goyang{0%,100%{transform:translateY(0) scale(1)}50%{transform:translateY(-8px) scale(1.1)}}
.poin{padding:10px 14px;border-radius:12px;margin:6px 0;background:#80808026;animation:naik .6s ease both}
@media (prefers-reduced-motion:reduce){*{animation-duration:.01s!important;animation-iteration-count:1!important}}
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
    kiri, kanan = st.columns(2, gap="large")
    with kiri:
        for c, nama in zip(st.columns(3), PRESET):
            c.button(nama, on_click=terapkan, args=(nama,), use_container_width=True)
        st.caption("Nominal dalam ribuan rupiah.")
        pemasukan = st.slider("Pemasukan per bulan", 1000, 6000, step=100, key="pemasukan")
        harga = st.slider("Harga kos per bulan", 500, 2000, step=100, key="harga")
        lain = st.slider("Pengeluaran lain", 500, 3500, step=100, key="lain")
        tabungan = st.slider("Tabungan", 0, 3000, step=100, key="tabungan")
        riwayat = st.slider("Telat bayar 6 bulan terakhir (kali)", 0, 6, key="riwayat")
        kerja = st.toggle("Punya kerja sampingan", key="kerja")
    with kanan:
        x = pd.DataFrame([{"pemasukan": pemasukan * 1000, "harga_kos": harga * 1000, "pengeluaran_lain": lain * 1000,
                           "tabungan": tabungan * 1000, "riwayat_telat": riwayat, "kerja_sampingan": int(kerja)}])
        p = float(muat_model().predict_proba(add_features(x))[0, 1])
        if p >= 0.5:
            warna, ikon, judul, aksi = "#be123c", "🚨", "Risiko tinggi", "Sisihkan uang kos sekarang."
        elif p >= 0.25:
            warna, ikon, judul, aksi = "#b45309", "⚠️", "Perlu waspada", "Kurangi pengeluaran bulan ini."
        else:
            warna, ikon, judul, aksi = "#059669", "✅", "Aman", "Pertahankan pola keuanganmu."
        n = round(p * 100)
        # nama animasi ikut nilai, supaya meteran bergerak lagi setiap hasil berubah
        st.markdown(f'<style>@keyframes isi{n}{{from{{--v:0}}to{{--v:{n}}}}}</style>'
                    f'<div class="res" style="background:{warna};text-align:center;animation:naik .5s ease both">'
                    f'<div class="ikon">{ikon}</div><h3 style="color:#fff">{judul}</h3>'
                    f'<div class="ring" style="--v:{n};animation:isi{n} 1.4s ease-out"><div style="background:{warna}"></div></div>'
                    f'peluang telat bayar · {aksi}</div>', unsafe_allow_html=True)
        sisa = pemasukan - harga - lain
        poin = [("💚" if sisa > 0 else "💔") + (" Sisa uang masih ada" if sisa > 0 else " Tidak ada sisa uang"),
                ("💚 Tabungan cukup untuk 1 bulan kos" if tabungan >= harga else "💔 Tabungan kurang dari 1 bulan kos"),
                ("💚 Tidak pernah telat" if riwayat == 0 else f"💔 Pernah telat {riwayat} kali"),
                ("💚 Ada kerja sampingan" if kerja else "💔 Belum ada kerja sampingan")]
        st.markdown("**Kondisi yang perlu diperhatikan**")
        for i, t in enumerate(poin):
            st.markdown(f'<div class="poin" style="animation-delay:{i*.25}s">{t}</div>', unsafe_allow_html=True)
        st.write(f"Sisa uang per bulan: **{rp((pemasukan - harga - lain) * 1000)}**")
        st.caption("Model dilatih pada data simulasi. Hanya untuk pembelajaran.")
        st.markdown("**Bagan keuangan per bulan (ribuan rupiah)**")
        st.bar_chart(pd.DataFrame({"Jumlah": [pemasukan, harga, lain, max(sisa, 0)]},
                                  index=["1. Pemasukan", "2. Harga kos", "3. Pengeluaran lain", "4. Sisa"]), height=250)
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
    tabel = pd.DataFrame(m["metrik"]).T.drop(columns="param").astype(float).round(3)
    st.dataframe(tabel)
    st.markdown("**Bagan perbandingan model**")
    st.bar_chart(tabel[["akurasi", "precision", "recall", "f1"]], stack=False)
