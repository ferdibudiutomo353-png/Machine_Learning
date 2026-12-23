"""KosCheck: prediksi risiko telat bayar kos (data simulasi)."""
import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

st.set_page_config(page_title="KosCheck", page_icon="🏠")


@st.cache_resource(show_spinner="Melatih model...")
def muat():
    # 1. Data SIMULASI (bukan data asli)
    rng = np.random.default_rng(42)
    n = 1500
    df = pd.DataFrame({
        "pemasukan": rng.integers(10, 61, n) * 100_000,
        "harga_kos": rng.integers(5, 21, n) * 100_000,
        "pengeluaran_lain": rng.integers(5, 36, n) * 100_000,
        "tabungan": rng.integers(0, 31, n) * 100_000,
        "riwayat_telat": rng.integers(0, 7, n),
        "kerja_sampingan": rng.integers(0, 2, n),
    })
    sisa = df.pemasukan - df.harga_kos - df.pengeluaran_lain
    skor = (-0.8 - 1.4 * sisa / 1_000_000 - 0.7 * df.tabungan / 1_000_000
            + 0.6 * df.riwayat_telat - 0.5 * df.kerja_sampingan)
    df["telat"] = rng.binomial(1, 1 / (1 + np.exp(-skor)))

    # 2. Split data
    X, y = df.drop(columns="telat"), df["telat"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # 3. Latih dan bandingkan
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression()),
        "SVM RBF": make_pipeline(StandardScaler(), SVC(probability=True, class_weight="balanced", random_state=42)),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42),
    }
    hasil = []
    for nama, m in models.items():
        p = m.fit(X_train, y_train).predict(X_test)
        hasil.append({"model": nama, "akurasi": accuracy_score(y_test, p), "precision": precision_score(y_test, p),
                      "recall": recall_score(y_test, p), "f1": f1_score(y_test, p)})
    hasil = pd.DataFrame(hasil).round(3)
    terbaik = hasil.sort_values(["recall", "f1"], ascending=False).iloc[0]["model"]
    model = models[terbaik]
    return model, {"terbaik": terbaik, "hasil": hasil, "cm": confusion_matrix(y_test, model.predict(X_test))}


model, d = muat()

st.title("🏠 KosCheck")
st.caption("Prediksi risiko telat bayar kos. Model dilatih dengan data simulasi.")
tab1, tab2 = st.tabs(["Prediksi", "Evaluasi Model"])

with tab1:
    pemasukan = st.number_input("Pemasukan per bulan (Rp)", 1_000_000, 6_000_000, 2_500_000, 100_000)
    harga = st.number_input("Harga kos per bulan (Rp)", 500_000, 2_000_000, 900_000, 100_000)
    lain = st.number_input("Pengeluaran lain per bulan (Rp)", 500_000, 3_500_000, 1_200_000, 100_000)
    tabungan = st.number_input("Tabungan (Rp)", 0, 3_000_000, 300_000, 100_000)
    riwayat = st.slider("Jumlah telat bayar dalam 6 bulan terakhir", 0, 6, 1)
    kerja = st.radio("Punya kerja sampingan?", ["Tidak", "Ya"], horizontal=True)

    if st.button("Prediksi", type="primary"):
        x = pd.DataFrame([{"pemasukan": pemasukan, "harga_kos": harga, "pengeluaran_lain": lain,
                           "tabungan": tabungan, "riwayat_telat": riwayat,
                           "kerja_sampingan": int(kerja == "Ya")}])
        p = model.predict_proba(x)[0, 1]
        st.metric("Peluang telat bayar", f"{p:.0%}")
        if p >= 0.6:
            st.error("Risiko TINGGI")
        elif p >= 0.3:
            st.warning("Risiko SEDANG")
        else:
            st.success("Risiko RENDAH")
        st.write(f"Sisa uang per bulan: Rp{pemasukan - harga - lain:,.0f}".replace(",", "."))

with tab2:
    st.subheader("Perbandingan model")
    st.write(f"Model dipakai: **{d['terbaik']}** (recall tertinggi)")
    st.dataframe(pd.DataFrame(d["hasil"]), hide_index=True)
    st.subheader("Confusion matrix")
    st.table(pd.DataFrame(d["cm"], index=["Asli: tepat", "Asli: telat"],
                          columns=["Prediksi: tepat", "Prediksi: telat"]))
