import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

TINGGI_TOREN = 100
BASE = os.path.dirname(os.path.abspath(__file__))
FITUR = ['jarak_cm', 'tekanan_kpa', 'suhu_c', 'status_pompa', 'laju_cm_menit', 'fluktuasi_cm']


def add_features(d):
    d = d.copy()
    d['level_ultra_cm'] = TINGGI_TOREN - d['jarak_cm']
    d['level_tekan_cm'] = d['tekanan_kpa'] / 0.0981
    d['selisih_sensor_cm'] = (d['level_ultra_cm'] - d['level_tekan_cm']).abs()
    return d


@st.cache_resource(show_spinner='Memuat model...')
def muat_model():
    """Muat model_toren.pkl. Jika berkas hilang atau versi scikit-learn tidak cocok,
    latih ulang model yang sama dari data/air_toren.csv agar aplikasi tetap jalan."""
    try:
        return joblib.load(os.path.join(BASE, 'model_toren.pkl')), 'pkl'
    except Exception:
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        df = pd.read_csv(os.path.join(BASE, 'data', 'air_toren.csv'))
        df.loc[(df['jarak_cm'] == 0) | (df['jarak_cm'] >= 400), 'jarak_cm'] = np.nan
        df['tekanan_kpa'] = df['tekanan_kpa'].replace(0, np.nan)
        pipe = Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler()),
                         ('clf', SVC(C=5, gamma='scale', probability=True,
                                     class_weight='balanced', random_state=42))])
        pipe.fit(add_features(df[FITUR]), df['penuh'])
        return pipe, 'latih-ulang'


@st.cache_data
def muat_metrik():
    try:
        with open(os.path.join(BASE, 'metrik.json'), encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


st.set_page_config(page_title='TorenCheck', page_icon='💧', layout='centered')

st.markdown("""
<style>
.block-container{padding-top:2rem;max-width:880px}
.hero{background:linear-gradient(135deg,#0ea5e9 0%,#6366f1 100%);border-radius:20px;padding:26px 30px;margin-bottom:18px;color:#fff;box-shadow:0 10px 30px rgba(14,165,233,.25)}
.hero h1{margin:0;font-size:2.1rem;color:#fff;padding:0}
.hero p{margin:6px 0 0;opacity:.92;font-size:1rem}
.card{background:#131c31;border:1px solid #243049;border-radius:16px;padding:18px 20px;color:#e6edf7}
.tank-wrap{display:flex;flex-direction:column;align-items:center;gap:8px}
.tank{position:relative;width:150px;height:250px;border:3px solid #64748b;border-radius:14px 14px 22px 22px;background:#0f172a;overflow:hidden}
.water{position:absolute;left:0;right:0;bottom:0;transition:height .6s ease;background:linear-gradient(180deg,#38bdf8,#0369a1)}
.water.penuh{background:linear-gradient(180deg,#fb7185,#be123c)}
.water.waspada{background:linear-gradient(180deg,#fbbf24,#b45309)}
.mark{position:absolute;left:0;right:0;border-top:2px dashed #f8fafc88}
.mark span{position:absolute;right:4px;top:-17px;font-size:.68rem;color:#cbd5e1}
.lvl{font-size:1.6rem;font-weight:700;color:#fff}
.sub{color:#94a3b8;font-size:.85rem}
.res{border-radius:16px;padding:20px 22px;color:#fff;margin-bottom:12px}
.res.ok{background:linear-gradient(135deg,#059669,#10b981)}
.res.warn{background:linear-gradient(135deg,#d97706,#f59e0b)}
.res.bad{background:linear-gradient(135deg,#be123c,#f43f5e)}
.res h2{margin:0;font-size:1.5rem;color:#fff;padding:0}
.res .p{font-size:2.4rem;font-weight:800;line-height:1.1;margin-top:6px}
.res .t{opacity:.95;font-size:.92rem}
.bar{height:10px;background:#ffffff40;border-radius:8px;margin-top:10px;overflow:hidden}
.bar>div{height:100%;background:#fff;border-radius:8px}
.chip{display:inline-block;background:#1e293b;border:1px solid #334155;border-radius:999px;padding:3px 12px;margin:2px 4px 2px 0;font-size:.82rem;color:#cbd5e1}
table.m{width:100%;border-collapse:collapse;font-size:.9rem}
table.m th{background:#1e293b;color:#e2e8f0;padding:8px;border:1px solid #243049;text-align:center}
table.m td{padding:8px;border:1px solid #243049;text-align:center;color:#e6edf7}
table.m tr.best td{background:#0c4a6e55;font-weight:700}
</style>
<div class="hero"><h1>💧 TorenCheck</h1>
<p>Deteksi toren air penuh dari gabungan sensor ultrasonik, tekanan, dan status pompa.</p></div>
""", unsafe_allow_html=True)

model, sumber_model = muat_model()
metrik = muat_metrik()

PRESET = {
    'Hampir kosong': dict(jarak=88.0, tekanan=1.3, suhu=28.0, pompa=True, laju=1.2, fluk=1.8),
    'Setengah': dict(jarak=50.0, tekanan=4.9, suhu=28.0, pompa=False, laju=-0.4, fluk=0.7),
    'Hampir penuh': dict(jarak=9.0, tekanan=8.9, suhu=28.0, pompa=True, laju=1.0, fluk=1.8),
    'Penuh': dict(jarak=5.0, tekanan=9.3, suhu=28.0, pompa=False, laju=-0.3, fluk=0.8),
}
DEFAULT = dict(jarak=40.0, tekanan=6.0, suhu=28.0, pompa=False, laju=0.0, fluk=1.0)
for k, v in DEFAULT.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault('gagal_u', False)
st.session_state.setdefault('gagal_t', False)
st.session_state.setdefault('ambang', 0.5)


def terapkan(nama):
    for k, v in PRESET[nama].items():
        st.session_state[k] = v
    st.session_state['gagal_u'] = False
    st.session_state['gagal_t'] = False


tab1, tab2, tab3 = st.tabs(['🔍 Cek Toren', '📖 Panduan Sensor', '📊 Tentang Model'])

with tab1:
    st.caption('Pilih contoh kondisi cepat, atau atur sensor secara manual.')
    cols = st.columns(len(PRESET))
    for c, nama in zip(cols, PRESET):
        c.button(nama, on_click=terapkan, args=(nama,), use_container_width=True)

    kiri, kanan = st.columns([3, 2], gap='large')
    with kiri:
        st.markdown('**Sensor ultrasonik** (di tutup toren)')
        gagal_u = st.checkbox('Sensor ultrasonik gagal baca', key='gagal_u')
        jarak = st.slider('Jarak sensor ke permukaan air (cm)', 2.0, 100.0, key='jarak', step=0.5, disabled=gagal_u,
                          help='Makin kecil jarak, makin tinggi air.')
        st.markdown('**Sensor tekanan** (di dasar toren)')
        gagal_t = st.checkbox('Sensor tekanan gagal baca', key='gagal_t')
        tekanan = st.slider('Tekanan dasar (kPa)', 0.3, 10.0, key='tekanan', step=0.05, disabled=gagal_t,
                            help='Sekitar 0,0981 kPa per cm tinggi air.')
        st.markdown('**Kondisi lain**')
        c1, c2 = st.columns(2)
        pompa = c1.toggle('Pompa menyala', key='pompa')
        suhu = c2.slider('Suhu udara (°C)', 15.0, 40.0, key='suhu', step=0.5)
        laju = st.slider('Laju perubahan air (cm/menit)', -2.0, 3.0, key='laju', step=0.05,
                         help='Positif = air naik, negatif = air turun.')
        fluk = st.slider('Fluktuasi bacaan (cm)', 0.0, 4.0, key='fluk', step=0.05,
                         help='Simpangan baku 10 bacaan terakhir (riak air).')
        with st.expander('Pengaturan lanjutan'):
            ambang = st.slider('Ambang alarm penuh', 0.05, 0.95, key='ambang', step=0.05,
                               help='Alarm PENUH menyala jika probabilitas ≥ ambang. Ambang lebih rendah = lebih sensitif '
                                    '(lebih jarang kecolongan, tetapi lebih sering alarm dini).')

    x = pd.DataFrame([{'jarak_cm': np.nan if gagal_u else jarak,
                       'tekanan_kpa': np.nan if gagal_t else tekanan,
                       'suhu_c': suhu, 'status_pompa': int(pompa),
                       'laju_cm_menit': laju, 'fluktuasi_cm': fluk}])
    xf = add_features(x)
    p = float(model.predict_proba(xf)[0, 1])

    lu = xf['level_ultra_cm'].iloc[0]
    lt = xf['level_tekan_cm'].iloc[0]
    est = [v for v in (lu, lt) if not np.isnan(v)]
    lvl = float(np.clip(np.mean(est), 0, 100)) if est else None

    if p >= ambang:
        kelas, judul, aksi, wcls = 'bad', '🚨 TOREN PENUH', 'Matikan pompa sekarang.', 'penuh'
    elif p >= ambang / 2:
        kelas, judul, aksi, wcls = 'warn', '⚠️ Mendekati penuh', 'Pantau terus, siap matikan pompa.', 'waspada'
    else:
        kelas, judul, aksi, wcls = 'ok', '✅ Belum penuh', 'Pompa aman dilanjutkan.', ''

    with kanan:
        if lvl is None:
            tank = '<div class="tank"></div><div class="lvl">?</div><div class="sub">Kedua sensor gagal baca</div>'
        else:
            tank = (f'<div class="tank"><div class="water {wcls}" style="height:{lvl:.0f}%"></div>'
                    f'<div class="mark" style="bottom:90%"><span>batas penuh</span></div></div>'
                    f'<div class="lvl">≈ {lvl:.0f} cm</div><div class="sub">estimasi tinggi air dari sensor</div>')
        st.markdown(f'<div class="tank-wrap">{tank}</div>', unsafe_allow_html=True)

    st.markdown(f'<div class="res {kelas}"><h2>{judul}</h2><div class="p">{p:.1%}</div>'
                f'<div class="t">probabilitas toren penuh menurut model · {aksi}</div>'
                f'<div class="bar"><div style="width:{p*100:.1f}%"></div></div></div>', unsafe_allow_html=True)

    catatan = []
    if gagal_u or gagal_t:
        catatan.append('Satu sensor gagal baca, model mengisi nilai yang hilang dengan median data latih sehingga hasil kurang pasti.')
    if not (gagal_u or gagal_t):
        selisih = xf['selisih_sensor_cm'].iloc[0]
        chip = f'<span class="chip">Ultrasonik: {lu:.0f} cm</span><span class="chip">Tekanan: {lt:.0f} cm</span><span class="chip">Selisih: {selisih:.0f} cm</span>'
        st.markdown(chip, unsafe_allow_html=True)
        if selisih > 12:
            catatan.append('Kedua sensor memberi estimasi tinggi yang jauh berbeda. Salah satunya mungkin terganggu riak air atau bergeser, jadi periksa sensor.')
    for c in catatan:
        st.warning(c)
    st.caption('Hasil edukatif dari model yang dilatih pada data sensor simulasi, bukan pengganti pengaman pompa yang sebenarnya.')

with tab2:
    st.markdown("""
<div class="card">
<b>Cara kerja deteksi</b><br>
Toren dianggap <b>penuh</b> jika tinggi air ≥ 90 cm dari tinggi efektif 100 cm. Model menggabungkan beberapa sensor
karena satu sensor saja mudah keliru.
</div>
""", unsafe_allow_html=True)
    st.markdown('')
    st.markdown("""
| Masukan | Arti | Catatan |
|---|---|---|
| **Jarak ultrasonik** | Jarak sensor di tutup toren ke permukaan air | Makin kecil, makin penuh. Terganggu riak dan suhu |
| **Tekanan dasar** | Tekanan air di dasar toren | Sekitar 0,0981 kPa per cm air. Bisa bergeser (drift) |
| **Suhu udara** | Suhu di dalam toren | Memengaruhi kecepatan suara pada sensor ultrasonik |
| **Status pompa** | Pompa menyala atau mati | Pompa menyala membuat air beriak |
| **Laju perubahan** | Kecepatan air naik atau turun | Positif = naik |
| **Fluktuasi** | Seberapa bergoyang bacaan terakhir | Makin besar, makin beriak |
""")
    st.info('Jika sensor tidak memberi bacaan (nilai 0 atau tidak ada pantulan), centang **gagal baca** di tab Cek Toren. '
            'Model dilatih untuk menangani kondisi itu.')

with tab3:
    st.markdown('**Seberapa bagus modelnya?**')
    st.caption('Tiga model dilatih dan dibandingkan, lalu yang terbaik dipakai di aplikasi ini. '
               'Pemilihan berdasarkan recall tertinggi (toren penuh yang terlewat membuat air meluap), lalu F1.')
    if metrik:
        urut = {'Logistic Regression': 'Regresi Logistik', 'Random Forest': 'Random Forest', 'SVM (RBF)': 'SVM (RBF)'}
        baris = ''
        for nama, m in metrik['metrik'].items():
            best = ' class="best"' if nama == metrik.get('terbaik') else ''
            mark = '🏆 ' if best else ''
            baris += (f'<tr{best}><td style="text-align:left">{mark}{urut.get(nama, nama)}</td>'
                      f'<td>{m["akurasi"]:.3f}</td><td>{m["precision"]:.3f}</td><td>{m["recall"]:.3f}</td>'
                      f'<td>{m["f1"]:.3f}</td><td>{m["roc_auc"]:.3f}</td></tr>')
        st.markdown('<table class="m"><tr><th>Model</th><th>Akurasi</th><th>Presisi</th><th>Recall</th><th>F1</th><th>AUC-ROC</th></tr>'
                    + baris + '</table>', unsafe_allow_html=True)
        st.caption(f'Dievaluasi pada data uji dari {metrik.get("n_data", "?")} pembacaan sensor simulasi.')
    st.markdown("""
**Cara membaca metrik**
- **Recall**: dari semua toren yang benar-benar penuh, berapa persen terdeteksi.
- **Presisi**: dari semua alarm penuh, berapa persen yang benar-benar penuh.
- **F1**: gabungan presisi dan recall. **AUC-ROC**: kemampuan memisahkan dua kelas (1 = sempurna).
- **Akurasi**: persentase seluruh tebakan yang benar. Bisa menyesatkan karena toren penuh jarang terjadi.
""")
    if sumber_model != 'pkl':
        st.caption('Catatan: berkas model tidak dapat dimuat, sehingga model dilatih ulang otomatis dari data/air_toren.csv.')
