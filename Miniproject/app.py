import os
import joblib
import pandas as pd
import streamlit as st

TINGGI_TOREN = 100

def add_features(d):
    d = d.copy()
    d['level_ultra_cm'] = TINGGI_TOREN - d['jarak_cm']
    d['level_tekan_cm'] = d['tekanan_kpa'] / 0.0981
    d['selisih_sensor_cm'] = (d['level_ultra_cm'] - d['level_tekan_cm']).abs()
    return d

BASE = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def muat_model():
    return joblib.load(os.path.join(BASE, 'model_toren.pkl'))

st.set_page_config(page_title='TorenCheck', page_icon='💧')
st.title('💧 TorenCheck')
st.caption('Deteksi toren air penuh dari pembacaan sensor')

model = muat_model()
jarak = st.slider('Jarak sensor ultrasonik ke air (cm)', 2.0, 100.0, 40.0, 0.5)
tekanan = st.slider('Tekanan sensor dasar (kPa)', 0.3, 10.0, 6.0, 0.05)
suhu = st.slider('Suhu udara (C)', 15.0, 40.0, 28.0, 0.5)
pompa = st.radio('Status pompa', [0, 1], format_func=lambda v: 'Menyala' if v else 'Mati', horizontal=True)
laju = st.slider('Laju perubahan air (cm/menit)', -2.0, 3.0, 0.0, 0.05)
fluktuasi = st.slider('Fluktuasi bacaan (cm)', 0.0, 4.0, 1.0, 0.05)

if st.button('Cek status toren'):
    x = pd.DataFrame([{'jarak_cm': jarak, 'tekanan_kpa': tekanan, 'suhu_c': suhu,
                       'status_pompa': pompa, 'laju_cm_menit': laju, 'fluktuasi_cm': fluktuasi}])
    p = model.predict_proba(add_features(x))[0, 1]
    if p >= 0.5:
        st.error(f'TOREN PENUH (probabilitas {p:.1%}). Matikan pompa.')
    else:
        st.success(f'Toren belum penuh (probabilitas penuh {p:.1%}).')
    st.progress(float(p))
