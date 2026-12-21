# TorenCheck: Deteksi Air Penuh dalam Toren

Mini Project Praktikum Machine Learning Bab 14 (end-to-end CRISP-DM).

| | |
|---|---|
| **Nama** | Ferdi Budi Utomo |
| **NPM** | 202343500196 |
| **Mata Kuliah** | Machine Learning |

Model klasifikasi (SVM RBF) yang menentukan apakah toren **penuh** (tinggi air >= 90 cm dari 100 cm) dari 6 pembacaan
sensor. Prioritas metrik adalah **recall kelas penuh** karena toren penuh yang tidak terdeteksi membuat air meluap.

> Dataset adalah **data sensor simulasi**, bukan pengukuran asli.

## Isi Folder
| File | Fungsi |
|---|---|
| `app.py` | Aplikasi Streamlit TorenCheck |
| `model_toren.pkl` | Model terbaik (pipeline imputer + scaler + SVM) |
| `metrik.json` | Metrik evaluasi tiga model |
| `data/air_toren.csv` | Dataset simulasi 1.500 pembacaan |
| `.streamlit/config.toml` | Tema aplikasi |
| `requirements.txt` | Dependensi |

## Menjalankan Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi: https://cihuyyylohh.streamlit.app
