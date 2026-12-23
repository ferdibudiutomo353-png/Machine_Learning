# KosCheck: Prediksi Risiko Telat Bayar Kos

Mini Project Praktikum Machine Learning Bab 14 (end-to-end CRISP-DM).

| | |
|---|---|
| **Nama** | Ferdi Budi Utomo |
| **NPM** | 202343500196 |
| **Mata Kuliah** | Machine Learning |

Model klasifikasi yang memprediksi risiko **telat bayar kos** dari 6 data keuangan penghuni.
Prioritas metrik adalah **recall kelas telat**.

> Dataset adalah **data simulasi**, bukan data asli.

## Isi Folder
| File | Fungsi |
|---|---|
| `Praktikum_14_Kos.ipynb` | EDA, feature engineering, 3 model + tuning, evaluasi |
| `app.py` | Aplikasi Streamlit KosCheck |
| `model_kos.pkl` | Model terbaik |
| `metrik.json` | Metrik tiga model |
| `data/kos.csv` | Dataset 1.500 baris |
| `requirements.txt` | Dependensi |

## Menjalankan Lokal
    pip install -r requirements.txt
    streamlit run app.py

Aplikasi: (tempel link setelah deploy)
