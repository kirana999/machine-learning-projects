# 🤖 Machine Learning Projects

Kumpulan proyek *machine learning* untuk eksplorasi data, *clustering*, klasifikasi, dan regresi menggunakan Python, Scikit-learn, dan XGBoost.

## 📂 Daftar Proyek

| Proyek | Tipe Masalah | Algoritma Utama | Hasil Utama |
| :--- | :--- | :--- | :--- |
| [**Diamonds Price Prediction**](./diamonds-prediction) | Regresi | Decision Tree, Random Forest, XGBoost | XGBoost (Test R²: **0.9830**, MAE: **$274.31**) |
| [**Spotify Genre & Mood Segmentation**](./spotify-genre-mood) | Klasifikasi & *Clustering* | K-Means Clustering (4 cluster), Klasifikasi Genre | Segmentasi mood lagu & prediksi genre Spotify |

## 💎 Ringkasan Proyek: Diamonds Price Prediction
- **Dataset:** Diamonds Dataset (Seaborn) — 53.775 baris data bersih setelah menghapus 146 duplikat dan 19 anomali dimensi `0`.
- **Preprocessing:** Split 80/20, `StandardScaler` untuk fitur numerik, dan **Ordinal Encoding** untuk fitur kategorikal (`cut`, `color`, `clarity`).
- **Model Terbaik:** **XGBoost** (5-Fold CV RMSE: `$532.98`, Test MAE: `$274.31`, Test RMSE: `$518.92`, Test R²: `0.9830`).

## 📁 Struktur Repositori

```text
machine-learning-projects/
├── diamonds-prediction/
│   ├── README.md
│   └── ... (notebook/code prediksi harga berlian)
├── spotify-genre-mood/
│   ├── README.md
│   └── ... (notebook/code genre & mood Spotify)
└── README.md
```

## 🛠️ Teknologi & Library
- **Bahasa:** Python
- **Data Processing:** Pandas, NumPy
- **Visualisasi:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, XGBoost
- **Environment:** Google Colab / Jupyter Notebook

## 👥 Team Members
**Kelompok 5**
1. **NIM:** 241572010014
2. **NIM:** 241572010021
3. **NIM:** 251572010010
