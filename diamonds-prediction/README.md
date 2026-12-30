# 💎 Diamonds Price Prediction

Proyek *machine learning* untuk memprediksi harga berlian (`price`) berdasarkan karakteristik fisik dan kualitasnya menggunakan regresi berbasis *tree* (**Decision Tree**, **Random Forest**, dan **XGBoost**)[cite: 9].

## 📊 Dataset
Dataset yang digunakan adalah **Diamonds Dataset** dari repositori Seaborn (`mwaskom/seaborn-data/master/diamonds.csv`)[cite: 9].
- **Data Mentah:** 53.940 baris × 10 kolom[cite: 9].
- **Data Bersih (Final):** 53.775 baris × 10 kolom (setelah menghapus 146 baris duplikat dan 19 baris anomali dengan dimensi `x`, `y`, atau `z` bernilai 0)[cite: 9].
- **Target:** `price` (USD)[cite: 9].
- **Fitur Numerik:** `carat`, `depth`, `table`, `x`, `y`, `z`[cite: 9].
- **Fitur Kategorikal:** `cut`, `color`, `clarity`[cite: 9].

## 🔍 Exploratory Data Analysis (EDA) & Insight
Distribusi harga berlian cenderung **right-skewed** (*skewness* = `1.62`)[cite: 9]:
- **Rata-rata (Mean):** $3,931.22[cite: 9]
- **Nilai Tengah (Median):** $2,401.00[cite: 9]
- **Selisih (Mean - Median):** $1,530.22[cite: 9]

## ⚙️ Preprocessing & Perbandingan Encoding
Data dibagi dengan rasio **80% Train : 20% Test** (`random_state=42`)[cite: 9]. Fitur numerik distandarisasi menggunakan `StandardScaler`, sedangkan untuk fitur kategorikal dibandingkan dua metode menggunakan *Random Forest (5-Fold CV)*[cite: 9]:

| Metode Encoding | CV MAE (USD) | CV RMSE (USD) |
| :--- | :---: | :---: |
| **Ordinal Encoding** | **$274.16** | **$553.49** |
| One-Hot Encoding | $285.27 | $563.90 |[cite: 9]

**Ordinal Encoding** dipilih karena memberikan *error* lebih rendah sekaligus menjaga urutan alami kualitas berlian (`cut`, `color`, `clarity`)[cite: 9].

## 🤖 Perbandingan Model (5-Fold Cross Validation)

| Model | CV MAE Mean (USD) | CV MAE Std | CV RMSE Mean (USD) | CV RMSE Std |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost** | $273.61 | 3.06 | **$532.98** | 12.92 |
| Random Forest | $272.46 | 5.04 | $549.66 | 13.16 |
| Decision Tree | $339.03 | 8.21 | $641.53 | 19.52 |[cite: 9]

## 🏆 Evaluasi Model Terbaik (XGBoost pada Data Test)
- **MAE:** `$274.31`[cite: 9]
- **RMSE:** `$518.92`[cite: 9]
- **R² Score:** `0.9830` (98.3% variasi harga dapat dijelaskan oleh model)[cite: 9]

## 🛠️ Library yang Digunakan
- `numpy`, `pandas`[cite: 9]
- `matplotlib`, `seaborn`[cite: 9]
- `scikit-learn`[cite: 9]
- `xgboost`[cite: 9]
