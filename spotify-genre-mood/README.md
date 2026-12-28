# Spotify Songs Classification & Mood Segmentation

Proyek analisis dan pemodelan *machine learning* pada dataset **Spotify Songs (Tidy Tuesday, 2020-01-21)** untuk:
1. Mengklasifikasikan genre lagu (`playlist_genre`) ke dalam 6 kelas menggunakan perbandingan model **Decision Tree**, **Random Forest**, dan **XGBoost**.
2. Mengelompokkan lagu berdasarkan karakteristik audio (*mood segmentation*) menggunakan **K-Means Clustering**.

## Dataset

* **Sumber:** `https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-01-21/spotify_songs.csv`
* **Ukuran data mentah:** 32.833 baris × 23 kolom
* **Missing value awal:** `track_name` (5), `track_artist` (5), `track_album_name` (5)
* **Duplikat `track_id`:** 4.477 baris duplikat (28.356 `track_id` unik)
* **Ukuran data bersih (`df_clean`):** 28.356 baris setelah `drop_duplicates(subset='track_id', keep='first')` untuk mencegah *data leakage*

### Feature Engineering & Fitur yang Digunakan
* Mengekstrak fitur baru `release_year` dari `track_album_release_date` (0 *missing value*).
* Membuang kolom ID dan teks bebas (`track_id`, `track_name`, `track_artist`, `track_album_id`, `track_album_name`, `track_album_release_date`, `playlist_name`, `playlist_id`, `playlist_subgenre`).
* **14 fitur akhir:** `track_popularity`, `danceability`, `energy`, `key`, `loudness`, `mode`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `duration_ms`, `release_year`.
* **Target (6 kelas):** `edm` (0), `latin` (1), `pop` (2), `r&b` (3), `rap` (4), `rock` (5).

## Klasifikasi Genre

* **Pembagian data:** 80% Train (22.684 baris) dan 20% Test (5.672 baris) dengan `stratify=y_encoded`, `random_state=42`.
* **Preprocessing:** `Pipeline` dengan `SimpleImputer(strategy='median')` dan `StandardScaler()`.

### Hasil 5-Fold Cross Validation (`f1_macro`)

| Model | Mean `f1_macro` | Std |
| :--- | :---: | :---: |
| Decision Tree (`max_depth=10`) | 0.5144 | ±0.0057 |
| Random Forest (`n_estimators=100`, `max_depth=15`) | 0.5951 | ±0.0044 |
| **XGBoost (`n_estimators=100`, `max_depth=6`, `lr=0.1`)** | **0.6032** | **±0.0044** |

### Evaluasi Model Terbaik (XGBoost pada Data Test)

| Genre | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `edm` | 0.7106 | 0.7398 | 0.7249 | 976 |
| `latin` | 0.5199 | 0.4099 | 0.4584 | 827 |
| `pop` | 0.4703 | 0.5015 | 0.4854 | 1027 |
| `r&b` | 0.5384 | 0.4750 | 0.5047 | 901 |
| `rap` | 0.6327 | 0.6843 | 0.6575 | 1080 |
| `rock` | 0.7082 | 0.7782 | 0.7416 | 861 |
| **Accuracy** | | | **0.6017** | **5672** |
| **Macro Avg** | **0.5967** | **0.5981** | **0.5954** | **5672** |
| **Weighted Avg** | **0.5968** | **0.6017** | **0.5974** | **5672** |

## Segmentasi Mood (K-Means Clustering)

* **Data yang digunakan:** `df_clean` (`n = 28.356` lagu, konsisten dengan Elbow Method).
* **Fitur clustering:** `danceability`, `energy`, `valence`, `tempo` (dengan `StandardScaler`).
* **Jumlah cluster:** `K = 4` berdasarkan Elbow Method (`random_state=42`, `n_init=10`).

### Profil Cluster Final (`df_clean`, n = 28.356)

| Cluster | Danceability | Energy | Valence | Tempo | Label Mood | Jumlah Lagu |
| :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| 0 | 0.753 | 0.735 | 0.714 | 111.348 | Happy & Danceable | 10.247 |
| 1 | 0.547 | 0.720 | 0.555 | 165.564 | Fast Tempo & Energetic | 4.293 |
| 2 | 0.579 | 0.832 | 0.340 | 119.504 | Intense / High Energy & Dark | 7.452 |
| 3 | 0.653 | 0.468 | 0.352 | 108.035 | Chill / Low Energy | 6.364 |

## Teknologi & Library

* Python 3 (Google Colab)
* `pandas`, `numpy`
* `matplotlib`, `seaborn`
* `scikit-learn`, `xgboost`

## Cara Menjalankan

1. Buka file `Spotify Genre Prediction.ipynb` di Google Colab atau Jupyter Notebook.
2. Pastikan koneksi internet aktif karena dataset dimuat langsung dari URL GitHub Tidy Tuesday.
3. Jalankan sel secara berurutan dari Sel 1 hingga Sel 8. (Library `xgboost` akan otomatis terinstal jika belum tersedia.)
```[cite: 8, 11]
