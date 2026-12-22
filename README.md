# Prediksi Biaya Asuransi Kesehatan

Aplikasi Streamlit untuk memperkirakan biaya asuransi kesehatan dengan model regresi.

## Cara menjalankan (Python 3.13)

```bash
pip install -r requirements.txt
python train.py        # opsional, model.joblib sudah tersedia
streamlit run app.py
```

## Keterangan model

- Dataset: insurance.csv, 1338 baris (1 duplikat dihapus, sisa 1337)
- Fitur: age, bmi, children, sex, smoker, region; target: charges
- Preprocessing: StandardScaler (numerik), OneHotEncoder (kategorikal)
- Algoritma: Gradient Boosting Regressor (100 estimator, learning rate 0.05, max depth 3)
- Pemilihan model: R² rata-rata 5-fold cross-validation pada data latih (80%)

| Model | CV R² | MAE | RMSE | R² uji |
|---|---|---|---|---|
| Linear Regression | 0.726 | 4177 | 5956 | 0.807 |
| Random Forest | 0.842 | 2380 | 4231 | 0.903 |
| Gradient Boosting | 0.843 | 2500 | 4266 | 0.901 |

## Keterbatasan

Input dibatasi mengikuti rentang data (usia 18-64, BMI 15-55, anak 0-5). Hasil hanya untuk pembelajaran.
