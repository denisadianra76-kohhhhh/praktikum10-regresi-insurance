import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

FOLDER = Path(__file__).parent

st.set_page_config(page_title="Prediksi Biaya Asuransi", page_icon="🏥")


@st.cache_resource
def muat_model():
    return joblib.load(FOLDER / "model.joblib")


@st.cache_data
def muat_info():
    return json.loads((FOLDER / "model_info.json").read_text())


@st.cache_data
def muat_data():
    return pd.read_csv(FOLDER / "insurance.csv")


st.title("🏥 Prediksi Biaya Asuransi Kesehatan")

try:
    model = muat_model()
except FileNotFoundError:
    st.error("File model.joblib tidak ditemukan. Jalankan `python train.py` terlebih dahulu.")
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat (periksa versi library): {e}")
    st.stop()

with st.form("form_prediksi"):
    kiri, kanan = st.columns(2)
    with kiri:
        age = st.number_input("Usia (tahun)", value=None, step=1, placeholder="18 - 64")
        bmi = st.number_input("BMI", value=None, step=0.1, format="%.1f",
                              placeholder="15.0 - 55.0")
        children = st.number_input("Jumlah anak", value=0, step=1)
    with kanan:
        sex = st.radio("Jenis kelamin", ["female", "male"],
                       format_func={"female": "Perempuan", "male": "Laki-laki"}.get)
        smoker = st.radio("Perokok", ["no", "yes"],
                          format_func={"no": "Tidak", "yes": "Ya"}.get)
        region = st.selectbox("Wilayah", ["northeast", "northwest", "southeast", "southwest"])
    kirim = st.form_submit_button("Prediksi", type="primary")

if kirim:
    # Validasi input: rentang mengikuti data latih
    kesalahan = []
    if age is None:
        kesalahan.append("Usia wajib diisi.")
    elif not 18 <= age <= 64:
        kesalahan.append("Usia harus antara 18 dan 64 tahun.")
    if bmi is None:
        kesalahan.append("BMI wajib diisi.")
    elif not 15 <= bmi <= 55:
        kesalahan.append("BMI harus antara 15 dan 55.")
    if not 0 <= children <= 5:
        kesalahan.append("Jumlah anak harus antara 0 dan 5.")

    if kesalahan:
        for pesan in kesalahan:
            st.error(pesan)
    else:
        data = pd.DataFrame([{
            "age": age, "bmi": bmi, "children": children,
            "sex": sex, "smoker": smoker, "region": region,
        }])
        try:
            hasil = float(model.predict(data)[0])
        except Exception as e:
            st.error(f"Prediksi gagal: {e}")
        else:
            st.success(f"Perkiraan biaya asuransi: **US$ {hasil:,.2f}**")

st.divider()
st.subheader("Tentang model")
try:
    info = muat_info()
    st.write(
        f"**Algoritma:** {info['algoritma']}  \n"
        f"**Dataset:** {info['dataset']}, {info['jumlah_data']} baris  \n"
        f"**Fitur:** {', '.join(info['fitur'])}"
    )
    st.caption("Perbandingan model (MAE, RMSE, R² pada data uji)")
    st.dataframe(pd.DataFrame(info["perbandingan"]), hide_index=True)

    st.caption("Rata-rata biaya asuransi: perokok vs bukan perokok")
    df = muat_data()
    st.bar_chart(df.groupby("smoker")["charges"].mean(), x_label="Perokok", y_label="US$")
except FileNotFoundError as e:
    st.warning(f"Informasi model tidak tersedia: {e.filename} tidak ditemukan.")
