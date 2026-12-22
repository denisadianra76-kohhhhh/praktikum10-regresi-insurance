
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

FOLDER = Path(__file__).parent

# Kurs konversi USD ke Rupiah
KURS_USD = 18430

st.set_page_config(
    page_title="Prediksi Biaya Asuransi",
    page_icon="🏥"
)


# Memuat model
@st.cache_resource
def muat_model():
    return joblib.load(FOLDER / "model.joblib")


# Memuat informasi model
@st.cache_data
def muat_info():
    return json.loads(
        (FOLDER / "model_info.json").read_text()
    )


# Memuat dataset
@st.cache_data
def muat_data():
    return pd.read_csv(FOLDER / "insurance.csv")


# Fungsi format Rupiah
def format_rupiah(nilai):
    return f"Rp {nilai:,.0f}".replace(",", ".")


st.title("🏥 Prediksi Biaya Asuransi Kesehatan")

st.write(
    "Aplikasi untuk memperkirakan biaya asuransi "
    "kesehatan berdasarkan data pengguna."
)

try:
    model = muat_model()

except FileNotFoundError:
    st.error(
        "File model.joblib tidak ditemukan. "
        "Pastikan file sudah diupload ke GitHub."
    )
    st.stop()

except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()


# Form input
with st.form("form_prediksi"):

    kiri, kanan = st.columns(2)

    with kiri:

        age = st.number_input(
            "Usia (tahun)",
            value=None,
            step=1,
            placeholder="18 - 64"
        )

        bmi = st.number_input(
            "BMI",
            value=None,
            step=0.1,
            format="%.1f",
            placeholder="15.0 - 55.0"
        )

        children = st.number_input(
            "Jumlah anak",
            value=0,
            step=1
        )

    with kanan:

        sex = st.radio(
            "Jenis kelamin",
            ["female", "male"],
            format_func={
                "female": "Perempuan",
                "male": "Laki-laki"
            }.get
        )

        smoker = st.radio(
            "Perokok",
            ["no", "yes"],
            format_func={
                "no": "Tidak",
                "yes": "Ya"
            }.get
        )

        region = st.selectbox(
            "Wilayah",
            [
                "northeast",
                "northwest",
                "southeast",
                "southwest"
            ]
        )

    kirim = st.form_submit_button(
        "Prediksi",
        type="primary"
    )


# Proses prediksi
if kirim:

    kesalahan = []

    # Validasi usia
    if age is None:
        kesalahan.append("Usia wajib diisi.")

    elif not 18 <= age <= 64:
        kesalahan.append(
            "Usia harus antara 18 dan 64 tahun."
        )

    # Validasi BMI
    if bmi is None:
        kesalahan.append("BMI wajib diisi.")

    elif not 15 <= bmi <= 55:
        kesalahan.append(
            "BMI harus antara 15 dan 55."
        )

    # Validasi jumlah anak
    if not 0 <= children <= 5:
        kesalahan.append(
            "Jumlah anak harus antara 0 dan 5."
        )

    if kesalahan:

        for pesan in kesalahan:
            st.error(pesan)

    else:

        data = pd.DataFrame([{
            "age": age,
            "bmi": bmi,
            "children": children,
            "sex": sex,
            "smoker": smoker,
            "region": region
        }])

        try:

            # Prediksi model dalam USD
            hasil_usd = float(model.predict(data)[0])

            # Konversi ke Rupiah
            hasil_rupiah = hasil_usd * KURS_USD

            if not pd.notna(hasil_rupiah) or hasil_rupiah < 0:
                raise ValueError("Hasil prediksi tidak valid.")

        except Exception as e:

            st.error(f"Prediksi gagal: {e}")

        else:

            st.success(
                f"Perkiraan biaya asuransi: "
                f"**{format_rupiah(hasil_rupiah)}**"
            )

            st.caption(
                f"Kurs konversi: "
                f"1 USD = {format_rupiah(KURS_USD)}"
            )


# Informasi model
st.divider()

st.subheader("Tentang Model")

try:

    info = muat_info()

    st.write(
        f"**Algoritma:** {info['algoritma']}  \n"
        f"**Dataset:** {info['dataset']}, "
        f"{info['jumlah_data']} baris  \n"
        f"**Fitur:** {', '.join(info['fitur'])}"
    )

    # Evaluasi model
    st.caption(
        "Perbandingan model "
        "(MAE, RMSE, R² pada data uji)"
    )

    df_perbandingan = pd.DataFrame(
        info["perbandingan"]
    )

    # Konversi MAE dan RMSE ke Rupiah
    for kolom in df_perbandingan.columns:

        if kolom.lower() in ["mae", "rmse"]:

            df_perbandingan[kolom] = (
                df_perbandingan[kolom] * KURS_USD
            ).apply(format_rupiah)

    st.dataframe(
        df_perbandingan,
        hide_index=True
    )

    # Grafik biaya asuransi
    st.caption(
        "Rata-rata biaya asuransi: "
        "perokok vs bukan perokok"
    )

    df = muat_data()

    df["charges_rupiah"] = (
        df["charges"] * KURS_USD
    )

    df_grafik = (
        df.groupby("smoker")["charges_rupiah"].mean()
    )

    df_grafik.index = df_grafik.index.map({
        "yes": "Perokok",
        "no": "Bukan Perokok"
    })

    st.bar_chart(
        df_grafik,
        x_label="Status Perokok",
        y_label="Rata-rata Biaya (Rp)"
    )

except FileNotFoundError as e:

    st.warning(
        f"Informasi model tidak tersedia: "
        f"{e.filename} tidak ditemukan."
    )

except Exception as e:

    st.warning(
        f"Informasi model gagal ditampilkan: {e}"
    )


st.divider()

st.caption(
    "Aplikasi Prediksi Biaya Asuransi Kesehatan "
    "| Menggunakan Random Forest Regressor"
)
