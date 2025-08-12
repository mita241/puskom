import streamlit as st
import joblib
import numpy as np
from PIL import Image
import streamlit as st
import base64
from io import BytesIO

def image_to_base64(image):
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()
    
# Patch ke streamlit biar bisa dipakai langsung
st.image_to_base64 = image_to_base64

# Load model dan scaler
model = joblib.load('model_svm.pkl')
scaler = joblib.load('scaler.pkl')

# Load gambar/logo
logo = Image.open("logo.jpg")  # Ganti nama file jika perlu

# Tampilkan logo di tengah
st.markdown(
    """
    <div style='text-align: center;'>
        <img src='data:image/png;base64,{}' width='120'/>
    </div>
    """.format(st.image_to_base64(logo)),
    unsafe_allow_html=True
)

# Judul dan subjudul di tengah
st.markdown(
    """
    <h1 style='text-align: center;'>Prediksi Kelulusan Mahasiswa PUSKOM</h1>
    <h4 style='text-align: center; color: gray;'>Universitas Muhammadiyah Magelang</h4>
    """,
    unsafe_allow_html=True
)

# Input dari pengguna
word = st.number_input("Nilai Word (0–20)", min_value=0, max_value=20)
excel = st.number_input("Nilai Excel (0–50)", min_value=0, max_value=50)
ppt = st.number_input("Nilai PowerPoint (0–15)", min_value=0, max_value=15)
google = st.number_input("Nilai Google (0–15)", min_value=0, max_value=15)
# kehadiran = st.number_input("Kehadiran (%)", min_value=0, max_value=100)

kehadiran_skala = st.radio("Skala Kehadiran (1-6)", [1, 2, 3, 4, 5, 6], index=5, horizontal=True)
konversi_kehadiran = {1: 0, 2: 20, 3: 40, 4: 60, 5: 80, 6: 100}
kehadiran = konversi_kehadiran[kehadiran_skala]

# Tombol Prediksi
if st.button("Prediksi"):
    # Bentuk array fitur dan scaling
    fitur = np.array([[word, excel, ppt, google, kehadiran]])
    fitur_scaled = scaler.transform(fitur)

    # Prediksi
    hasil = model.predict(fitur_scaled)[0]
    label = "Lulus" if hasil == 1 else "Tidak Lulus"
    

    # Output
    st.subheader("Hasil Prediksi:")

    if label == "Lulus":
        st.success(f"Mahasiswa diprediksi: **{label}**")
    else:
        st.error(f"Mahasiswa diprediksi: **{label}**\n\nSegera hubungi pengajar untuk kelas tambahan!")