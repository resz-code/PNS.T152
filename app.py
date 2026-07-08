import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Konfigurasi Halaman Web (Harus Paling Atas) ---
st.set_page_config(
    page_title="Dashboard Risiko Mesin", 
    page_icon="🏭", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 1. Fungsi Pendukung (Logika MLOps) ---
def check_data_drift(new_data, train_mean, threshold=2.0):
    drift = np.abs(np.mean(new_data) - np.mean(train_mean))
    if drift > threshold:
        return True, drift
    return False, drift

def clean_sensitive_data(df_input):
    cols_to_remove = ['Nama_Operator', 'NIK_Petugas']
    df_cleaned = df_input.drop(columns=[c for c in cols_to_remove if c in df_input.columns])
    return df_cleaned

@st.cache_resource 
def load_ml_assets():
    try:
        model = joblib.load('model_risiko_v1.joblib')
        scaler = joblib.load('scaler_risiko_v1.joblib')
        return model, scaler
    except Exception as e:
        return None, None

model, scaler = load_ml_assets()
TRAIN_MEAN_REF = np.array([[80, 6]]) 

# --- 2. Desain Sidebar (Input Data) ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2043/2043064.png", width=80) # Tambah logo kecil
    st.title("Panel Kontrol")
    st.caption("Masukkan parameter operasional mesin di bawah ini.")
    st.divider()
    
    st.markdown("### 👤 Data Operator")
    nama = st.text_input("Nama Operator", value="Budi")
    nik = st.text_input("NIK Petugas", value="123456789")
    
    st.markdown("### ⚙️ Sensor Mesin")
    suhu_input = st.number_input("Suhu Mesin (°C)", min_value=0, max_value=300, value=85, step=1)
    getaran_input = st.number_input("Getaran (Hz)", min_value=0, max_value=50, value=7, step=1)
    
    st.divider()
    submit_button = st.button("🚀 Jalankan Simulasi Prediksi", use_container_width=True, type="primary")

# --- 3. Desain Halaman Utama (Main Dashboard) ---
st.title("🏭 Dashboard Simulasi Risiko Kegagalan Mesin")
st.markdown("*Sistem Cerdas berbasis Machine Learning (Persistensi Model & Pemantauan Drift)*")
st.divider()

if submit_button:
    if model is None or scaler is None:
        st.error("❌ Model atau Scaler tidak ditemukan! Pastikan file .joblib ada di folder yang sama.")
    else:
        # Menyiapkan data
        raw_input = pd.DataFrame({'Nama_Operator': [nama], 'NIK_Petugas': [nik], 'Suhu': [suhu_input], 'Getaran': [getaran_input]})
        final_input = clean_sensitive_data(raw_input)
        data_baru = np.array([[suhu_input, getaran_input]])
        
        # Eksekusi Logika
        is_drift, drift_value = check_data_drift(data_baru, TRAIN_MEAN_REF)
        data_baru_scaled = scaler.transform(data_baru)
        hasil_simulasi = model.predict(data_baru_scaled)
        skor_risiko = hasil_simulasi[0]
        
        # --- UI LAYOUTING (Hasil Prediksi) ---
        col1, col2 = st.columns([1, 1]) # Membagi layar jadi 2 kolom sama besar
        
        with col1:
            st.subheader("🎯 Skor Risiko Aktual")
            
            # Penentuan Warna dan Status
            if skor_risiko < 30:
                status, color = "Aman (Normal)", "normal"
                st.success(f"### Skor: {skor_risiko:.2f} 🟢")
            elif skor_risiko < 70:
                status, color = "Waspada (Warning)", "off"
                st.warning(f"### Skor: {skor_risiko:.2f} 🟡")
            else:
                status, color = "Kritis (Bahaya)", "error"
                st.error(f"### Skor: {skor_risiko:.2f} 🔴")
            
            # Membuat Progress bar (dibatasi 0-100 agar tidak error)
            progress_val = min(max(int(skor_risiko), 0), 100)
            st.progress(progress_val)
            st.caption(f"Status Sistem: **{status}**")

        with col2:
            st.subheader("📡 Status Kesehatan Model (Drift)")
            if is_drift:
                st.error(f"⚠️ **TERDETEKSI DRIFT (Penyimpangan: {drift_value:.2f})**")
                st.markdown("> *Input sensor terlalu jauh dari data historis. Hasil prediksi mungkin kurang akurat. Segera kalibrasi mesin/model!*")
            else:
                st.success(f"✅ **SISTEM STABIL (Penyimpangan: {drift_value:.2f})**")
                st.markdown("> *Distribusi data sensor masih sejalan dengan profil data pelatihan (Akurat).*")

        st.divider()

        # --- UI LAYOUTING (Etika Data) ---
        # Menggunakan Expander agar rapi dan tidak menuhi layar
        with st.expander("🔒 Lihat Detail Proses Etika Data (Anonimisasi)", expanded=False):
            st.markdown("Sesuai standar MLOps, data pribadi tidak dimasukkan ke dalam model prediksi.")
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Data Mentah (Input User):**")
                st.dataframe(raw_input, use_container_width=True)
            with col_b:
                st.markdown("**Data Bersih (Masuk ke Model):**")
                st.dataframe(final_input, use_container_width=True)

else:
    # Tampilan kosong/awal sebelum tombol ditekan
    st.info("👈 Silakan atur parameter sensor pada Panel Kontrol di sebelah kiri, lalu klik **Jalankan Simulasi Prediksi**.")
    
    # Placeholder layout
    col1, col2, col3 = st.columns(3)
    col1.metric("Status Server", "Online", "Terhubung")
    col2.metric("Versi Model", "v1.0", "Joblib Loaded")
    col3.metric("Keamanan Etika", "Aktif", "Anonimisasi")