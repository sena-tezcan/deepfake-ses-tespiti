import os
import tempfile

import joblib
import librosa
import numpy as np
import streamlit as st

DEMO_GERCEK = os.path.join("DEMONSTRATION", "DEMONSTRATION", "linus-original-DEMO.mp3")
DEMO_SAHTE = os.path.join("DEMONSTRATION", "DEMONSTRATION", "linus-to-musk-DEMO.mp3")

st.set_page_config(page_title="Deepfake Ses Tespiti", page_icon="🎙️", layout="centered")


@st.cache_resource
def load_models():
    return joblib.load("model.pkl"), joblib.load("scaler.pkl")


def ses_ozellik_cikar(dosya_yolu):
    ses, sr = librosa.load(dosya_yolu, sr=22050, duration=5)

    mfcc = librosa.feature.mfcc(y=ses, sr=sr, n_mfcc=13)
    chroma = librosa.feature.chroma_stft(y=ses, sr=sr)
    spectral_contrast = librosa.feature.spectral_contrast(y=ses, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(ses)

    return np.hstack([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(chroma, axis=1),
        np.mean(spectral_contrast, axis=1),
        np.mean(zcr),
    ])


def analiz_et(dosya_yolu, model, scaler):
    ozellik = ses_ozellik_cikar(dosya_yolu)
    ozellik_scaled = scaler.transform([ozellik])
    olasilik = model.predict_proba(ozellik_scaled)[0]
    risk = olasilik[1] * 100
    gercek = olasilik[0] * 100

    if risk > 70:
        karar, renk = "DEEPFAKE!", "error"
    elif risk > 40:
        karar, renk = "SUPHELI", "warning"
    else:
        karar, renk = "GERCEK SES", "success"

    return karar, renk, risk, gercek


def sonuc_goster(karar, renk, risk, gercek):
    if renk == "success":
        st.success(f"**{karar}**")
    elif renk == "warning":
        st.warning(f"**{karar}**")
    else:
        st.error(f"**{karar}**")

    col1, col2 = st.columns(2)
    col1.metric("Sahte Olma Riski", f"%{risk:.1f}")
    col2.metric("Gercek Olma", f"%{gercek:.1f}")
    st.progress(min(int(risk), 100))


def demo_analiz(dosya_yolu, etiket, model, scaler):
    if not os.path.exists(dosya_yolu):
        st.error(f"Demo dosyasi bulunamadi: {dosya_yolu}")
        return

    st.markdown(f"**{etiket}**")
    st.audio(dosya_yolu)
    with st.spinner("Analiz ediliyor..."):
        karar, renk, risk, gercek = analiz_et(dosya_yolu, model, scaler)
    sonuc_goster(karar, renk, risk, gercek)


st.title("Deepfake Ses Tespiti")
st.markdown("**Hazirlayan:** Sena Tezcan | **Ogrenci No:** 232923017")
st.markdown(
    "Ses dosyasini yukleyin veya hazir ornekleri deneyin. "
    "Sistem MFCC, Chroma, Spectral Contrast ve ZCR ozellikleriyle analiz yapar."
)
st.divider()

if not os.path.exists("model.pkl") or not os.path.exists("scaler.pkl"):
    st.error("model.pkl veya scaler.pkl bulunamadi. Once python train_and_save.py calistirin.")
    st.stop()

model, scaler = load_models()

st.subheader("Hazir Demo Ornekleri")
col1, col2 = st.columns(2)

with col1:
    if st.button("Ornek: Gercek Ses", use_container_width=True):
        demo_analiz(DEMO_GERCEK, "Linus - Orijinal Ses", model, scaler)

with col2:
    if st.button("Ornek: Deepfake", use_container_width=True):
        demo_analiz(DEMO_SAHTE, "Linus -> Musk (Sahte)", model, scaler)

st.divider()
st.subheader("Kendi Sesinizi Yukleyin")
uploaded = st.file_uploader("WAV veya MP3 dosyasi secin", type=["wav", "mp3"])

if uploaded:
    suffix = "." + uploaded.name.rsplit(".", 1)[-1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = tmp.name

    st.audio(uploaded)
    with st.spinner("Analiz ediliyor..."):
        karar, renk, risk, gercek = analiz_et(tmp_path, model, scaler)

    sonuc_goster(karar, renk, risk, gercek)
    os.unlink(tmp_path)

st.divider()
with st.expander("Risk skoru tablosu"):
    st.markdown("""
| Risk Skoru | Karar |
|------------|-------|
| %0 - %40 | Gercek Ses |
| %40 - %70 | Supheli |
| %70 - %100 | Deepfake |
    """)

st.caption(
    "Model: Kaggle Deep Voice veri seti uzerinde Random Forest ile egitilmistir. "
    "Farkli kaynaklardan gelen seslerde sonuclar degisebilir."
)
