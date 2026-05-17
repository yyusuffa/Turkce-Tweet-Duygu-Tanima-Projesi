import sys
from pathlib import Path

import joblib
import streamlit as st

PROJE_KOK = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJE_KOK))

from src.ayarlar import EN_IYI_MODEL_YOLU
from src.metin_on_isleme import metni_temizle


st.set_page_config(page_title="Turkce Tweet Duygu Tahmini", page_icon=":speech_balloon:", layout="centered")
st.title("Turkce Tweet Duygu Tahmini")

if not EN_IYI_MODEL_YOLU.exists():
    st.warning("Once modeli egitin: python -m src.egit")
    st.stop()

model = joblib.load(EN_IYI_MODEL_YOLU)
metin = st.text_area("Tweet metni", height=140, placeholder="Bugun cok mutluyum...")

if st.button("Tahmin Et", type="primary"):
    temiz_metin = metni_temizle(metin)
    if not temiz_metin:
        st.error("Lutfen tahmin icin bir metin yazin.")
        st.stop()

    tahmin = model.predict([temiz_metin])[0]
    st.subheader(f"Tahmin: {tahmin}")

    if hasattr(model, "predict_proba"):
        olasiliklar = model.predict_proba([temiz_metin])[0]
        siniflar = model.classes_
        st.bar_chart({sinif: float(olasilik) for sinif, olasilik in zip(siniflar, olasiliklar)})
