from pathlib import Path


PROJE_KOK_DIZIN = Path(__file__).resolve().parents[1]
DATA_DIZIN = PROJE_KOK_DIZIN / "data"
HAM_DATA_DIZIN = DATA_DIZIN / "ham"
ISLENMIS_DATA_DIZIN = DATA_DIZIN / "islenmis"
MODEL_DIZIN = PROJE_KOK_DIZIN / "modeller"
RAPOR_DIZIN = PROJE_KOK_DIZIN / "raporlar"
GRAFIK_DIZIN = RAPOR_DIZIN / "grafikler"

VARSAYILAN_VERI_YOLU = HAM_DATA_DIZIN / "turkce_tweet_duygu.csv"
EN_IYI_MODEL_YOLU = MODEL_DIZIN / "en_iyi_model.joblib"
OZET_RAPOR_YOLU = RAPOR_DIZIN / "model_ozeti.json"
METRIK_RAPOR_YOLU = RAPOR_DIZIN / "metrikler.csv"

RASTGELE_DURUM = 42
TEST_ORANI = 0.15
DOGRULAMA_ORANI = 0.15

METIN_KOLON_ADLARI = [
    "metin",
    "tweet",
    "text",
    "content",
    "sentence",
    "yorum",
]

ETIKET_KOLON_ADLARI = [
    "duygu",
    "etiket",
    "emotion",
    "label",
    "class",
    "sinif",
]
