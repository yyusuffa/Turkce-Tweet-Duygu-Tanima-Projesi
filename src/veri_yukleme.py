from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.ayarlar import (
    DOGRULAMA_ORANI,
    ETIKET_KOLON_ADLARI,
    ISLENMIS_DATA_DIZIN,
    METIN_KOLON_ADLARI,
    RASTGELE_DURUM,
    TEST_ORANI,
)
from src.metin_on_isleme import metni_temizle


def csv_oku(veri_yolu: Path) -> pd.DataFrame:
    if not veri_yolu.exists():
        raise FileNotFoundError(
            f"Veri dosyasi bulunamadi: {veri_yolu}. "
            "CSV dosyasini data/ham/turkce_tweet_duygu.csv olarak ekleyin."
        )

    return pd.read_csv(veri_yolu)


def kolonu_bul(kolonlar: list[str], adaylar: list[str], kolon_tipi: str) -> str:
    kolon_haritasi = {kolon.lower().strip(): kolon for kolon in kolonlar}
    for aday in adaylar:
        if aday in kolon_haritasi:
            return kolon_haritasi[aday]

    raise ValueError(
        f"{kolon_tipi} kolonu bulunamadi. Kabul edilen adlar: {', '.join(adaylar)}"
    )


def veriyi_hazirla(veri_yolu: Path) -> pd.DataFrame:
    ham_veri = csv_oku(veri_yolu)
    metin_kolonu = kolonu_bul(list(ham_veri.columns), METIN_KOLON_ADLARI, "Metin")
    etiket_kolonu = kolonu_bul(list(ham_veri.columns), ETIKET_KOLON_ADLARI, "Etiket")

    veri = ham_veri[[metin_kolonu, etiket_kolonu]].copy()
    veri.columns = ["metin", "duygu"]
    veri["metin"] = veri["metin"].apply(metni_temizle)
    veri["duygu"] = veri["duygu"].astype(str).str.strip().str.lower()

    veri = veri.dropna()
    veri = veri[veri["metin"].str.len() > 2]
    veri = veri[veri["duygu"].str.len() > 0]
    veri = veri.drop_duplicates(subset=["metin", "duygu"])

    sinif_sayilari = veri["duygu"].value_counts()
    yeterli_siniflar = sinif_sayilari[sinif_sayilari >= 3].index
    veri = veri[veri["duygu"].isin(yeterli_siniflar)].reset_index(drop=True)

    if veri["duygu"].nunique() < 2:
        raise ValueError("Model egitimi icin en az iki duygu sinifi gerekli.")

    ISLENMIS_DATA_DIZIN.mkdir(parents=True, exist_ok=True)
    veri.to_csv(ISLENMIS_DATA_DIZIN / "temiz_tweet_duygu.csv", index=False)
    return veri


def egitim_dogrulama_test_ayir(veri: pd.DataFrame):
    x = veri["metin"]
    y = veri["duygu"]

    x_gecici, x_test, y_gecici, y_test = train_test_split(
        x,
        y,
        test_size=TEST_ORANI,
        random_state=RASTGELE_DURUM,
        stratify=y,
    )

    dogrulama_orani_duzeltilmis = DOGRULAMA_ORANI / (1 - TEST_ORANI)
    x_egitim, x_dogrulama, y_egitim, y_dogrulama = train_test_split(
        x_gecici,
        y_gecici,
        test_size=dogrulama_orani_duzeltilmis,
        random_state=RASTGELE_DURUM,
        stratify=y_gecici,
    )

    return x_egitim, x_dogrulama, x_test, y_egitim, y_dogrulama, y_test
