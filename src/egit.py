import argparse
from pathlib import Path

import joblib

from src.aciklanabilirlik import en_etkili_kelimeleri_bul
from src.ayarlar import (
    EN_IYI_MODEL_YOLU,
    GRAFIK_DIZIN,
    METRIK_RAPOR_YOLU,
    MODEL_DIZIN,
    OZET_RAPOR_YOLU,
    RAPOR_DIZIN,
    VARSAYILAN_VERI_YOLU,
)
from src.aykiri_deger_analizi import uzunluk_analizi_uret
from src.degerlendirme import (
    json_kaydet,
    karisiklik_matrisi_ciz,
    metrikleri_hesapla,
    metrikleri_kaydet,
    recall_grafigi_ciz,
    roc_grafigi_ciz,
    siniflandirma_raporu_kaydet,
    yanlis_tahminleri_kaydet,
)
from src.modelleme import tum_deneyleri_olustur
from src.veri_yukleme import egitim_dogrulama_test_ayir, veriyi_hazirla


def argumanlari_al():
    parser = argparse.ArgumentParser(description="Turkce tweet duygu modeli egitir.")
    parser.add_argument(
        "--veri",
        type=Path,
        default=VARSAYILAN_VERI_YOLU,
        help="CSV veri yolu. Varsayilan: data/ham/turkce_tweet_duygu.csv",
    )
    return parser.parse_args()


def main():
    args = argumanlari_al()
    veri = veriyi_hazirla(args.veri)
    x_egitim, x_dogrulama, x_test, y_egitim, y_dogrulama, y_test = egitim_dogrulama_test_ayir(veri)

    MODEL_DIZIN.mkdir(parents=True, exist_ok=True)
    RAPOR_DIZIN.mkdir(parents=True, exist_ok=True)
    GRAFIK_DIZIN.mkdir(parents=True, exist_ok=True)

    deney_sonuclari = []
    en_iyi = {"ad": None, "model": None, "dogrulama_f1": -1.0}

    for deney_adi, model in tum_deneyleri_olustur().items():
        print(f"Egitiliyor: {deney_adi}")
        model.fit(x_egitim, y_egitim)

        egitim_metrik = metrikleri_hesapla(model, x_egitim, y_egitim, "egitim")
        dogrulama_metrik = metrikleri_hesapla(model, x_dogrulama, y_dogrulama, "dogrulama")
        test_metrik = metrikleri_hesapla(model, x_test, y_test, "test")

        for metrik in [egitim_metrik, dogrulama_metrik, test_metrik]:
            metrik["deney"] = deney_adi
            deney_sonuclari.append(metrik)

        if dogrulama_metrik["f1"] > en_iyi["dogrulama_f1"]:
            en_iyi = {
                "ad": deney_adi,
                "model": model,
                "dogrulama_f1": dogrulama_metrik["f1"],
            }

    en_iyi_model = en_iyi["model"]
    test_metrik = metrikleri_hesapla(en_iyi_model, x_test, y_test, "test")
    test_metrik["deney"] = en_iyi["ad"]

    siniflar = sorted(veri["duygu"].unique())
    uzunluk_ozeti = uzunluk_analizi_uret(veri, RAPOR_DIZIN)
    metrikleri_kaydet(deney_sonuclari, METRIK_RAPOR_YOLU)
    karisiklik_matrisi_ciz(en_iyi_model, x_test, y_test, siniflar, GRAFIK_DIZIN / "karisiklik_matrisi_test.png")
    siniflandirma_raporu_kaydet(en_iyi_model, x_test, y_test, RAPOR_DIZIN / "siniflandirma_raporu_test.txt")
    yanlis_tahminleri = yanlis_tahminleri_kaydet(en_iyi_model, x_test, y_test, RAPOR_DIZIN / "yanlis_tahminler.csv")

    roc_grafigi_ciz(en_iyi_model, x_egitim, y_egitim, siniflar, GRAFIK_DIZIN / "roc_egitim.png", "ROC - egitim")
    roc_grafigi_ciz(en_iyi_model, x_dogrulama, y_dogrulama, siniflar, GRAFIK_DIZIN / "roc_dogrulama.png", "ROC - dogrulama")
    recall_grafigi_ciz(en_iyi_model, x_egitim, y_egitim, siniflar, GRAFIK_DIZIN / "recall_egitim.png", "Recall - egitim")
    recall_grafigi_ciz(en_iyi_model, x_dogrulama, y_dogrulama, siniflar, GRAFIK_DIZIN / "recall_dogrulama.png", "Recall - dogrulama")

    aciklama = en_etkili_kelimeleri_bul(en_iyi_model)
    aciklama.to_csv(RAPOR_DIZIN / "model_aciklamasi.csv", index=False)

    joblib.dump(en_iyi_model, EN_IYI_MODEL_YOLU)
    json_kaydet(
        {
            "en_iyi_deney": en_iyi["ad"],
            "dogrulama_f1": en_iyi["dogrulama_f1"],
            "test_metrikleri": test_metrik,
            "siniflar": siniflar,
            "veri_satir_sayisi": int(len(veri)),
            "yanlis_tahmin_sayisi": int(len(yanlis_tahminleri)),
            "uzunluk_analizi": uzunluk_ozeti,
        },
        OZET_RAPOR_YOLU,
    )

    print(f"En iyi deney: {en_iyi['ad']}")
    print(f"Model kaydedildi: {EN_IYI_MODEL_YOLU}")
    print(f"Raporlar kaydedildi: {RAPOR_DIZIN}")


if __name__ == "__main__":
    main()
