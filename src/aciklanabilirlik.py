import numpy as np
import pandas as pd


def en_etkili_kelimeleri_bul(model, adet: int = 25) -> pd.DataFrame:
    tfidf = model.named_steps["ozellikler"]
    secici = model.named_steps["ozellik_secimi"]
    siniflandirici = model.named_steps["model"]

    kelimeler = tfidf.get_feature_names_out()
    if hasattr(secici, "get_support"):
        kelimeler = kelimeler[secici.get_support()]

    if hasattr(siniflandirici, "calibrated_classifiers_"):
        katsayi_listesi = [
            kalibre_model.estimator.coef_
            for kalibre_model in siniflandirici.calibrated_classifiers_
            if hasattr(kalibre_model.estimator, "coef_")
        ]
        if not katsayi_listesi:
            return pd.DataFrame({"not": ["Kalibre model icin katsayi raporu uretilemedi."]})

        katsayi_matrisi = np.mean(katsayi_listesi, axis=0)
        siniflar = siniflandirici.classes_
    else:
        asil_model = getattr(siniflandirici, "base_estimator", siniflandirici)
        if not hasattr(asil_model, "coef_"):
            return pd.DataFrame({"not": ["Bu model icin katsayi tabanli aciklama uretilemedi."]})

        katsayi_matrisi = asil_model.coef_
        siniflar = asil_model.classes_

    kayitlar = []
    sinif_katsayilari = []
    if len(siniflar) == 2 and katsayi_matrisi.shape[0] == 1:
        sinif_katsayilari = [
            (siniflar[0], -katsayi_matrisi[0]),
            (siniflar[1], katsayi_matrisi[0]),
        ]
    else:
        sinif_katsayilari = [
            (sinif, katsayi_matrisi[sinif_indeksi])
            for sinif_indeksi, sinif in enumerate(siniflar)
        ]

    for sinif, katsayilar in sinif_katsayilari:
        en_iyi_indeksler = katsayilar.argsort()[-adet:][::-1]
        for indeks in en_iyi_indeksler:
            kayitlar.append(
                {
                    "sinif": sinif,
                    "kelime": kelimeler[indeks],
                    "etki": float(katsayilar[indeks]),
                }
            )

    return pd.DataFrame(kayitlar)
