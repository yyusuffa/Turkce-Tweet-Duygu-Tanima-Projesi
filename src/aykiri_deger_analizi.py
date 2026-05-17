from pathlib import Path

import pandas as pd


def uzunluk_analizi_uret(veri: pd.DataFrame, rapor_dizin: Path) -> dict:
    rapor_dizin.mkdir(parents=True, exist_ok=True)

    analiz_verisi = veri.copy()
    analiz_verisi["metin_uzunlugu"] = analiz_verisi["metin"].str.len()
    analiz_verisi["kelime_sayisi"] = analiz_verisi["metin"].str.split().str.len()

    q1 = analiz_verisi["metin_uzunlugu"].quantile(0.25)
    q3 = analiz_verisi["metin_uzunlugu"].quantile(0.75)
    iqr = q3 - q1
    alt_sinir = max(1, int(q1 - 1.5 * iqr))
    ust_sinir = int(q3 + 1.5 * iqr)

    aykiri_veri = analiz_verisi[
        (analiz_verisi["metin_uzunlugu"] < alt_sinir)
        | (analiz_verisi["metin_uzunlugu"] > ust_sinir)
    ].copy()

    sinif_ozeti = (
        analiz_verisi.groupby("duygu")
        .agg(
            kayit_sayisi=("metin", "count"),
            ortalama_uzunluk=("metin_uzunlugu", "mean"),
            medyan_uzunluk=("metin_uzunlugu", "median"),
            min_uzunluk=("metin_uzunlugu", "min"),
            max_uzunluk=("metin_uzunlugu", "max"),
            ortalama_kelime=("kelime_sayisi", "mean"),
        )
        .reset_index()
    )

    genel_ozet = {
        "kayit_sayisi": int(len(analiz_verisi)),
        "ortalama_uzunluk": float(analiz_verisi["metin_uzunlugu"].mean()),
        "medyan_uzunluk": float(analiz_verisi["metin_uzunlugu"].median()),
        "min_uzunluk": int(analiz_verisi["metin_uzunlugu"].min()),
        "max_uzunluk": int(analiz_verisi["metin_uzunlugu"].max()),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "alt_sinir": int(alt_sinir),
        "ust_sinir": int(ust_sinir),
        "aykiri_kayit_sayisi": int(len(aykiri_veri)),
    }

    analiz_verisi.to_csv(rapor_dizin / "uzunluk_analizi_tum_veri.csv", index=False, encoding="utf-8-sig")
    aykiri_veri.to_csv(rapor_dizin / "aykiri_uzunluklar.csv", index=False, encoding="utf-8-sig")
    sinif_ozeti.to_csv(rapor_dizin / "sinif_bazli_uzunluk_ozeti.csv", index=False, encoding="utf-8-sig")

    return genel_ozet
