import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize


def metrikleri_hesapla(model, x, y, veri_adi: str) -> dict:
    tahmin = model.predict(x)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, tahmin, average="weighted", zero_division=0
    )
    return {
        "veri": veri_adi,
        "accuracy": accuracy_score(y, tahmin),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def metrikleri_kaydet(metrikler: list[dict], rapor_yolu: Path) -> pd.DataFrame:
    rapor_yolu.parent.mkdir(parents=True, exist_ok=True)
    tablo = pd.DataFrame(metrikler)
    tablo.to_csv(rapor_yolu, index=False)
    return tablo


def karisiklik_matrisi_ciz(model, x, y, siniflar: list[str], grafik_yolu: Path):
    tahmin = model.predict(x)
    matris = confusion_matrix(y, tahmin, labels=siniflar)
    plt.figure(figsize=(9, 7))
    sns.heatmap(matris, annot=True, fmt="d", cmap="Blues", xticklabels=siniflar, yticklabels=siniflar)
    plt.xlabel("Tahmin")
    plt.ylabel("Gercek")
    plt.tight_layout()
    plt.savefig(grafik_yolu, dpi=160)
    plt.close()


def siniflandirma_raporu_kaydet(model, x, y, rapor_yolu: Path):
    tahmin = model.predict(x)
    rapor = classification_report(y, tahmin, zero_division=0)
    rapor_yolu.write_text(rapor, encoding="utf-8")


def yanlis_tahminleri_kaydet(model, x, y, rapor_yolu: Path) -> pd.DataFrame:
    tahminler = model.predict(x)
    tablo = pd.DataFrame(
        {
            "metin": list(x),
            "gercek_duygu": list(y),
            "tahmin_duygu": tahminler,
        }
    )

    if hasattr(model, "predict_proba"):
        olasiliklar = model.predict_proba(x)
        tablo["tahmin_guveni"] = olasiliklar.max(axis=1)

    yanlislar = tablo[tablo["gercek_duygu"] != tablo["tahmin_duygu"]].copy()
    if "tahmin_guveni" in yanlislar.columns:
        yanlislar = yanlislar.sort_values("tahmin_guveni", ascending=False)

    yanlislar.to_csv(rapor_yolu, index=False, encoding="utf-8-sig")
    return yanlislar


def olasiliklari_al(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)
    raise ValueError("ROC ve recall grafigi icin model olasilik uretmelidir.")


def roc_grafigi_ciz(model, x, y, siniflar: list[str], grafik_yolu: Path, baslik: str):
    olasilik = olasiliklari_al(model, x)
    y_ikili = label_binarize(y, classes=siniflar)
    if len(siniflar) == 2 and y_ikili.shape[1] == 1:
        y_ikili = pd.concat(
            [1 - pd.Series(y_ikili.ravel()), pd.Series(y_ikili.ravel())],
            axis=1,
        ).to_numpy()

    plt.figure(figsize=(9, 7))
    for indeks, sinif in enumerate(siniflar):
        fpr, tpr, _ = roc_curve(y_ikili[:, indeks], olasilik[:, indeks])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{sinif} AUC={roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("Yanlis pozitif orani")
    plt.ylabel("Dogru pozitif orani")
    plt.title(baslik)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(grafik_yolu, dpi=160)
    plt.close()


def recall_grafigi_ciz(model, x, y, siniflar: list[str], grafik_yolu: Path, baslik: str):
    olasilik = olasiliklari_al(model, x)
    y_ikili = label_binarize(y, classes=siniflar)
    if len(siniflar) == 2 and y_ikili.shape[1] == 1:
        y_ikili = pd.concat(
            [1 - pd.Series(y_ikili.ravel()), pd.Series(y_ikili.ravel())],
            axis=1,
        ).to_numpy()

    plt.figure(figsize=(9, 7))
    for indeks, sinif in enumerate(siniflar):
        precision, recall, _ = precision_recall_curve(y_ikili[:, indeks], olasilik[:, indeks])
        plt.plot(recall, precision, label=sinif)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(baslik)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(grafik_yolu, dpi=160)
    plt.close()


def json_kaydet(veri: dict, yol: Path):
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(veri, ensure_ascii=False, indent=2), encoding="utf-8")
