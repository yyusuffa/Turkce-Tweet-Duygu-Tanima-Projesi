from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.ayarlar import RASTGELE_DURUM
from src.ozellik_secimi import ozellik_secicileri_olustur


def modelleri_olustur() -> dict:
    return {
        "lojistik_regresyon": LogisticRegression(
            max_iter=1500,
            class_weight="balanced",
            random_state=RASTGELE_DURUM,
        ),
        "naive_bayes": MultinomialNB(alpha=0.4),
        "lineer_svm": CalibratedClassifierCV(
            estimator=LinearSVC(class_weight="balanced", random_state=RASTGELE_DURUM),
            cv=3,
        ),
    }


def boru_hatti_olustur(ozellik_secici, model) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "ozellikler",
                FeatureUnion(
                    [
                        (
                            "kelime_tfidf",
                            TfidfVectorizer(
                                analyzer="word",
                                ngram_range=(1, 2),
                                min_df=2,
                                max_df=0.95,
                                sublinear_tf=True,
                            ),
                        ),
                        (
                            "karakter_tfidf",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                min_df=2,
                                max_features=9000,
                                sublinear_tf=True,
                            ),
                        ),
                    ]
                ),
            ),
            ("ozellik_secimi", ozellik_secici),
            ("model", model),
        ]
    )


def tum_deneyleri_olustur() -> dict:
    deneyler = {}
    for secici_adi, secici in ozellik_secicileri_olustur().items():
        for model_adi, model in modelleri_olustur().items():
            deney_adi = f"{secici_adi}__{model_adi}"
            deneyler[deney_adi] = boru_hatti_olustur(secici, model)
    return deneyler
