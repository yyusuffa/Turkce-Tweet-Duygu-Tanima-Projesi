from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectFromModel, SelectKBest, chi2, f_classif
from sklearn.linear_model import LogisticRegression

from src.ayarlar import RASTGELE_DURUM


class DinamikSelectKBest(BaseEstimator, TransformerMixin):
    def __init__(self, skor_fonksiyonu=chi2, k=1000):
        self.skor_fonksiyonu = skor_fonksiyonu
        self.k = k

    def fit(self, x, y=None):
        secilecek_sayi = min(self.k, x.shape[1])
        self.secici_ = SelectKBest(score_func=self.skor_fonksiyonu, k=secilecek_sayi)
        self.secici_.fit(x, y)
        return self

    def transform(self, x):
        return self.secici_.transform(x)

    def get_support(self):
        return self.secici_.get_support()


def ozellik_secicileri_olustur() -> dict:
    return {
        "ki_kare": DinamikSelectKBest(skor_fonksiyonu=chi2, k=1200),
        "anova_f": DinamikSelectKBest(skor_fonksiyonu=f_classif, k=1200),
        "lojistik_model_tabanli": SelectFromModel(
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RASTGELE_DURUM,
            ),
            threshold="median",
        ),
    }
