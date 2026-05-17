import re
import unicodedata


URL_DESENI = re.compile(r"https?://\S+|www\.\S+")
KULLANICI_DESENI = re.compile(r"@\w+")
TEKRARLI_BOSLUK_DESENI = re.compile(r"\s+")


def harf_ve_bosluklari_koru(metin: str) -> str:
    return "".join(karakter if karakter.isalpha() or karakter.isspace() else " " for karakter in metin)


def metni_temizle(metin: object) -> str:
    """Tweet metnini model egitimine uygun, sade bir bicime getirir."""
    if metin is None:
        return ""

    temiz_metin = str(metin).lower()
    temiz_metin = unicodedata.normalize("NFKC", temiz_metin)
    temiz_metin = URL_DESENI.sub(" ", temiz_metin)
    temiz_metin = KULLANICI_DESENI.sub(" ", temiz_metin)
    temiz_metin = temiz_metin.replace("#", " ")
    temiz_metin = harf_ve_bosluklari_koru(temiz_metin)
    temiz_metin = TEKRARLI_BOSLUK_DESENI.sub(" ", temiz_metin)
    return temiz_metin.strip()
