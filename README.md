# Turkce Tweet Duygu Tanima Projesi

Bu proje, Turkce tweet metinlerinden duygu sinifi tahmini yapmak icin hazirlanmis bir makine ogrenmesi calismasidir. Projede veri on isleme, ozellik cikarimi, ozellik secimi, model egitimi, model degerlendirme, hata analizi ve Streamlit ile canli tahmin arayuzu bulunur.

Kod icindeki dosya ve degisken adlari Turkce ama ozel karaktersiz yazilmistir. Ornek: `cozum`, `ozellik_secimi`, `egitim`, `dogrulama`.

## Veri Seti

Kullanilan veri seti:

https://huggingface.co/datasets/anilguven/turkish_tweet_emotion_dataset

Veri seti Turkce tweetlerden olusur ve duygu siniflandirma problemi icin kullanilir. Bu projede sinif adlari ozel karaktersiz Turkce hale getirilmistir:

- `korku`
- `mutluluk`
- `ofke`
- `saskinlik`
- `uzuntu`

## Proje Ozeti

Projede uygulanan ana adimlar:

- Veri on isleme
- Aykiri deger / uzunluk analizi
- TF-IDF ile ozellik cikarimi
- 3 farkli ozellik secimi yontemi
- 3 farkli makine ogrenmesi modeli
- Egitim, dogrulama ve test ayrimi
- Accuracy, precision, recall ve F1 metrikleri
- Karisiklik matrisi
- ROC ve recall grafikleri
- Yanlis tahmin analizi
- Model aciklanabilirligi
- Streamlit ile canli tahmin arayuzu

## Kullanilan Yontemler

Ozellik cikarimi:

- Kelime TF-IDF
- Karakter n-gram TF-IDF

Ozellik secimi:

- Ki-kare
- ANOVA F testi
- Lojistik regresyon tabanli model secimi

Modeller:

- Lojistik regresyon
- Multinomial Naive Bayes
- Lineer SVM

Toplamda `3 ozellik secimi x 3 model = 9 deney` calistirilir.

## Klasor Yapisi

```text
makine_ogrenme_proje/
  app/
    streamlit_app.py
  data/
    ham/
      turkce_tweet_duygu.csv
    islenmis/
      temiz_tweet_duygu.csv
  modeller/
    en_iyi_model.joblib
  raporlar/
    grafikler/
    metrikler.csv
    model_ozeti.json
    model_aciklamasi.csv
    yanlis_tahminler.csv
  src/
    ayarlar.py
    egit.py
    veri_yukleme.py
    metin_on_isleme.py
    modelleme.py
    ozellik_secimi.py
    degerlendirme.py
    aciklanabilirlik.py
    aykiri_deger_analizi.py
```

## Kurulum

Projeyi bilgisayara indirdikten sonra terminali proje klasorunde acin.

```powershell
cd C:\Users\yalim\Desktop\makine_ogrenme_proje
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

MacOS veya Linux icin sanal ortami aktif etme komutu:

```bash
source .venv/bin/activate
```

## Veri Dosyasini Hazirlama

CSV dosyasi su konumda olmalidir:

```text
data/ham/turkce_tweet_duygu.csv
```

CSV dosyasinda metin ve duygu kolonlari bulunmalidir.

Desteklenen metin kolon adlari:

```text
metin, tweet, text, content, sentence, yorum
```

Desteklenen etiket kolon adlari:

```text
duygu, etiket, emotion, label, class, sinif
```

Ornek veri formati:

```csv
metin,duygu
"Bugun cok mutluyum",mutluluk
"Bu durum beni uzdu",uzuntu
```

## Model Egitimi

Modeli egitmek icin:

```powershell
python -m src.egit
```

Farkli bir veri dosyasi kullanmak icin:

```powershell
python -m src.egit --veri "C:\veri\dosya.csv"
```

Egitim sonunda en iyi model dogrulama F1 skoruna gore secilir ve su dosyaya kaydedilir:

```text
modeller/en_iyi_model.joblib
```

## Uretilen Raporlar

Egitimden sonra olusan baslica raporlar:

```text
raporlar/metrikler.csv
raporlar/model_ozeti.json
raporlar/siniflandirma_raporu_test.txt
raporlar/model_aciklamasi.csv
raporlar/yanlis_tahminler.csv
raporlar/uzunluk_analizi_tum_veri.csv
raporlar/aykiri_uzunluklar.csv
raporlar/sinif_bazli_uzunluk_ozeti.csv
raporlar/grafikler/karisiklik_matrisi_test.png
raporlar/grafikler/roc_egitim.png
raporlar/grafikler/roc_dogrulama.png
raporlar/grafikler/recall_egitim.png
raporlar/grafikler/recall_dogrulama.png
```

## Streamlit Uygulamasini Calistirma

Model egitildikten sonra uygulamayi baslatmak icin:

```powershell
streamlit run app\streamlit_app.py
```

Tarayicida acilan ekrana bir tweet yazilarak duygu tahmini alinabilir.

## GitHub Icin Not

Bu projede `.gitignore` dosyasi veri, model ve otomatik uretilen rapor dosyalarini varsayilan olarak disarida birakir. Bunun sebebi, bu dosyalarin tekrar uretilebilir ve bazi durumlarda buyuk boyutlu olmasidir.

GitHub'a yuklemeden once genellikle su dosyalar yuklenir:

- `src/`
- `app/`
- `requirements.txt`
- `README.md`
- `.gitignore`

Veri seti icin README icindeki Hugging Face linki kullanilabilir. Model ve rapor dosyalari ise `python -m src.egit` komutu ile yeniden uretilebilir.

## GitHub'a Yukleme Ornegi

```powershell
git init
git add .
git commit -m "Ilk proje surumu"
git branch -M main
git remote add origin https://github.com/kullanici-adi/depo-adi.git
git push -u origin main
```

## Sunumda Anlatilacak Kisa Akis

1. Problem: Turkce tweetlerden duygu tanima.
2. Veri seti: Hugging Face uzerindeki Turkce tweet duygu veri seti.
3. On isleme: URL, kullanici adi, sembol, tekrar ve bos kayit temizligi.
4. Aykiri deger analizi: tweet uzunluklari IQR yontemiyle incelendi.
5. Ozellik cikarimi: kelime TF-IDF ve karakter n-gram TF-IDF.
6. Ozellik secimi: ki-kare, ANOVA F testi, model tabanli secim.
7. Modelleme: lojistik regresyon, naive bayes, lineer SVM.
8. Degerlendirme: egitim, dogrulama ve test metrikleri.
9. Hata analizi: yanlis tahminler ve model aciklamasi incelendi.
10. Canliya alma: Streamlit arayuzu ile tahmin yapildi.
