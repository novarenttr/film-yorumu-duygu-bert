# Film Yorumlarında Duygu Analizi: Üç Güncel BERT Modelinin Karşılaştırılması

Yapay Zekâ ve Makine Öğrenmesi dönem projesi. 25.000 olumlu ve olumsuz film yorumu üzerinde
**üç güncel BERT tabanlı model** ile **üç klasik yöntem** aynı koşullarda eğitilip karşılaştırılır.
Sonuçlar, teknik bilgisi olmayan bir kullanıcının da kullanabileceği bir web arayüzüyle sunulur.

## Veri

**Stanford Large Movie Review Dataset (IMDb)**, Maas vd. (2011):
<https://ai.stanford.edu/~amaas/data/sentiment/>. Veri kümesi araştırma amaçlı serbestçe
kullanılabilir; kullananlardan Maas vd. (2011) makalesine atıf yapmaları istenir.
Bu projede IMDb'nin eğitim bölümündeki **25.000 yorum** (12.500 olumlu, 12.500 olumsuz) kullanılır
ve %70/%15/%15 oranında eğitim, doğrulama ve test kümelerine ayrılır. Her yorumun 1-10 arası IMDb
puanı da dosya adından okunur (olumsuz: 1-4, olumlu: 7-10).

```bash
wget -P data/raw https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz
python -m src.data --girdi data/raw/aclImdb_v1.tar.gz
```

## Katkı türü: Bilimsel katkı

Çalışma, aynı problem için birden çok yöntemi **aynı koşullarda** karşılaştırır ve Pang, Lee ve
Vaithyanathan'ın (2002) film yorumlarında duygu sınıflandırması çalışmasını güncel transformer
modelleriyle yeniden sınar.

| | Pang vd. (2002) | Bu çalışma |
|---|---|---|
| Problem | Film yorumlarında olumlu/olumsuz sınıflandırma | Aynı |
| Veri | 1.400 IMDb yorumu | 25.000 yorum |
| Yöntem | Kelime torbası + NB, MaxEnt, SVM | TF-IDF + NB, LR, SVM **ve** 3 güncel BERT modeli |
| Doğrulama | 3 katlı çapraz doğrulama | Sabit eğitim/doğrulama/test bölmesi + 5 katlı CV + bootstrap güven aralığı + McNemar testi |
| Ek | – | Hız/maliyet karşılaştırması, hata analizi, arayüz |

**İzlenebilir gösterge:** test kümesindeki macro F1 farkı, bu farkın %95 güven aralığı ve McNemar
p değeri; ayrıca 1000 yorum başına çıkarım süresi.

## Karşılaştırılan modeller

Verinin diline göre `--dil en` ya da `--dil tr` seçilir.

| Dil | Model | Yıl | Neden seçildi |
|---|---|---|---|
| İngilizce | [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) | 2024 | BERT mimarisinin modern yenilemesi (RoPE, GeGLU, 8192 bağlam) |
| İngilizce | [Ettin-Encoder-150M](https://huggingface.co/jhu-clsp/ettin-encoder-150m) | 2025 | Açık veriyle eğitilmiş en yeni kodlayıcı ailelerinden |
| İngilizce | [DeBERTa-v3-base](https://huggingface.co/microsoft/deberta-v3-base) | 2023 | Sınıflandırmada güçlü, yerleşik referans model |
| Türkçe | BERTurk-base | 2020 | Türkçe için yaygın referans |
| Türkçe | TabiBERT | 2025 | Türkçe için ModernBERT mimarili model |
| Türkçe | mmBERT-base | 2025 | Çok dilli modern kodlayıcı |

Klasik temel modeller: TF-IDF + Lojistik Regresyon, TF-IDF + Naive Bayes, TF-IDF + Doğrusal SVM.

## Hocanın ölçütleri ve projedeki karşılıkları

| Ölçüt | Projede nerede |
|---|---|
| Veri kaynağı, ön işleme, eksik/aykırı değer, metin temizleme | `src/data.py`, `results/metrics/veri_raporu.json` |
| En az 3 EDA grafiği | `src/eda.py` → 6 grafik (`results/figures/eda_*.png`) |
| Accuracy, macro F1, sınıf bazında Precision/Recall, confusion matrix, ROC AUC | `src/metrics.py`, `results/karsilastirma.csv` |
| Eğitim/doğrulama/test ayrımı ve çapraz doğrulama | Tabakalı %70/%15/%15 bölme; klasik modellerde 5 katlı CV |
| Hiperparametre ayarı | Klasik modellerde GridSearchCV, BERT'lerde öğrenme oranı araması |
| Klasik yöntem ile transformer karşılaştırması | `src/compare.py` |
| Elle etiketlenmiş 200 yorumluk altın standart (gold) küme | `src/gold.py` (IMDb test bölümünden, eğitimde hiç kullanılmamış yorumlar) |
| Hatalı sınıflandırılan örneklerin incelenmesi | `results/hata_analizi/` |
| Karar/eylem önerileri ve sınırlılıklar | Arayüzde "Karar önerileri" sekmesi |
| Kullanıcı girdi verebilen, dosya yükleyebilen arayüz | `app/app.py` (Streamlit) |
| requirements.txt ve sabit random_state | `requirements.txt`, `src/config.py` (`RANDOM_STATE = 42`) |

## Klasör yapısı

```
├── app/app.py                 Streamlit web arayüzü
├── src/
│   ├── config.py              Ortak ayarlar ve model listesi
│   ├── data.py                Temizleme ve bölme
│   ├── eda.py                 Keşifsel veri analizi grafikleri
│   ├── baselines.py           TF-IDF + klasik modeller
│   ├── train_bert.py          BERT modellerinin ince ayarı
│   ├── metrics.py             Ortak metrikler
│   ├── compare.py             Karşılaştırma, istatistiksel testler, hata analizi
│   └── predict.py             Arayüz için tahmin
├── notebooks/colab_egitim.ipynb   Bütün deneyleri Colab GPU'da çalıştırır
├── notebooks/colab_site.ipynb     Eğitim yapmadan geçici siteyi açar
├── notebooks/kaggle_egitim.ipynb  Kaggle'da arka planda eğitim
├── docs/rapor_iskeleti.md     Proje raporu iskeleti
├── data/raw/                  Ham veri buraya konur (depoya yüklenmez)
├── models/                    Eğitilmiş modeller (depoya yüklenmez)
└── results/                   Metrikler, grafikler, hata analizi
```

## Kurulum ve çalıştırma

### A. Deneyler (Google Colab, önerilen)
Defter, her oturumda **bir BERT modeli** eğitilecek şekilde hazırlanmıştır. Bütün sonuçlar Google
Drive'daki `MyDrive/film-duygu-bert` klasörüne kaydedilir, böylece sonraki gün kalınan yerden devam edilir.

1. [Defteri Colab'da açın](https://colab.research.google.com/github/novarenttr/film-yorumu-duygu-bert/blob/main/notebooks/colab_egitim.ipynb).
2. `Çalışma zamanı > Çalışma zamanı türünü değiştir > T4 GPU` seçin.
3. 2. adımdaki `MODEL` değerini yazın: 1. gün `modernbert`, 2. gün `ettin`, 3. gün `deberta`.
4. `Çalışma zamanı > Tümünü çalıştır` deyin, Drive iznini verin. Biten adımlar otomatik atlanır.

### A2. Kaggle (Colab GPU süresi bittiğinde)
Kaggle haftada yaklaşık 30 saat ücretsiz GPU verir ve defteri arka planda çalıştırır.
`notebooks/kaggle_egitim.ipynb` dosyasını Kaggle'a yükleyin, sağ panelde Accelerator = GPU T4 x2
ve Internet = On seçin, `Save Version > Save & Run All` deyin. Bittiğinde `ciktilar.zip`
Output bölümünden indirilir.

### B. Kendi bilgisayarınızda
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.data --girdi data/raw/aclImdb_v1.tar.gz   # temizleme ve bölme
python -m src.eda                                  # grafikler
python -m src.baselines                            # klasik modeller
python -m src.train_bert --dil en                  # 3 BERT modeli (GPU gerekir)
python -m src.compare                              # karşılaştırma ve hata analizi
```

### C. Arayüz
```bash
streamlit run app/app.py
```
Tarayıcıda açılan sayfada tek bir yorum yazılabilir, CSV/Excel dosyası yüklenebilir, modellerin
karşılaştırması ve karar önerileri görülebilir.

### D. Geçici site (sunum ve ödev teslimi için)
Kalıcı bir sunucu gerekmez. Site Google Colab'da çalışır ve Cloudflare'in ücretsiz, hesapsız
geçici tüneliyle herkesin açabileceği bir adres alır (`https://...trycloudflare.com`).

1. Eğitim defteri bütün çıktıları zaten Google Drive'a kaydeder.
2. Sunum günü `notebooks/colab_site.ipynb` defterini Colab'da açın ve hücreleri sırayla çalıştırın.
3. Son hücre `SİTE ADRESİ: https://....trycloudflare.com` yazar; bu adresi tarayıcıda açın ya da hocayla paylaşın.
4. Colab sekmesi açık kaldığı sürece site çalışır. Sekmeyi kapatınca site de kapanır; hiçbir yerde kalıcı bir şey bırakmaz.

## Tekrarlanabilirlik
* Bütün rastgelelik `RANDOM_STATE = 42` ile sabitlenmiştir (bölme, CV, model tohumları).
* Bütün BERT modelleri aynı bölme, aynı `MAX_LEN = 512`, aynı batch boyutu, aynı epoch sayısı ve
  aynı öğrenme oranı ızgarasıyla eğitilir.
* Test kümesi yalnızca son değerlendirmede kullanılır; model seçimi doğrulama kümesiyle yapılır.

## Kaynakça
Kaynakların tamamı `docs/rapor_iskeleti.md` dosyasındadır.
