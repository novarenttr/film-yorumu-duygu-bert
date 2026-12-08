# Proje Raporu İskeleti

Bu iskelet, hocanın istediği bölüm yapısını izler. Rapor Word'de, AKÜ SBE Tez Yazım Kılavuzu (2023)
biçim kurallarına göre yazılır: A4; kenar boşlukları üst-alt 2,5 cm, sol-sağ 3 cm; Times New Roman
12 punto; metin 1,5 satır aralığı (özet, abstract, içindekiler, listeler ve kaynakça tek satır);
iki yana yaslı, ilk satır 1,25 cm girinti, paragraf öncesi/sonrası 6 nk; ondalık numaralı başlıklar,
her ana bölüm yeni sayfada; tablo/şekil numarası ve başlığı üstte ortalı ("**Tablo 1.**" koyu,
başlık 11 punto normal), kaynak bilgisi altta ortalı; ön bölümde küçük Roma, Giriş'ten itibaren
Arap rakamıyla alt orta sayfa numarası.

---

## Ön bölüm
Kapak · Özet (en fazla 1 sayfa, en fazla 5 anahtar kelime, atıf/tablo/formül yok) · Abstract ·
İçindekiler · Tablolar listesi · Şekiller listesi · Kısaltmalar (BERT, CV, EDA, F1, LR, NB, ROC AUC,
SVM, TF-IDF)

Anahtar kelimeler önerisi: duygu analizi, BERT, ModernBERT, film yorumları, metin sınıflandırma.

## 1. Giriş
* **Problem:** Film yorumlarının sayısı elle okunamayacak kadar fazla; yapımcı, dağıtıcı ve
  yayın platformlarının izleyici tepkisini hızlı ölçmesi gerekiyor.
* **Amaç:** Üç güncel BERT tabanlı modeli ve klasik yöntemleri aynı veri ve aynı koşullarda
  karşılaştırmak; en uygun modeli bir arayüzle kullanıma sunmak.
* **Hedef kullanıcı:** Film dağıtım/pazarlama ekipleri, yayın platformları, bu alanda model seçecek
  araştırmacılar.
* **Katkı türü: bilimsel.** Pang, Lee ve Vaithyanathan (2002) çalışmasının yöntemi güncel modellerle
  yeniden sınanmaktadır. Aynı olan: problem, ikili etiket, klasik algoritmalar. Farklı olan: daha
  büyük veri, 2023-2025 tarihli transformer modelleri, bootstrap güven aralığı ve McNemar testi,
  hız/maliyet ölçümü.
* **Gösterge:** macro F1 farkı, %95 güven aralığı, McNemar p değeri, 1000 yorum başına süre.

## 2. İlgili Çalışmalar
* Pang, Lee ve Vaithyanathan (2002): kelime torbasıyla NB, MaxEnt, SVM; film yorumlarında ilk
  kapsamlı makine öğrenmesi çalışması.
* Maas vd. (2011): 50.000 yorumluk IMDb veri kümesi ve kelime vektörleri.
* Devlin vd. (2019): BERT ve ince ayar yaklaşımı.
* Sun vd. (2019): BERT'in metin sınıflandırmada ince ayarı; uzun metinlerde kesme stratejileri.
* He, Gao ve Chen (2023): DeBERTa-v3.
* Warner vd. (2024): ModernBERT.
* Weller vd. (2025): Ettin kodlayıcı ailesi.
* (Türkçe veri kullanılırsa: Schweter, 2020; Marone vd., 2025; Türker vd., 2025.)

## 3. Veri ve Yöntem
### 3.1. Veri kaynağı ve kullanım izni
Stanford Large Movie Review Dataset (Maas vd., 2011), https://ai.stanford.edu/~amaas/data/sentiment/. IMDb eğitim bölümündeki 25.000 yorum (12.500 olumlu, 12.500 olumsuz); sütunlar: metin, etiket, IMDb puanı (1-4 olumsuz, 7-10 olumlu). Araştırma amaçlı serbest kullanım, Maas vd. (2011) atfı koşuluyla. Ayrıntılı sayılar: `results/metrics/veri_raporu.json`.
### 3.2. Ön işleme
HTML etiketi ve URL temizliği; eksik değer; 3 kelimeden kısa yorumlar; yinelenen yorumların
atılması (veri sızıntısını önlemek için). BERT için noktalama ve büyük harfin neden korunduğu.
### 3.3. Keşifsel veri analizi
`eda_1` … `eda_5` grafikleri ve yorumları (sınıf dengesi, uzunluk dağılımı, aykırı uzun yorumlar,
ayırt edici kelimeler, 512 token sınırının kapsamı).
### 3.4. Seçilen algoritmalar ve gerekçesi
Klasik: TF-IDF (1-2 gram) + LR / NB / SVM. Transformer: 3 model ve seçim gerekçesi (farklı
mimari kuşakları: yerleşik referans, 2024 yenilemesi, 2025 açık veri).
### 3.5. Doğrulama düzeni
%70/%15/%15 tabakalı bölme; klasiklerde 5 katlı CV + GridSearchCV; BERT'lerde doğrulama kümesine
göre öğrenme oranı seçimi; test kümesine yalnızca bir kez bakılması; `random_state = 42`.

## 4. Bulgular
* **Tablo:** `results/karsilastirma.csv` (Accuracy, macro F1, %95 GA, ROC AUC, sınıf bazında P/R,
  süre, parametre sayısı).
* **Tablo:** `results/mcnemar.csv`.
* **Şekiller:** `k_1_basarim`, `k_2_karisiklik`, `k_3_roc`, `k_4_hiz_basarim`, `k_5_uzunluk_hata`.
* **Hata analizi:** `results/hata_analizi/` altındaki örneklerden 5-10 tanesinin yorumlanması
  (ironi, karışık duygu, uzun yorum, olumsuzlama).

## 5. Arayüz
Beş sekmenin ekran görüntüleri ve kullanım akışı: tek yorum → toplu analiz (dosya yükleme ve
indirme) → model karşılaştırması → veri ve hata analizi → karar önerileri. Hata mesajları
(boş metin, yanlış dosya, model yok) örnekleri.

## 6. Sonuç ve Öneriler
En az 3 somut karar/eylem önerisi (arayüzdeki "Karar önerileri" sekmesi taslak olarak kullanılabilir)
ve sınırlılıklar (yalnızca iki sınıf, alan bağımlılığı, ironi, 512 token sınırı, tek tohum değeri).

## Kaynakça
Kaynakçayı teslimden önce her kaynağın asıl sayfasıyla karşılaştırarak kontrol edin.

Devlin, J., Chang, M.-W., Lee, K. ve Toutanova, K. (2019). BERT: Pre-training of deep bidirectional
transformers for language understanding. *Proceedings of NAACL-HLT 2019*, 4171-4186.

Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification
learning algorithms. *Neural Computation*, 10(7), 1895-1923.

He, P., Gao, J. ve Chen, W. (2023). DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training
with gradient-disentangled embedding sharing. *International Conference on Learning Representations
(ICLR 2023)*.

Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y. ve Potts, C. (2011). Learning word
vectors for sentiment analysis. *Proceedings of ACL-HLT 2011*, 142-150.

Marone, M. vd. (2025). mmBERT: A modern multilingual encoder with annealed language learning.
arXiv:2509.06888.

Pang, B., Lee, L. ve Vaithyanathan, S. (2002). Thumbs up? Sentiment classification using machine
learning techniques. *Proceedings of EMNLP 2002*, 79-86.

Schweter, S. (2020). BERTurk: BERT models for Turkish. Zenodo. https://doi.org/10.5281/zenodo.3770924

Sun, C., Qiu, X., Xu, Y. ve Huang, X. (2019). How to fine-tune BERT for text classification?
*China National Conference on Chinese Computational Linguistics (CCL 2019)*, 194-206.

Türker, M., Kızıloğlu, A. E., Güngör, O. ve Üsküdarlı, S. (2025). TabiBERT: A large-scale ModernBERT
foundation model and a unified benchmark for Turkish. arXiv:2512.23065.

Warner, B., Chaffin, A., Clavié, B., Weller, O., Hallström, O., Taghadouini, S. vd. (2024). Smarter,
better, faster, longer: A modern bidirectional encoder for fast, memory efficient, and long context
finetuning and inference. arXiv:2412.13663.

Weller, O. vd. (2025). Seq vs seq: An open suite of paired encoders and decoders. arXiv:2507.11412.
