# Deneme Kayıtları

Raporun "Veri ve Yöntem" ve "Bulgular" bölümlerinde öğrenme oranı seçiminin gerekçesi için kullanılır.

## 8 Aralık 2026: ModernBERT-base öğrenme oranı denemesi (Colab, T4 GPU)

| Öğrenme oranı | Epoch | Doğrulama macro F1 | Doğrulama doğruluk | Eğitim süresi | Durum |
|---|---|---|---|---|---|
| 2e-5 | 2 | 0,9526 | 0,9526 | yaklaşık 2 saat (7.275 sn) | Tamamlandı |
| 5e-5 | 2 | – | – | – | Yaklaşık %22'de Colab bağlantısı koptu (ücretsiz GPU süresi doldu) |

**Karar:** Ücretsiz Colab GPU süresi model başına yalnızca bir tam eğitime yetiyor. Bu nedenle
üç BERT modeli de aynı öğrenme oranıyla (2e-5) eğitilir. Bu değer:

* BERT ince ayarında önerilen aralıktadır (Devlin vd., 2019: 2e-5, 3e-5, 5e-5; Sun vd., 2019),
* bu çalışmadaki denemede ModernBERT için doğrulama kümesinde 0,9526 macro F1 vermiştir.

Bütün modeller için aynı değerin kullanılması karşılaştırmayı adil kılar. Her modelde en iyi epoch
doğrulama kümesine göre seçilir (`load_best_model_at_end`). Hiperparametre araması klasik
modellerde GridSearchCV ve 5 katlı çapraz doğrulamayla yapılmıştır (`src/baselines.py`).
Daha fazla GPU süresi olduğunda `python -m src.train_bert --dil en --lr-arama` ile 2e-5 ve 5e-5
değerleri doğrulama kümesinde karşılaştırılabilir.
