"""Projenin tüm ortak ayarları.

Bütün betikler (veri hazırlama, temel modeller, BERT eğitimi, karşılaştırma,
arayüz) ayarlarını buradan okur. Böylece bütün modeller AYNI koşullarda
(aynı veri bölmesi, aynı tohum değeri, aynı en uzun dizi boyu) eğitilir ve
karşılaştırma adil olur.
"""
from pathlib import Path

# --- Klasörler -------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"           # kullanıcının verdiği ham dosya buraya
SPLIT_DIR = DATA_DIR / "processed"   # temizlenmiş eğitim/doğrulama/test bölmeleri
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
PRED_DIR = RESULTS_DIR / "predictions"
METRIC_DIR = RESULTS_DIR / "metrics"
MODEL_DIR = ROOT / "models"

for _d in (RAW_DIR, SPLIT_DIR, FIG_DIR, PRED_DIR, METRIC_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Tekrarlanabilirlik ----------------------------------------------------
RANDOM_STATE = 42

# Eğitim / doğrulama / test oranları (tabakalı bölme)
TEST_SIZE = 0.15
VAL_SIZE = 0.15

# Etiketler: 0 = olumsuz, 1 = olumlu
LABEL_NAMES = {0: "Olumsuz", 1: "Olumlu"}

# --- Karşılaştırılan BERT tabanlı modeller -----------------------------------
# Verinin diline göre "en" ya da "tr" seçilir (bkz. --dil parametresi).
# Her dil için birbirinden farklı yaklaşımları temsil eden üç güncel kodlayıcı
# (encoder) seçilmiştir.
BERT_MODELS = {
    "en": {
        "modernbert": {
            "hf_id": "answerdotai/ModernBERT-base",
            "ad": "ModernBERT-base",
            "yil": 2024,
            "kaynak": "Warner vd. (2024)",
            "aciklama": "BERT mimarisinin 2024 yenilemesi: RoPE konum kodlama, "
                         "GeGLU, yerel-küresel dikkat, 2 trilyon token, 8192 bağlam.",
        },
        "ettin": {
            "hf_id": "jhu-clsp/ettin-encoder-150m",
            "ad": "Ettin-Encoder-150M",
            "yil": 2025,
            "kaynak": "Weller vd. (2025)",
            "aciklama": "2025'te açık veriyle eğitilen, ModernBERT tarifini "
                         "geliştiren kodlayıcı ailesi; 150M parametreli sürüm.",
        },
        "deberta": {
            "hf_id": "microsoft/deberta-v3-base",
            "ad": "DeBERTa-v3-base",
            "yil": 2023,
            "kaynak": "He, Gao ve Chen (2023)",
            "aciklama": "Ayrık (disentangled) dikkat ve ELECTRA tarzı ön eğitim; "
                         "sınıflandırma görevlerinde uzun süredir güçlü bir referans.",
            # DeBERTa-v3 yarım duyarlıkta (fp16) taşma yapıp NaN üretiyor; tam duyarlıkla eğitilir
            "fp16": False,
            # Tam duyarlık daha çok bellek ister: GPU başına batch 4'e bölünür, gradyan
            # biriktirme ile etkin batch boyutu yine 16 kalır (diğer modellerle aynı koşul)
            "grad_accum": 2,
            # Ön eğitimli dosyada olmayan, sıfırdan başlatılan katmanlar
            "yeni_katmanlar": ["pooler", "classifier"],
        },
    },
    "tr": {
        "berturk": {
            "hf_id": "dbmdz/bert-base-turkish-cased",
            "ad": "BERTurk-base",
            "yil": 2020,
            "kaynak": "Schweter (2020)",
            "aciklama": "Türkçe için en yaygın kullanılan BERT; referans model.",
        },
        "tabibert": {
            "hf_id": "boun-tabilab/TabiBERT",  # Hugging Face kimliğini eğitimden önce doğrulayın
            "ad": "TabiBERT",
            "yil": 2025,
            "kaynak": "Türker vd. (2025)",
            "aciklama": "Türkçe için sıfırdan eğitilmiş ModernBERT mimarili model.",
        },
        "mmbert": {
            "hf_id": "jhu-clsp/mmBERT-base",
            "ad": "mmBERT-base",
            "yil": 2025,
            "kaynak": "Marone vd. (2025)",
            "aciklama": "1800'den fazla dilde eğitilmiş çok dilli modern kodlayıcı.",
        },
    },
}

# --- BERT ince ayar (fine-tuning) ortak ayarları ---------------------------
# Bütün modellere aynı bütçe verilir. Ücretsiz Colab GPU süresi sınırlı olduğu
# için varsayılan olarak tek öğrenme oranı (2e-5, BERT ince ayarında yaygın değer;
# Devlin vd., 2019) kullanılır. --lr-arama ile LR_GRID_GENIS ızgarası denenir ve
# en iyi değer doğrulama kümesine göre seçilir.
MAX_LEN = 512
BATCH_SIZE = 16
EPOCHS = 2
LR_GRID = [2e-5]
LR_GRID_GENIS = [2e-5, 5e-5]
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.06
