"""3. adım (b): Üç BERT tabanlı modelin aynı koşullarda ince ayarı.

GPU gerekir (Google Colab ücretsiz T4 yeterlidir; bkz. notebooks/colab_egitim.ipynb).

Kullanım:
    python -m src.train_bert --dil en                    # 3 modelin hepsi
    python -m src.train_bert --dil en --model modernbert # tek model
    python -m src.train_bert --dil en --lr-arama         # öğrenme oranı araması (uzun)

Adil karşılaştırma için her model:
    - aynı eğitim / doğrulama / test bölmesini,
    - aynı MAX_LEN, batch boyutu, epoch sayısı ve tohum değerini,
    - aynı öğrenme oranını (config.LR_GRID) kullanır.
En iyi epoch DOĞRULAMA kümesindeki macro F1'e göre seçilir; test kümesi
yalnızca en sonda, seçilen model için bir kez kullanılır.
CKPT_DIR ortam değişkeni verilirse bağlantı koptuğunda eğitim kaldığı yerden sürer.
"""
import argparse
import gc
import inspect
import math
import os
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import SequentialSampler
from datasets import Dataset
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments,
                          set_seed)

from src import config
from src.data import load_split
from src.metrics import save_results


def tokenize_df(df, tok):
    ds = Dataset.from_pandas(df[["text", "label"]].rename(columns={"label": "labels"}))
    return ds.map(lambda b: tok(b["text"], truncation=True, max_length=config.MAX_LEN),
                  batched=True, remove_columns=["text"])


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    return {"accuracy": float((preds == labels).mean()),
            "macro_f1": float(f1_score(labels, preds, average="macro"))}


def softmax_pos(logits):
    e = np.exp(logits - logits.max(-1, keepdims=True))
    return (e / e.sum(-1, keepdims=True))[:, 1]


def ckpt_root() -> Path:
    """Ara kayıtların (checkpoint) klasörü.

    CKPT_DIR ortam değişkeni verilirse (ör. Google Drive'da bir klasör) her epoch
    sonundaki kayıt oraya yazılır; Colab bağlantısı koparsa eğitim aynı komutla
    kaldığı yerden devam eder. Verilmezse yerel geçici klasör kullanılır.
    """
    root = Path(os.environ.get("CKPT_DIR", tempfile.gettempdir()))
    root.mkdir(parents=True, exist_ok=True)
    return root


def make_training_args(**kw):
    """transformers sürümleri arasında değişen parametre adlarını uyumlu hâle getirir."""
    params = set(inspect.signature(TrainingArguments.__init__).parameters)
    # Uzunluğa göre gruplama: eski sürümde group_by_length, yenide train_sampling_strategy
    if kw.get("group_by_length") and "group_by_length" not in params and "train_sampling_strategy" in params:
        kw.pop("group_by_length")
        kw["train_sampling_strategy"] = "group_by_length"
    if "eval_strategy" not in params and "evaluation_strategy" in params:
        kw["evaluation_strategy"] = kw.pop("eval_strategy")
    dropped = [k for k in kw if k not in params]
    if dropped:
        print("Bu transformers sürümünde olmayan ayarlar atlandı:", dropped)
    return TrainingArguments(**{k: v for k, v in kw.items() if k in params})


def _checkpoint_bozuk(out_dir) -> bool:
    """Ara kayıttaki eğitim günlüğünde NaN kayıp varsa True (oradan devam etmek anlamsız)."""
    for st in out_dir.glob("checkpoint-*/trainer_state.json"):
        hist = json.loads(st.read_text(encoding="utf-8")).get("log_history", [])
        for r in hist:
            for k in ("loss", "eval_loss", "grad_norm"):
                v = r.get(k)
                if v is not None and not math.isfinite(float(v)):
                    return True
    return False


def reinit_new_head(model, spec):
    """Ön eğitimli dosyada bulunmayan (yeni eklenen) sınıflandırma katmanlarını açıkça başlatır.

    Bazı transformers 5.x sürümlerinde DeBERTa-v3'ün yeni "pooler" ve "classifier" katmanları
    başlatılmadan (rastgele bellek / NaN) kalabiliyor; bu da eğitimin ilk adımdan NaN vermesine
    yol açıyor. Bu katmanlar standart biçimde (normal dağılım, sapma 0,02) yeniden başlatılır.
    """
    std = getattr(model.config, "initializer_range", 0.02)
    names = spec.get("yeni_katmanlar", [])
    for name in names:
        mod = model.get_submodule(name)
        for sub in mod.modules():
            if isinstance(sub, torch.nn.Linear):
                torch.nn.init.normal_(sub.weight, mean=0.0, std=std)
                if sub.bias is not None:
                    torch.nn.init.zeros_(sub.bias)
    bad = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
    if bad:
        raise SystemExit(f"HATA: Yüklenen modelde geçersiz (NaN/sonsuz) ağırlıklar var: {bad[:5]}")
    print(f"  Ağırlık kontrolü tamam (yeniden başlatılan: {names or 'yok'})")


def train_one(key, spec, lr, train_ds, val_ds, tok, out_dir):
    set_seed(config.RANDOM_STATE)
    model = AutoModelForSequenceClassification.from_pretrained(
        spec["hf_id"], num_labels=2,
        id2label=config.LABEL_NAMES, label2id={v: k for k, v in config.LABEL_NAMES.items()},
        dtype=torch.float32)
    reinit_new_head(model, spec)
    # Eğitimden önce küçük bir deneme: kayıp sayı mı? (NaN ise eğitimi boşuna başlatma)
    probe = DataCollatorWithPadding(tok)([train_ds[i] for i in range(4)])
    with torch.no_grad():
        probe_loss = model(**probe).loss.item()
    print(f"  Başlangıç denemesi: kayıp={probe_loss:.4f}")
    if not math.isfinite(probe_loss):
        raise SystemExit("HATA: Model eğitim başlamadan NaN kayıp veriyor (yükleme/sözlük sorunu).")
    # Bazı modeller (DeBERTa-v3) yarım duyarlıkta kararsız: config'te "fp16": False ise tam duyarlık
    half_ok = spec.get("fp16", True)
    bf16 = half_ok and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    # Isınma adımı sayısı doğrudan hesaplanır (yeni transformers sürümlerinde
    # warmup_ratio parametresi kaldırıldı).
    total_steps = math.ceil(len(train_ds) / config.BATCH_SIZE) * config.EPOCHS  # etkin batch 16
    n_gpu = max(1, torch.cuda.device_count())
    args = make_training_args(
        output_dir=str(out_dir),
        learning_rate=lr,
        # Birden çok GPU varsa (ör. Kaggle T4 x2) etkin batch boyutu aynı kalsın diye bölünür
        per_device_train_batch_size=max(1, config.BATCH_SIZE // n_gpu // spec.get("grad_accum", 1)),
        gradient_accumulation_steps=spec.get("grad_accum", 1),
        max_grad_norm=1.0,
        logging_nan_inf_filter=False,  # kayıp NaN olursa günlükte açıkça görünsün
        per_device_eval_batch_size=max(1, config.BATCH_SIZE * 2 // n_gpu),
        num_train_epochs=config.EPOCHS,
        weight_decay=config.WEIGHT_DECAY,
        warmup_steps=int(config.WARMUP_RATIO * total_steps),
        lr_scheduler_type="linear",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        bf16=bf16,
        fp16=half_ok and torch.cuda.is_available() and not bf16,
        seed=config.RANDOM_STATE,
        data_seed=config.RANDOM_STATE,
        report_to="none",
        logging_steps=100,
        group_by_length=True,  # benzer uzunluktaki yorumlar aynı grupta: daha az dolgu, daha hızlı
    )
    trainer_kw = dict(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics)
    # Eski sürümlerde "tokenizer", yenilerde "processing_class" adı kullanılır
    tok_arg = "processing_class" if "processing_class" in inspect.signature(Trainer.__init__).parameters else "tokenizer"
    trainer = Trainer(**trainer_kw, **{tok_arg: tok})
    t0 = time.time()
    resume = any(out_dir.glob("checkpoint-*"))
    if resume and _checkpoint_bozuk(out_dir):
        print(f"  Önceki ara kayıt bozuk (NaN), siliniyor ve baştan başlanıyor: {out_dir}")
        shutil.rmtree(out_dir, ignore_errors=True)
        resume = False
    if resume:
        print(f"  Önceki ara kayıt bulundu, kaldığı yerden devam ediliyor: {out_dir}")
    trainer.train(resume_from_checkpoint=True if resume else None)
    train_time = time.time() - t0
    val_f1 = trainer.evaluate()["eval_macro_f1"]
    # Eğitim günlüğü (kayıp ve doğrulama değerleri) sorun incelemek için saklanır
    log_dir = config.RESULTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{key}_egitim_gunlugu.json").write_text(
        json.dumps(trainer.state.log_history, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return trainer, val_f1, train_time


def run(lang, only=None, wide=False):
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    grid = config.LR_GRID_GENIS if wide else config.LR_GRID
    specs = config.BERT_MODELS[lang]

    for key, spec in specs.items():
        if only and key not in only:
            continue
        print(f"\n===== {spec['ad']} ({spec['hf_id']}) =====")
        tok = AutoTokenizer.from_pretrained(spec["hf_id"])
        train_ds, val_ds, test_ds = (tokenize_df(d, tok) for d in (train, val, test))

        search, best = [], None
        for lr in grid:
            out_dir = ckpt_root() / f"_tmp_{key}_{lr}"
            trainer, val_f1, train_time = train_one(key, spec, lr, train_ds, val_ds, tok, out_dir)
            print(f"  lr={lr:g}  doğrulama macro F1={val_f1:.4f}")
            search.append({"lr": lr, "val_macro_f1": float(val_f1), "egitim_suresi_sn": round(train_time, 1)})
            if best is None or val_f1 > best[1]:
                best = (trainer, val_f1, lr, train_time)  # eskisi bellekten silinir
            del trainer
            gc.collect()
            torch.cuda.empty_cache()

        trainer, val_f1, lr, train_time = best
        # ÖNEMLİ: Yeni transformers sürümlerinde "group_by_length" ayarı tahmin sırasında da
        # yorumları uzunluğa göre karıştırır. Tahminlerin test tablosuyla aynı sırada
        # kalması için test kümesi sırayla (karıştırılmadan) okunur.
        trainer._get_eval_sampler = lambda ds: SequentialSampler(ds)
        t0 = time.time()
        logits = trainer.predict(test_ds).predictions
        infer_time = time.time() - t0
        prob = softmax_pos(logits)
        if not np.isfinite(prob).all():
            raise SystemExit(f"HATA: {spec['ad']} tahminlerinde NaN var (sayısal taşma). "
                             "Bu model için config.py'de \"fp16\": False ayarını deneyin.")
        test_acc = float(((prob >= 0.5).astype(int) == test["label"].values).mean())
        print(f"  Test doğruluğu: {test_acc:.4f} (doğrulama macro F1: {val_f1:.4f})")
        if test_acc < val_f1 - 0.15:
            print("  UYARI: Test sonucu doğrulamadan çok düşük; tahmin sırası bozuk olabilir!")

        final_dir = config.MODEL_DIR / key
        n_params = sum(p.numel() for p in trainer.model.parameters())
        # Ağırlıklar yarım duyarlıkla (float16) kaydedilir: dosya boyutu yarıya iner,
        # tahmin sonuçları pratikte değişmez. Arayüz yüklerken float32'ye çevirir.
        trainer.model.half().save_pretrained(str(final_dir))
        tok.save_pretrained(str(final_dir))
        for p in ckpt_root().glob(f"_tmp_{key}_*"):
            shutil.rmtree(p, ignore_errors=True)

        save_results(key, spec["ad"], "BERT tabanlı", test, prob, extra={
            "hf_id": spec["hf_id"], "yil": spec["yil"], "kaynak": spec["kaynak"],
            "secilen_lr": lr, "dogrulama_macro_f1": float(val_f1),
            "lr_aramasi": search,
            "egitim_suresi_sn": round(train_time, 1),
            "cikarim_suresi_1000_yorum_sn": round(1000 * infer_time / len(test), 3),
            "parametre_sayisi": int(n_params),
            "gpu": (f"{torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}"
                    if torch.cuda.is_available() else "CPU"),
        })
        with open(final_dir / "proje_bilgisi.json", "w", encoding="utf-8") as f:
            json.dump({"anahtar": key, **spec}, f, ensure_ascii=False, indent=2)
        del trainer
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dil", choices=["en", "tr"], required=True, help="Yorumların dili")
    ap.add_argument("--model", nargs="*", help="Yalnızca bu modeller (anahtar adları)")
    ap.add_argument("--lr-arama", action="store_true",
                    help="Birden çok öğrenme oranı dene (config.LR_GRID_GENIS); daha uzun sürer")
    ap.add_argument("--hizli", action="store_true", help="Eski seçenek; artık varsayılan davranış")
    a = ap.parse_args()
    run(a.dil, a.model, a.lr_arama)
