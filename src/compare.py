"""4. adım: Bütün modellerin aynı test kümesinde karşılaştırılması ve hata analizi.

Kullanım:
    python -m src.compare

Çıktılar:
    results/karsilastirma.csv / .md   - ana karşılaştırma tablosu
    results/mcnemar.csv               - model çiftleri arası anlamlılık testi
    results/hata_analizi/*.csv        - hatalı sınıflandırılan örnekler
    results/figures/k_*.png           - karşılaştırma grafikleri

Bilimsel katkıyı güçlendiren eklemeler:
    * Macro F1 için 1000 tekrarlı bootstrap ile %95 güven aralığı:
      iki modelin farkının rastlantı olup olmadığını gösterir.
    * McNemar testi: aynı test örneklerinde iki modelin hata yapma
      biçimleri istatistiksel olarak farklı mı?
    * Verimlilik: doğruluğun yanında çıkarım süresi ve parametre sayısı.
"""
import itertools
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_curve
from statsmodels.stats.contingency_tables import mcnemar

from src import config

ERR_DIR = config.RESULTS_DIR / "hata_analizi"
ERR_DIR.mkdir(exist_ok=True)


def load_all():
    metrics, preds = {}, {}
    for f in sorted(config.METRIC_DIR.glob("*.json")):
        if f.stem in ("veri_raporu", "eda_ozet"):
            continue
        m = json.loads(f.read_text(encoding="utf-8"))
        p = config.PRED_DIR / f"{m['anahtar']}.csv"
        if p.exists():
            metrics[m["anahtar"]] = m
            preds[m["anahtar"]] = pd.read_csv(p)
    if not metrics:
        raise SystemExit("Hiç model sonucu yok. Önce src.baselines ve src.train_bert çalıştırın.")
    return metrics, preds


def bootstrap_ci(y, yhat, n=1000, seed=config.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    vals = [f1_score(y[s], yhat[s], average="macro") for s in
            (rng.choice(idx, len(idx), replace=True) for _ in range(n))]
    return np.percentile(vals, [2.5, 97.5])


def run():
    metrics, preds = load_all()
    keys = sorted(metrics, key=lambda k: -metrics[k]["macro_f1"])

    rows = []
    for k in keys:
        m, p = metrics[k], preds[k]
        lo, hi = bootstrap_ci(p["label"].values, p["pred"].values)
        rows.append({
            "Model": m["model"], "Aile": m["aile"],
            "Accuracy": m["accuracy"], "Macro F1": m["macro_f1"],
            "Macro F1 %95 GA": f"[{lo:.4f}, {hi:.4f}]",
            "ROC AUC": m["roc_auc"],
            "Precision (Olumsuz)": m["sinif_bazinda"]["Olumsuz"]["precision"],
            "Recall (Olumsuz)": m["sinif_bazinda"]["Olumsuz"]["recall"],
            "Precision (Olumlu)": m["sinif_bazinda"]["Olumlu"]["precision"],
            "Recall (Olumlu)": m["sinif_bazinda"]["Olumlu"]["recall"],
            "Eğitim süresi (sn)": m.get("egitim_suresi_sn"),
            "1000 yorum çıkarım (sn)": m.get("cikarim_suresi_1000_yorum_sn"),
            "Parametre / özellik sayısı": m.get("parametre_sayisi"),
            # Süreler donanıma bağlıdır; karşılaştırmada hangi donanımda ölçüldüğü de gösterilir
            "Donanım": m.get("gpu", "CPU"),
            "anahtar": k,
        })
    table = pd.DataFrame(rows)
    table.drop(columns="anahtar").to_csv(config.RESULTS_DIR / "karsilastirma.csv", index=False)
    (config.RESULTS_DIR / "karsilastirma.md").write_text(
        table.drop(columns="anahtar").to_markdown(index=False, floatfmt=".4f"), encoding="utf-8")

    # McNemar testi (her model çifti)
    mc = []
    for a, b in itertools.combinations(keys, 2):
        ca = preds[a]["pred"].values == preds[a]["label"].values
        cb = preds[b]["pred"].values == preds[b]["label"].values
        tbl = [[int((ca & cb).sum()), int((ca & ~cb).sum())],
               [int((~ca & cb).sum()), int((~ca & ~cb).sum())]]
        res = mcnemar(tbl, exact=False, correction=True)
        mc.append({"Model A": metrics[a]["model"], "Model B": metrics[b]["model"],
                   "Yalnız A doğru": tbl[0][1], "Yalnız B doğru": tbl[1][0],
                   "Ki-kare": round(float(res.statistic), 3), "p değeri": float(res.pvalue),
                   "Anlamlı (p<0.05)": "Evet" if res.pvalue < 0.05 else "Hayır"})
    pd.DataFrame(mc).to_csv(config.RESULTS_DIR / "mcnemar.csv", index=False)

    _plots(table, metrics, preds, keys)
    _errors(metrics, preds, keys)
    print(table.drop(columns="anahtar").to_string(index=False))


def _plots(table, metrics, preds, keys):
    names = [metrics[k]["model"] for k in keys]
    colors = ["#4f81bd" if metrics[k]["aile"] != "Klasik" else "#9e9e9e" for k in keys]

    # Macro F1 ve doğruluk çubuk grafiği
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(keys))
    ax.bar(x - 0.2, table["Accuracy"], 0.4, label="Accuracy", color="#b7c9e2")
    ax.bar(x + 0.2, table["Macro F1"], 0.4, label="Macro F1", color=colors)
    ax.set_xticks(x, names, rotation=20, ha="right")
    low = max(0, table[["Accuracy", "Macro F1"]].values.min() - 0.05)
    ax.set_ylim(low, 1)
    for i, v in enumerate(table["Macro F1"]):
        ax.text(i + 0.2, v + 0.003, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_title("Şekil: Modellerin test kümesindeki başarımı (gri: klasik, mavi: BERT)")
    ax.legend()
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "k_1_basarim.png", dpi=150); plt.close(fig)

    # Karışıklık matrisleri
    n = len(keys); cols = min(3, n); rws = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rws, cols, figsize=(4 * cols, 3.6 * rws), squeeze=False)
    for ax, k in zip(axes.ravel(), keys):
        cm = np.array(metrics[k]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Olumsuz", "Olumlu"]); ax.set_yticks([0, 1], ["Olumsuz", "Olumlu"])
        ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek"); ax.set_title(metrics[k]["model"], fontsize=9)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Şekil: Karışıklık matrisleri")
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "k_2_karisiklik.png", dpi=150); plt.close(fig)

    # ROC eğrileri
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for k in keys:
        fpr, tpr, _ = roc_curve(preds[k]["label"], preds[k]["prob_olumlu"])
        ax.plot(fpr, tpr, label=f"{metrics[k]['model']} (AUC={metrics[k]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("Yanlış pozitif oranı"); ax.set_ylabel("Doğru pozitif oranı")
    ax.set_title("Şekil: ROC eğrileri"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "k_3_roc.png", dpi=150); plt.close(fig)

    # Başarım - hız dengesi
    t = table.dropna(subset=["1000 yorum çıkarım (sn)"])
    if len(t):
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.scatter(t["1000 yorum çıkarım (sn)"], t["Macro F1"], s=60,
                   c=["#9e9e9e" if a == "Klasik" else "#4f81bd" for a in t["Aile"]])
        for _, r in t.iterrows():
            ax.annotate(r["Model"], (r["1000 yorum çıkarım (sn)"], r["Macro F1"]),
                        fontsize=7, xytext=(4, 4), textcoords="offset points")
        ax.set_xscale("log"); ax.set_xlabel("1000 yorum için çıkarım süresi (sn, log)")
        ax.set_ylabel("Macro F1"); ax.set_title("Şekil: Başarım ve hız dengesi")
        fig.tight_layout(); fig.savefig(config.FIG_DIR / "k_4_hiz_basarim.png", dpi=150); plt.close(fig)

    # Uzunluğa göre hata oranı
    base = preds[keys[0]].copy()
    base["uzunluk"] = base["text"].str.split().str.len()
    bins = [0, 100, 200, 400, 800, 100_000]
    lbl = ["<100", "100-200", "200-400", "400-800", "800+"]
    base["grup"] = pd.cut(base["uzunluk"], bins=bins, labels=lbl)
    fig, ax = plt.subplots(figsize=(7, 4))
    for k in keys:
        err = (preds[k]["pred"] != preds[k]["label"]).groupby(base["grup"], observed=False).mean()
        ax.plot(lbl, err.values, marker="o", label=metrics[k]["model"])
    ax.set_xlabel("Yorum uzunluğu (kelime)"); ax.set_ylabel("Hata oranı")
    ax.set_title("Şekil: Yorum uzunluğuna göre hata oranı"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "k_5_uzunluk_hata.png", dpi=150); plt.close(fig)


def _errors(metrics, preds, keys):
    """Hatalı sınıflandırılan örnekler: hocanın istediği hata incelemesi için."""
    base = preds[keys[0]][["text", "label"]].copy()
    wrong = pd.DataFrame({k: preds[k]["pred"] != preds[k]["label"] for k in keys})
    base["hatali_model_sayisi"] = wrong.sum(axis=1)

    # Her model için en emin olduğu hatalar
    for k in keys:
        p = preds[k]
        e = p[p["pred"] != p["label"]].copy()
        e["guven"] = np.where(e["pred"] == 1, e["prob_olumlu"], 1 - e["prob_olumlu"])
        e.sort_values("guven", ascending=False).head(50).to_csv(ERR_DIR / f"{k}_hatalar.csv", index=False)

    # Bütün modellerin yanıldığı örnekler (zor örnekler: ironi, karışık duygu vb.)
    base[base["hatali_model_sayisi"] == len(keys)].head(100).to_csv(
        ERR_DIR / "tum_modellerin_yanildigi.csv", index=False)

    # BERT modellerinin doğru, klasik modellerin yanlış bildiği örnekler
    bert = [k for k in keys if metrics[k]["aile"] != "Klasik"]
    klasik = [k for k in keys if metrics[k]["aile"] == "Klasik"]
    if bert and klasik:
        mask = (~wrong[bert]).all(axis=1) & wrong[klasik].all(axis=1)
        base[mask].head(100).to_csv(ERR_DIR / "bert_dogru_klasik_yanlis.csv", index=False)

    summary = {"toplam_test": int(len(base)),
               "tum_modellerin_yanildigi": int((base["hatali_model_sayisi"] == len(keys)).sum()),
               "en_az_bir_modelin_yanildigi": int((base["hatali_model_sayisi"] > 0).sum())}
    (ERR_DIR / "ozet.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
