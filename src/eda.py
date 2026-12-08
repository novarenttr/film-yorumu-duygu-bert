"""2. adım: Keşifsel veri analizi (veriden enformasyona).

Kullanım:
    python -m src.eda

Üretilen grafikler (results/figures/):
    eda_1_sinif_dagilimi.png   - olumlu/olumsuz yorum sayıları (sınıf dengesi)
    eda_2_uzunluk_dagilimi.png - sınıflara göre yorum uzunluğu histogramı
    eda_3_uzunluk_kutu.png     - sınıflara göre uzunluk kutu grafiği (aykırı değerler)
    eda_4_ayirt_edici_kelimeler.png - her sınıfı en iyi ayıran kelimeler
    eda_5_token_kapsami.png    - yorumların ne kadarı 512 alt kelimeye sığıyor
Sayısal özet: results/metrics/eda_ozet.json
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from src import config
from src.data import load_split

COLORS = {0: "#c0504d", 1: "#4f81bd"}


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / name, dpi=150)
    plt.close(fig)


def run():
    df = pd.concat([load_split("train"), load_split("val"), load_split("test")], ignore_index=True)
    df["kelime_sayisi"] = df["text"].str.split().str.len()
    ozet = {}

    # 1. Sınıf dağılımı
    counts = df["label"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar([config.LABEL_NAMES[i] for i in counts.index], counts.values,
                  color=[COLORS[i] for i in counts.index])
    ax.bar_label(bars, labels=[f"{v:,} (%{100 * v / counts.sum():.1f})" for v in counts.values])
    ax.set_title("Şekil: Sınıf dağılımı")
    ax.set_ylabel("Yorum sayısı")
    _save(fig, "eda_1_sinif_dagilimi.png")
    ozet["sinif_orani_olumlu"] = float(counts.get(1, 0) / counts.sum())

    # 2. Uzunluk histogramı
    fig, ax = plt.subplots(figsize=(7, 4))
    upper = np.percentile(df["kelime_sayisi"], 99)
    for lab in (0, 1):
        ax.hist(df.loc[df.label == lab, "kelime_sayisi"].clip(upper=upper), bins=60,
                alpha=0.6, color=COLORS[lab], label=config.LABEL_NAMES[lab])
    ax.set_xlabel("Kelime sayısı (%99'luk dilimde kırpıldı)")
    ax.set_ylabel("Yorum sayısı")
    ax.set_title("Şekil: Sınıflara göre yorum uzunluğu")
    ax.legend()
    _save(fig, "eda_2_uzunluk_dagilimi.png")

    # 3. Kutu grafiği
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.boxplot([df.loc[df.label == l, "kelime_sayisi"] for l in (0, 1)],
               tick_labels=[config.LABEL_NAMES[0], config.LABEL_NAMES[1]], showfliers=True)
    ax.set_yscale("log")
    ax.set_ylabel("Kelime sayısı (log ölçek)")
    ax.set_title("Şekil: Uzunluk ve aykırı değerler")
    _save(fig, "eda_3_uzunluk_kutu.png")
    ozet["uzunluk"] = {config.LABEL_NAMES[l]: df.loc[df.label == l, "kelime_sayisi"]
                       .describe().round(1).to_dict() for l in (0, 1)}
    q1, q3 = df["kelime_sayisi"].quantile([0.25, 0.75])
    ozet["aykiri_uzun_yorum_orani"] = float((df["kelime_sayisi"] > q3 + 1.5 * (q3 - q1)).mean())

    # 4. Ayırt edici kelimeler (log-oran)
    # min_df yüksek tutulur: yalnızca nadir geçen film/oyuncu adları yerine
    # genel duygu kelimeleri öne çıksın (yorumların en az %1'inde geçen kelimeler).
    cv = CountVectorizer(min_df=max(20, int(0.01 * len(df))), stop_words="english" if _looks_english(df) else None,
                         token_pattern=r"(?u)\b[^\W\d_]{3,}\b")
    X = cv.fit_transform(df["text"].str.lower())
    vocab = np.array(cv.get_feature_names_out())
    pos = np.asarray(X[df.label.values == 1].sum(0)).ravel() + 1
    neg = np.asarray(X[df.label.values == 0].sum(0)).ravel() + 1
    logodds = np.log(pos / pos.sum()) - np.log(neg / neg.sum())
    top_pos = np.argsort(logodds)[-15:]
    top_neg = np.argsort(logodds)[:15]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].barh(vocab[top_neg][::-1], -logodds[top_neg][::-1], color=COLORS[0])
    axes[0].set_title("Olumsuz yorumlara özgü kelimeler")
    axes[1].barh(vocab[top_pos], logodds[top_pos], color=COLORS[1])
    axes[1].set_title("Olumlu yorumlara özgü kelimeler")
    for a in axes:
        a.set_xlabel("Log-oran")
    fig.suptitle("Şekil: Sınıfları ayıran kelimeler")
    _save(fig, "eda_4_ayirt_edici_kelimeler.png")
    ozet["olumlu_kelimeler"] = vocab[top_pos][::-1].tolist()
    ozet["olumsuz_kelimeler"] = vocab[top_neg].tolist()

    # 5. 512 sınırının kapsamı (alt kelime ~ kelime x 1.3 yaklaşımı)
    approx_tokens = df["kelime_sayisi"] * 1.3
    fig, ax = plt.subplots(figsize=(6, 4))
    s = np.sort(approx_tokens.values)
    ax.plot(s, np.arange(1, len(s) + 1) / len(s))
    ax.axvline(config.MAX_LEN, color="k", ls="--", label=f"MAX_LEN = {config.MAX_LEN}")
    ax.set_xscale("log")
    ax.set_xlabel("Yaklaşık alt kelime (token) sayısı")
    ax.set_ylabel("Kümülatif oran")
    ax.set_title("Şekil: Yorumların ne kadarı model sınırına sığıyor")
    ax.legend()
    _save(fig, "eda_5_token_kapsami.png")
    ozet["max_len_icinde_kalan_oran"] = float((approx_tokens <= config.MAX_LEN).mean())

    # 6. IMDb puan dağılımı (yalnızca IMDb verisinde puan bilgisi varsa)
    if "puan" in df.columns and df["puan"].notna().any():
        fig, ax = plt.subplots(figsize=(6, 4))
        pc = df.groupby(["puan", "label"]).size().unstack(fill_value=0)
        for lab in pc.columns:
            ax.bar(pc.index, pc[lab], color=COLORS[lab], label=config.LABEL_NAMES[lab])
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("Kullanıcının verdiği IMDb puanı (1-10)")
        ax.set_ylabel("Yorum sayısı")
        ax.set_title("Şekil: IMDb puan dağılımı (5-6 puan yok)")
        ax.legend()
        _save(fig, "eda_6_puan_dagilimi.png")
        ozet["puan_dagilimi"] = {int(k): int(v) for k, v in df["puan"].value_counts().sort_index().items()}

    with open(config.METRIC_DIR / "eda_ozet.json", "w", encoding="utf-8") as f:
        json.dump(ozet, f, ensure_ascii=False, indent=2)
    print(json.dumps(ozet, ensure_ascii=False, indent=2))


def _looks_english(df) -> bool:
    sample = " ".join(df["text"].head(200)).lower().split()
    return sum(w in {"the", "and", "is", "this", "movie", "film"} for w in sample) > len(sample) * 0.05


if __name__ == "__main__":
    run()
