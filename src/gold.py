"""Altın standart (gold) değerlendirme kümesi: 200 yorum, elle etiketlenir.

Hocanın isteği: veri kümesinden 200 yorumu tamamen dışarıda tutmak, bu yorumları
öğrencinin kendisinin okuyup etiketlemesi (gold etiket) ve bütün modellerin
başarısını bu 200 yorum üzerinde ölçmek.

Neden IMDb TEST bölümünden seçiliyor?
    Modeller yalnızca IMDb'nin EĞİTİM bölümüyle (25.000 yorum) eğitildi. Test
    bölümündeki yorumlar hiçbir modelin eğitiminde, doğrulamasında ya da
    testinde kullanılmadı. Ayrıca eğitim verisinde birebir aynı metni olan
    yorumlar da elenir. Böylece 200 yorum "tamamen hariç tutulmuş" olur.

Kullanım:
    # 1) 200 yorumu seç ve etiketleme tablosunu oluştur
    python -m src.gold sec --girdi data/raw/aclImdb_v1.tar.gz
    #    (Türkçe çeviri eklemek için data/gold/gold_200_ceviri.csv hazırlanıp aynı komut
    #     yeniden çalıştırılır; seçim sabit tohumla yapıldığı için aynı 200 yorum gelir)
    #    -> data/gold/gold_200_etiketle.xlsx   (öğrenci "etiket" sütununu doldurur)
    #    -> data/gold/gold_200_imdb_etiketleri.csv (IMDb'nin etiketleri, etiketleme
    #       bitene kadar AÇILMAMALI; aksi hâlde gold etiketler etkilenir)

    # 2) Etiketleme bitince bütün modelleri bu 200 yorumda değerlendir
    python -m src.gold degerlendir
    #    -> results/gold/gold_karsilastirma.csv, gold_uyum.json, figures/g_*.png
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src import config
from src.data import clean_text, normalize_label, read_imdb
from src.metrics import evaluate

GOLD_DIR = config.DATA_DIR / "gold"
GOLD_RES = config.RESULTS_DIR / "gold"
N_GOLD = 200
MIN_WORDS = 10  # anlamsız kadar kısa yorumları dışarıda bırak


def select(tar_path: Path):
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    test = read_imdb(tar_path, parts=("test",))
    test["text"] = test["text"].map(clean_text)
    test = test.drop_duplicates("text")

    # Eğitimde kullanılan metinlerle çakışanları ele
    used = set()
    for name in ("train", "val", "test"):
        p = config.SPLIT_DIR / f"{name}.csv"
        if p.exists():
            used |= set(pd.read_csv(p)["text"])
    before = len(test)
    test = test[~test["text"].isin(used)]
    print(f"Eğitim verisiyle çakışan {before - len(test)} yorum elendi.")

    n_words = test["text"].str.split().str.len()
    pool = test[n_words >= MIN_WORDS].assign(n_words=n_words)
    # Etiketlemeyi kolaylaştırmak için her sınıftan EN KISA 100 yorum (IMDb etiketine göre dengeli).
    # Eşit uzunlukta olanlar sabit tohumla karıştırılıp sıralanır, böylece seçim her seferinde aynıdır.
    pool = pool.sample(frac=1, random_state=config.RANDOM_STATE).sort_values("n_words", kind="stable")
    parts = [pool[pool["label"] == lab].head(N_GOLD // 2) for lab in (0, 1)]
    sample = (pd.concat(parts).sample(frac=1, random_state=config.RANDOM_STATE)
                .reset_index(drop=True))
    sample.insert(0, "no", np.arange(1, len(sample) + 1))

    sheet = sample[["no", "text"]].rename(columns={"text": "yorum"})
    # Türkçe çeviri yalnızca okumaya yardım içindir; etiket İngilizce asıl metne göre verilir.
    # Çeviri sonradan data/gold/gold_200_ceviri.csv (no, turkce_ceviri) dosyasından eklenir.
    ceviri = GOLD_DIR / "gold_200_ceviri.csv"
    sheet["turkce_ceviri"] = (sheet["no"].map(pd.read_csv(ceviri).set_index("no")["turkce_ceviri"])
                              if ceviri.exists() else "")
    sheet["etiket"] = ""          # öğrenci dolduracak: olumlu / olumsuz
    sheet["emin_degilim"] = ""    # isteğe bağlı: kararsız kaldıysa "x"
    with pd.ExcelWriter(GOLD_DIR / "gold_200_etiketle.xlsx", engine="openpyxl") as xw:
        sheet.to_excel(xw, index=False, sheet_name="etiketle")
        ws = xw.sheets["etiketle"]
        ws.column_dimensions["B"].width = 70
        ws.column_dimensions["C"].width = 70
        ws.column_dimensions["D"].width = 12
        ws.column_dimensions["E"].width = 14
        from openpyxl.styles import Alignment
        for row in ws.iter_rows(min_row=2, min_col=2, max_col=3):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "A2"
    sample[["no", "label", "puan"]].rename(columns={"label": "imdb_etiket", "puan": "imdb_puan"}) \
        .to_csv(GOLD_DIR / "gold_200_imdb_etiketleri.csv", index=False)
    sample[["no", "text"]].to_csv(GOLD_DIR / "gold_200_metinler.csv", index=False)
    print(f"{len(sample)} yorum seçildi -> {GOLD_DIR / 'gold_200_etiketle.xlsx'}")


def load_gold() -> pd.DataFrame:
    sheet = pd.read_excel(GOLD_DIR / "gold_200_etiketle.xlsx")
    missing = sheet["etiket"].isna() | (sheet["etiket"].astype(str).str.strip() == "")
    if missing.any():
        raise SystemExit(f"{missing.sum()} yorumun etiketi boş (satır no: "
                         f"{sheet.loc[missing, 'no'].head(10).tolist()} ...). Önce hepsini doldurun.")
    sheet["gold"] = sheet["etiket"].map(normalize_label)
    imdb = pd.read_csv(GOLD_DIR / "gold_200_imdb_etiketleri.csv")
    return sheet.merge(imdb, on="no")


def evaluate_all():
    from src.predict import available_models, predict_proba
    GOLD_RES.mkdir(parents=True, exist_ok=True)
    df = load_gold()

    # Öğrencinin etiketleri ile IMDb etiketlerinin uyumu (etiket güvenilirliği)
    uyum = {
        "yorum_sayisi": int(len(df)),
        "gold_olumlu": int(df["gold"].sum()),
        "gold_olumsuz": int((1 - df["gold"]).sum()),
        "imdb_ile_ayni_oran": float((df["gold"] == df["imdb_etiket"]).mean()),
        "cohen_kappa": float(cohen_kappa_score(df["gold"], df["imdb_etiket"])),
        "emin_olunmayan": int(df["emin_degilim"].notna().sum()) if "emin_degilim" in df else 0,
    }
    df[df["gold"] != df["imdb_etiket"]][["no", "yorum", "gold", "imdb_etiket", "imdb_puan"]] \
        .to_csv(GOLD_RES / "gold_imdb_farkli.csv", index=False)

    rows, preds = [], {"no": df["no"], "gold": df["gold"]}
    metric_files = {f.stem: json.loads(f.read_text(encoding="utf-8"))
                    for f in config.METRIC_DIR.glob("*.json") if f.stem not in ("veri_raporu", "eda_ozet")}
    for key, name in available_models().items():
        t0 = time.time()
        prob = predict_proba(key, df["yorum"].tolist())
        secs = time.time() - t0
        if not np.isfinite(prob).all():
            print(f"UYARI: {name} geçersiz (NaN) tahmin üretti, gold değerlendirmesinden çıkarıldı.")
            continue
        pred = (prob >= 0.5).astype(int)
        m = evaluate(df["gold"], pred, prob)
        info = metric_files.get(key, {})
        rows.append({
            "Model": name, "Aile": info.get("aile", ""),
            "Accuracy": m["accuracy"], "Macro F1": m["macro_f1"], "ROC AUC": m["roc_auc"],
            "Precision (Olumsuz)": m["sinif_bazinda"]["Olumsuz"]["precision"],
            "Recall (Olumsuz)": m["sinif_bazinda"]["Olumsuz"]["recall"],
            "Precision (Olumlu)": m["sinif_bazinda"]["Olumlu"]["precision"],
            "Recall (Olumlu)": m["sinif_bazinda"]["Olumlu"]["recall"],
            "Hata sayısı": int((pred != df["gold"]).sum()),
            "Eğitim süresi (sn)": info.get("egitim_suresi_sn"),
            "200 yorum çıkarım (sn, bu makinede)": round(secs, 2),
            "Parametre / özellik sayısı": info.get("parametre_sayisi"),
            "Karışıklık matrisi": m["confusion_matrix"],
        })
        preds[key] = pred
    table = pd.DataFrame(rows).sort_values("Macro F1", ascending=False)
    table.to_csv(GOLD_RES / "gold_karsilastirma.csv", index=False)
    pd.DataFrame(preds).to_csv(GOLD_RES / "gold_tahminler.csv", index=False)
    (GOLD_RES / "gold_uyum.json").write_text(json.dumps(uyum, ensure_ascii=False, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#9e9e9e" if a == "Klasik" else "#4f81bd" for a in table["Aile"]]
    ax.barh(table["Model"][::-1], table["Macro F1"][::-1], color=colors[::-1])
    for i, v in enumerate(table["Macro F1"][::-1]):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlim(max(0, table["Macro F1"].min() - 0.1), 1)
    ax.set_xlabel("Macro F1 (200 elle etiketlenmiş yorum)")
    ax.set_title("Şekil: Altın standart (gold) kümede model başarımı")
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "g_1_gold_basarim.png", dpi=150); plt.close(fig)

    print(json.dumps(uyum, ensure_ascii=False, indent=2))
    print(table.drop(columns="Karışıklık matrisi").to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="komut", required=True)
    s = sub.add_parser("sec"); s.add_argument("--girdi", type=Path, required=True)
    sub.add_parser("degerlendir")
    a = ap.parse_args()
    select(a.girdi) if a.komut == "sec" else evaluate_all()
