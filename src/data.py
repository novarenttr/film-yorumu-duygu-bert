"""1. adım: Ham veriyi okuma, temizleme ve eğitim/doğrulama/test bölmelerine ayırma.

Kullanım:
    python -m src.data --girdi data/raw/yorumlar.csv

Girdi dosyası CSV, TSV, XLSX ya da JSON olabilir. Stanford IMDb veri kümesi
(Maas vd., 2011) için indirilen aclImdb_v1.tar.gz dosyası ya da açılmış aclImdb
klasörü doğrudan verilebilir:
    python -m src.data --girdi data/raw/aclImdb_v1.tar.gz
Varsayılan olarak IMDb'nin 25.000 yorumluk eğitim bölümü kullanılır; --imdb-tumu
ile 50.000 yorumun tamamı alınır. Metin ve etiket sütunları
otomatik bulunur; gerekirse --metin-sutunu ve --etiket-sutunu ile verilir.
Etiketler 0/1, pos/neg, positive/negative, olumlu/olumsuz biçimlerinde olabilir.
"""
import argparse
import html
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

TEXT_CANDIDATES = ["review", "text", "yorum", "metin", "comment", "sentence", "content"]
LABEL_CANDIDATES = ["sentiment", "label", "etiket", "duygu", "polarity", "class", "sinif"]

POS_VALUES = {"1", "pos", "positive", "olumlu", "pozitif", "p", "true"}
NEG_VALUES = {"0", "neg", "negative", "olumsuz", "negatif", "n", "false"}


def read_imdb(path: Path, parts=("train",)) -> pd.DataFrame:
    """aclImdb klasörünü ya da .tar.gz arşivini okur (pos = olumlu, neg = olumsuz)."""
    rows = []
    if path.is_dir():
        root = path if (path / "train").exists() else path / "aclImdb"
        for part in parts:
            for lab, name in ((1, "pos"), (0, "neg")):
                for f in sorted((root / part / name).glob("*.txt")):
                    rows.append({"text": f.read_text(encoding="utf-8"), "label": lab,
                                 "kaynak_bolum": part, "dosya": f.name})
    else:
        import tarfile
        pat = re.compile(r"aclImdb/(train|test)/(pos|neg)/([^/]+\.txt)$")
        with tarfile.open(path, "r:gz") as tar:
            for m in tar:
                hit = pat.search(m.name)
                if m.isfile() and hit and hit.group(1) in parts:
                    txt = tar.extractfile(m).read().decode("utf-8")
                    rows.append({"text": txt, "label": int(hit.group(2) == "pos"),
                                 "kaynak_bolum": hit.group(1), "dosya": hit.group(3)})
    if not rows:
        raise ValueError(f"{path} içinde aclImdb yorum dosyası bulunamadı.")
    # IMDb dosya adı biçimi: <id>_<puan>.txt; puan EDA için saklanır
    df = pd.DataFrame(rows)
    df["puan"] = df["dosya"].str.extract(r"_(\d+)\.txt$")[0].astype(int)
    return df.drop(columns="dosya")


def read_any(path: Path, imdb_all=False) -> pd.DataFrame:
    if path.is_dir() or path.name.endswith((".tar.gz", ".tgz")):
        return read_imdb(path, ("train", "test") if imdb_all else ("train",))
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in (".tsv", ".txt"):
        return pd.read_csv(path, sep="\t")
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if suffix in (".json", ".jsonl"):
        return pd.read_json(path, lines=suffix == ".jsonl")
    raise ValueError(f"Desteklenmeyen dosya türü: {suffix}")


def find_column(df: pd.DataFrame, candidates, given=None) -> str:
    if given:
        if given not in df.columns:
            raise ValueError(f"'{given}' sütunu bulunamadı. Sütunlar: {list(df.columns)}")
        return given
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    raise ValueError(f"Uygun sütun bulunamadı. Sütunlar: {list(df.columns)}")


def normalize_label(value) -> int:
    v = str(value).strip().lower()
    if v in POS_VALUES:
        return 1
    if v in NEG_VALUES:
        return 0
    raise ValueError(f"Tanınmayan etiket değeri: {value!r}")


def clean_text(text: str) -> str:
    """Transformer modelleri için hafif temizlik.

    BERT tabanlı modeller noktalama, büyük-küçük harf ve durak kelimelerden
    bilgi çıkardığı için bunlar SİLİNMEZ. Yalnızca gürültü kaldırılır:
    HTML etiketleri (<br /> vb.), HTML varlıkları, URL'ler ve fazla boşluk.
    """
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def prepare(path: Path, text_col=None, label_col=None, imdb_all=False) -> dict:
    df = read_any(path, imdb_all)
    report = {"ham_satir": int(len(df)), "ham_sutunlar": list(map(str, df.columns))}

    text_col = find_column(df, TEXT_CANDIDATES, text_col)
    label_col = find_column(df, LABEL_CANDIDATES, label_col)
    extra = [c for c in ("puan",) if c in df.columns]
    df = df[[text_col, label_col] + extra].rename(columns={text_col: "text", label_col: "label"})

    # Eksik değerler
    report["eksik_metin"] = int(df["text"].isna().sum())
    report["eksik_etiket"] = int(df["label"].isna().sum())
    df = df.dropna()

    df["label"] = df["label"].map(normalize_label)
    df["text"] = df["text"].map(clean_text)

    # Boş ve aşırı kısa metinler (aykırı değer)
    short = df["text"].str.split().str.len() < 3
    report["cok_kisa_metin"] = int(short.sum())
    df = df[~short]

    # Yinelenen yorumlar: aynı metin hem eğitimde hem testte olursa sonuçlar
    # iyimser çıkar (veri sızıntısı). Bu nedenle tekrarlar atılır.
    report["yinelenen"] = int(df.duplicated("text").sum())
    df = df.drop_duplicates("text").reset_index(drop=True)

    df["kelime_sayisi"] = df["text"].str.split().str.len()
    report["temiz_satir"] = int(len(df))
    report["sinif_dagilimi"] = {config.LABEL_NAMES[k]: int(v)
                                for k, v in df["label"].value_counts().sort_index().items()}

    # Tabakalı bölme: sınıf oranı her bölmede korunur
    train_val, test = train_test_split(
        df, test_size=config.TEST_SIZE, stratify=df["label"],
        random_state=config.RANDOM_STATE)
    val_rel = config.VAL_SIZE / (1 - config.TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_rel, stratify=train_val["label"],
        random_state=config.RANDOM_STATE)

    for name, part in (("train", train), ("val", val), ("test", test)):
        part.reset_index(drop=True).to_csv(config.SPLIT_DIR / f"{name}.csv", index=False)
    report["bolmeler"] = {"egitim": len(train), "dogrulama": len(val), "test": len(test)}

    with open(config.METRIC_DIR / "veri_raporu.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def load_split(name: str) -> pd.DataFrame:
    path = config.SPLIT_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} yok. Önce 'python -m src.data --girdi <dosya>' çalıştırın.")
    return pd.read_csv(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Veriyi temizle ve böl")
    ap.add_argument("--girdi", required=True, type=Path)
    ap.add_argument("--metin-sutunu")
    ap.add_argument("--etiket-sutunu")
    ap.add_argument("--imdb-tumu", action="store_true",
                    help="IMDb'nin eğitim ve test bölümlerinin tamamını (50.000 yorum) kullan")
    a = ap.parse_args()
    rep = prepare(a.girdi, a.metin_sutunu, a.etiket_sutunu, a.imdb_tumu)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
