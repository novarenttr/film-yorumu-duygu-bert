"""Eğitilmiş modelleri yükleyip yeni yorumlar için tahmin üretir (arayüz kullanır)."""
import json
from functools import lru_cache

import joblib
import numpy as np

from src import config
from src.data import clean_text


def available_models() -> dict:
    """models/ klasöründe bulunan, kullanıma hazır modeller: {anahtar: görünen ad}."""
    out = {}
    names = {}
    for f in config.METRIC_DIR.glob("*.json"):
        try:
            m = json.loads(f.read_text(encoding="utf-8"))
            if "anahtar" in m:
                names[m["anahtar"]] = m["model"]
        except (json.JSONDecodeError, KeyError):
            pass
    for f in config.MODEL_DIR.glob("*.joblib"):
        out[f.stem] = names.get(f.stem, f.stem)
    for d in config.MODEL_DIR.iterdir():
        # Ağırlık dosyası olmayan (yalnızca ayar dosyaları bulunan) klasörler listelenmez
        if d.is_dir() and (d / "config.json").exists() and (
                (d / "model.safetensors").exists() or (d / "pytorch_model.bin").exists()):
            out[d.name] = names.get(d.name, d.name)
    return out


@lru_cache(maxsize=8)
def _load(key):
    jl = config.MODEL_DIR / f"{key}.joblib"
    if jl.exists():
        return ("sk", joblib.load(jl))
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    d = config.MODEL_DIR / key
    tok = AutoTokenizer.from_pretrained(d)
    try:  # transformers 5.x "dtype", eski sürümler "torch_dtype" bekler
        model = AutoModelForSequenceClassification.from_pretrained(d, dtype=torch.float32)
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(d, torch_dtype=torch.float32)
    model = model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return ("hf", (tok, model))


def predict_proba(key: str, texts: list[str], batch_size: int = 16) -> np.ndarray:
    """Her metin için 'olumlu' olasılığını döndürür."""
    texts = [clean_text(t) for t in texts]
    kind, obj = _load(key)
    if kind == "sk":
        return obj.predict_proba(texts)[:, 1]
    import torch
    tok, model = obj
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], truncation=True, max_length=config.MAX_LEN,
                  padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out.append(torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out)
