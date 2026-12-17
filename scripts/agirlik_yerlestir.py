"""Ayrıca yüklenen model ağırlıklarını (.safetensors) doğru model klasörüne koyar.

Ağırlık dosyaları GitHub sınırını (100 MB) aştığı için depoda yoktur. Dosya adları ne olursa
olsun içerikten tanınır: DeBERTa anahtar adlarından, ModernBERT ve Ettin (aynı boyutta) özet
değerinden (SHA-256).

Kullanım:  python scripts/agirlik_yerlestir.py <ağırlık klasörü>
"""
import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HASH = {"8571d6356f7d7692": "modernbert", "45f8dbd74d87f550": "ettin"}


def keys(path):
    """safetensors başlığındaki anahtarlar. Dosya bozuk ya da yarım inmişse ValueError verir."""
    size = Path(path).stat().st_size
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) < 8:
            raise ValueError("dosya boş")
        n = struct.unpack("<Q", head)[0]
        if n > 100_000_000 or n + 8 > size:
            raise ValueError("model dosyası değil ya da bozuk/yarım inmiş")
        return json.loads(f.read(n)).keys()


def which(path):
    if any(k.startswith("deberta.") for k in keys(path)):
        return "deberta"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return HASH.get(h.hexdigest()[:16])


def main(folder):
    found = []
    for p in sorted(Path(folder).rglob("*.safetensors")):
        try:
            key = which(p)
        except ValueError as e:
            print(f"BOZUK DOSYA, atlandı: {p.name} ({p.stat().st_size:,} bayt): {e}. "
                  "Bu dosyayı yeniden indirip yükleyin.")
            continue
        if key is None:
            print(f"Tanınmadı, atlandı: {p.name}")
            continue
        dest = ROOT / "models" / key / "model.safetensors"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, dest)
        found.append(key)
        print(f"{p.name} -> models/{key}/")
    missing = {"modernbert", "ettin", "deberta"} - set(found)
    print("Eksik model:", ", ".join(sorted(missing)) if missing else "yok, üçü de hazır")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
