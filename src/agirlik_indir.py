"""BERT ağırlıklarını (GitHub'da 100 MB sınırını aştıkları için depoda değiller) ilk açılışta indirir.

Ağırlıklar deponun "modeller" etiketli GitHub sürümüne (release) ek dosya olarak yüklenir:
modernbert.safetensors, ettin.safetensors, deberta.safetensors. Arayüz açılırken eksik olanlar
models/<model>/model.safetensors olarak indirilir. Ağırlıklar zaten varsa hiçbir şey yapılmaz.
"""
import os
import struct
import urllib.error
import urllib.request
from pathlib import Path

from src import config

ADRES = os.environ.get(
    "AGIRLIK_ADRESI",
    "https://github.com/novarenttr/film-yorumu-duygu-bert/releases/download/modeller/{key}.safetensors")


def eksik_modeller():
    return [k for k in config.BERT_MODELS["en"]
            if (config.MODEL_DIR / k / "config.json").exists()
            and not (config.MODEL_DIR / k / "model.safetensors").exists()]


def _ekle(url, f, timeout):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        while chunk := r.read(1 << 22):
            f.write(chunk)


def indir(key, timeout=60):
    """Bir modelin ağırlığını indirir; yarım kalan indirme modeli bozmasın diye önce .part dosyasına yazar.

    Dosya tek parça (modernbert.safetensors) ya da 100 MB altı parçalar hâlinde
    (modernbert.safetensors.001, .002, ...) yüklenmiş olabilir; parçalar sırayla birleştirilir.
    """
    hedef = config.MODEL_DIR / key / "model.safetensors"
    gecici = hedef.with_suffix(".part")
    url = ADRES.format(key=key)
    with open(gecici, "wb") as f:
        try:
            _ekle(url, f, timeout)
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            f.seek(0)
            f.truncate()
            i = 1
            while True:
                try:
                    _ekle(f"{url}.{i:03d}", f, timeout)
                except urllib.error.HTTPError as e2:
                    if e2.code == 404 and i > 1:
                        break
                    raise
                i += 1
    boyut = gecici.stat().st_size
    with open(gecici, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0] if boyut >= 8 else -1
    if boyut < 1_000_000 or not (0 < n < 100_000_000 and n + 8 < boyut):
        gecici.unlink()
        raise ValueError("indirilen dosya bozuk ya da ağırlık dosyası değil")
    gecici.rename(hedef)


def eksikleri_indir():
    """Eksik ağırlıkları indirir. {model: hata mesajı} döndürür (boşsa hepsi başarılı)."""
    hatalar = {}
    for k in eksik_modeller():
        try:
            indir(k)
        except Exception as e:  # noqa: BLE001
            hatalar[k] = str(e)
    return hatalar


if __name__ == "__main__":
    eksik = eksik_modeller()
    if eksik:
        print("GitHub'dan indiriliyor:", ", ".join(eksik))
    hatalar = eksikleri_indir()
    for k, h in hatalar.items():
        print(f"{k} indirilemedi: {h}")
    print("Bütün BERT ağırlıkları hazır." if not eksik_modeller() else
          "Eksik model var: " + ", ".join(eksik_modeller()))
