"""Bütün modeller için ortak değerlendirme.

Hocanın duygu analizi için istediği metrikler: Accuracy, macro F1, sınıf
bazında Precision ve Recall, confusion matrix. Ek olarak ROC AUC hesaplanır.
Her model aynı test kümesinde aynı fonksiyonla değerlendirilir.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

from src import config


def evaluate(y_true, y_pred, y_prob) -> dict:
    y_true, y_pred, y_prob = map(np.asarray, (y_true, y_pred, y_prob))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "sinif_bazinda": {},
    }
    for i in (0, 1):
        out["sinif_bazinda"][config.LABEL_NAMES[i]] = {
            "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "destek": int(s[i])}
    return out


def save_results(key: str, display_name: str, family: str, test_df: pd.DataFrame,
                 y_prob, extra: dict | None = None) -> dict:
    """Bir modelin test tahminlerini ve metriklerini results/ altına kaydeder."""
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= 0.5).astype(int)
    m = evaluate(test_df["label"].values, y_pred, y_prob)
    m.update({"anahtar": key, "model": display_name, "aile": family})
    if extra:
        m.update(extra)

    pred = pd.DataFrame({"text": test_df["text"], "label": test_df["label"],
                         "pred": y_pred, "prob_olumlu": y_prob})
    pred.to_csv(config.PRED_DIR / f"{key}.csv", index=False)
    with open(config.METRIC_DIR / f"{key}.json", "w", encoding="utf-8") as fh:
        json.dump(m, fh, ensure_ascii=False, indent=2)
    print(f"[{display_name}] accuracy={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} "
          f"roc_auc={m['roc_auc']:.4f}")
    return m
