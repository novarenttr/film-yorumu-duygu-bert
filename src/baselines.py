"""3. adım (a): Klasik temel modeller (TF-IDF + makine öğrenmesi).

Hocanın istediği "klasik yöntem ile transformer karşılaştırması" için
TF-IDF temsiliyle üç klasik algoritma eğitilir:
    - Lojistik regresyon
    - Multinomial Naive Bayes
    - Doğrusal SVM (olasılık için kalibre edilir)
Hiperparametreler eğitim kümesinde 5 katlı çapraz doğrulama ile
GridSearchCV kullanılarak seçilir; sonuç test kümesinde raporlanır.

Kullanım:
    python -m src.baselines
"""
import json
import time

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src import config
from src.data import load_split
from src.metrics import save_results

MODELS = {
    "tfidf_lr": ("TF-IDF + Lojistik Regresyon",
                 LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE),
                 {"clf__C": [0.5, 1, 4, 10]}),
    "tfidf_nb": ("TF-IDF + Naive Bayes", MultinomialNB(), {"clf__alpha": [0.1, 0.5, 1.0]}),
    "tfidf_svm": ("TF-IDF + Doğrusal SVM",
                  CalibratedClassifierCV(LinearSVC(random_state=config.RANDOM_STATE), cv=3),
                  {"clf__estimator__C": [0.1, 0.5, 1]}),
}


def run(only=None):
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    # Klasik modellerin ayrı doğrulama kümesine ihtiyacı yok: çapraz doğrulama
    # eğitim+doğrulama kümesinde yapılır. Test kümesine hiç dokunulmaz.
    fit_df = pd.concat([train, val], ignore_index=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)

    for key, (name, clf, grid) in MODELS.items():
        if only and key not in only:
            continue
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000,
                                      sublinear_tf=True, strip_accents=None, lowercase=True)),
            ("clf", clf),
        ])
        gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        t0 = time.time()
        gs.fit(fit_df["text"], fit_df["label"])
        train_time = time.time() - t0

        t0 = time.time()
        prob = gs.best_estimator_.predict_proba(test["text"])[:, 1]
        infer_time = time.time() - t0

        joblib.dump(gs.best_estimator_, config.MODEL_DIR / f"{key}.joblib")
        save_results(key, name, "Klasik", test, prob, extra={
            "en_iyi_parametreler": gs.best_params_,
            "cv_macro_f1": float(gs.best_score_),
            "egitim_suresi_sn": round(train_time, 1),
            "cikarim_suresi_1000_yorum_sn": round(1000 * infer_time / len(test), 3),
            "parametre_sayisi": int(len(gs.best_estimator_.named_steps["tfidf"].vocabulary_)),
        })


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sadece", nargs="*", help="Örn. tfidf_lr")
    run(ap.parse_args().sadece)
