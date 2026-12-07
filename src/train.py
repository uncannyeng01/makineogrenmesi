"""
train.py  —  Erdem'in erdem_model.ipynb defterinin bilgisayarda çalışan hali (Colab gerekmez).

Çalıştırma (proje klasöründe):  python src/train.py
Üretir:
  artifacts/val_karsilastirma.csv  4 modelin validation sonuçları
  artifacts/cv_sonuclari.csv       5 parçalı çapraz doğrulama (PR-AUC)
  artifacts/predictions.csv        row_id, split, model, y_true, y_proba
  artifacts/model.joblib           final model (demo bunu kullanır)
  (test sonucu evaluate.py içinde, eşik seçildikten sonra BİR KEZ hesaplanır)

Not (defterden farkı): Final model train+val ile eğitildiği için validation'ı "ezberlemiş" olur.
Eşik seçimi bu yüzden validation'da, YALNIZCA train ile eğitilmiş aynı ayarlı modelin
tahminleriyle yapılır (predictions.csv'deki "FINAL_..." satırları). Böylece eşik sızıntısız seçilir.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ============================ DEĞİŞTİRİLEBİLİR AYARLAR ============================
SEED = 42            # rastgelelik tohumu (bölme, CV, modeller)
TEST_ORANI = 0.20    # verinin test kümesine ayrılan oranı
VAL_ORANI = 0.20     # verinin doğrulama kümesine ayrılan oranı (geri kalanı eğitim)
CV_KAT = 5           # çapraz doğrulama kat sayısı (ör. 10 yapılırsa 10-fold)
ARAMA_DENEME = 20    # RandomizedSearchCV deneme sayısı
ARAMA_UZAYI = {      # parametre arama uzayı
    "HistGB": {"model__learning_rate": [0.03, 0.05, 0.1, 0.2], "model__max_iter": [100, 200, 400],
               "model__max_leaf_nodes": [15, 31, 63], "model__min_samples_leaf": [10, 20, 40],
               "model__l2_regularization": [0.0, 0.1, 1.0]},
    "RandomForest": {"model__n_estimators": [200, 400], "model__max_depth": [None, 10, 20],
                     "model__min_samples_leaf": [1, 2, 4], "model__max_features": ["sqrt", 0.5, None]},
}
# ==================================================================================
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ai4i2020.csv"
ART = ROOT / "artifacts"

TARGET = "Machine failure"
LEAK = ["TWF", "HDF", "PWF", "OSF", "RNF"]  # arıza tipleri: hedefi ele verir
IDS = ["UDI", "Product ID"]                 # kimlik numaraları
NUM = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
CAT = ["Type"]
FEATURES = CAT + NUM


def metrics(y_true, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"PR-AUC": average_precision_score(y_true, proba),
            "Recall": recall_score(y_true, pred, zero_division=0),
            "Precision": precision_score(y_true, pred, zero_division=0),
            "F1": f1_score(y_true, pred, zero_division=0),
            "BalAcc": balanced_accuracy_score(y_true, pred),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def make(model):
    pre = ColumnTransformer([("num", StandardScaler(), NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("pre", pre), ("model", model)])


def split_data():
    """Varsayılan %60 train / %20 val / %20 test, stratified, seed 42 (defterle birebir aynı bölme)."""
    df = pd.read_csv(DATA)
    assert not set(LEAK + IDS) & set(FEATURES), "Sızıntı sütunu girdide!"
    X, y = df[FEATURES], df[TARGET]
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=TEST_ORANI, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=VAL_ORANI / (1 - TEST_ORANI), stratify=y_tmp,
                                                      random_state=SEED)
    return X_train, X_val, X_test, y_train, y_val, y_test


def main():
    ART.mkdir(exist_ok=True)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data()

    # 1) Dört model, validation karşılaştırması
    models = {
        "Dummy": make(DummyClassifier(strategy="prior")),
        "LogReg": make(LogisticRegression(class_weight="balanced", max_iter=1000)),
        "RandomForest": make(RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                    min_samples_leaf=2, n_jobs=-1, random_state=SEED)),
        "HistGB": make(HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)),
    }
    rows = []
    for name, m in models.items():
        m.fit(X_train, y_train)
        rows.append({"model": name, **metrics(y_val, m.predict_proba(X_val)[:, 1])})
    val_table = pd.DataFrame(rows).set_index("model").round(3)
    val_table.to_csv(ART / "val_karsilastirma.csv")
    print("\n[1] Validation karşılaştırması (eşik 0.5)\n", val_table)

    # 2) CV_KAT parçalı çapraz doğrulama (yalnız train+val)
    X_dev, y_dev = pd.concat([X_train, X_val]), pd.concat([y_train, y_val])
    cv = StratifiedKFold(n_splits=CV_KAT, shuffle=True, random_state=SEED)
    cv_rows = []
    for name in ["LogReg", "RandomForest", "HistGB"]:
        s = cross_val_score(models[name], X_dev, y_dev, cv=cv, scoring="average_precision", n_jobs=-1)
        cv_rows.append({"model": name, "PR-AUC ort": s.mean(), "std": s.std()})
    cv_table = pd.DataFrame(cv_rows).set_index("model").round(3)
    cv_table.to_csv(ART / "cv_sonuclari.csv")
    print("\n[2] Çapraz doğrulama\n", cv_table)

    # 3) Parametre ayarı (RandomizedSearchCV, yalnız train+val; test'e bakılmaz)
    best = {}
    for name, grid in ARAMA_UZAYI.items():
        rs = RandomizedSearchCV(models[name], grid, n_iter=ARAMA_DENEME, scoring="average_precision",
                                cv=cv, random_state=SEED, n_jobs=-1)
        rs.fit(X_dev, y_dev)
        best[name] = rs
        print(f"\n[3] {name} en iyi CV PR-AUC: {rs.best_score_:.3f}  {rs.best_params_}")

    final_name = max(best, key=lambda k: best[k].best_score_)
    final = best[final_name].best_estimator_  # train+val ile eğitilmiş
    print(f"\n[4] Final model: {final_name}")

    # 4) predictions.csv: temel modeller + ayarlı final (val satırları YALNIZ train ile eğitilmiş modelden)
    tuned_on_train = clone(best[final_name].best_estimator_).fit(X_train, y_train)
    recs = []
    for name in ["LogReg", "RandomForest", "HistGB"]:
        for split, Xs, ys in [("val", X_val, y_val), ("test", X_test, y_test)]:
            recs.append(pd.DataFrame({"row_id": Xs.index, "split": split, "model": name,
                                      "y_true": ys.values, "y_proba": models[name].predict_proba(Xs)[:, 1]}))
    recs.append(pd.DataFrame({"row_id": X_val.index, "split": "val", "model": "FINAL_" + final_name,
                              "y_true": y_val.values, "y_proba": tuned_on_train.predict_proba(X_val)[:, 1]}))
    recs.append(pd.DataFrame({"row_id": X_test.index, "split": "test", "model": "FINAL_" + final_name,
                              "y_true": y_test.values, "y_proba": final.predict_proba(X_test)[:, 1]}))
    pd.concat(recs, ignore_index=True).to_csv(ART / "predictions.csv", index=False)

    # 5) Modeli kaydet (demo bunu yükler, yeniden eğitmez)
    joblib.dump({"model": final, "features": FEATURES, "num": NUM, "cat": CAT, "name": final_name},
                ART / "model.joblib")
    print(f"Kaydedildi: {ART / 'model.joblib'}")


if __name__ == "__main__":
    main()
