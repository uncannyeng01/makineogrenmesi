"""
analiz.py  —  Rapor için ek analizler

Çalıştırma:  python src/analiz.py      (yaklaşık 2-3 dakika)
Önce train.py ve evaluate.py çalışmış olmalı (model.joblib ve threshold.json gerekir).

Üretir (reports/ altında):
  figures/sinif_dagilimi.png      hedef sınıf, ürün tipi ve arıza tipi dağılımları
  tanimlayici_istatistik.csv      her sensörün min / ortalama / std / max değeri
  figures/cv_sapma.png            5 katlı CV'de modellerin PR-AUC dağılımı (sapma)
  cv_karsilastirma.csv            modellerin CV ortalama / std / min / max değerleri
  figures/parametre_etkisi.png    parametreler değiştikçe CV başarımı
  arama_sonuclari.csv             RandomizedSearchCV'nin 20 denemesi
  figures/confusion_matrix.png    test setinde confusion matrix (eşik 0,50 ve seçilen eşik)
  ariza_tipi_recall.csv           arıza tipine göre yakalanma oranı (hangi tip "arıza yok" ile karışıyor)
  figures/ogrenme_egrisi.png      learning curve (eğitim verisi arttıkça başarım)
  bootstrap_test.csv              test sonuçlarının %95 güven aralığı
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, confusion_matrix,
                             precision_score, recall_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, cross_val_score,
                                     learning_curve)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train import NUM, SEED, make, split_data  # noqa: E402

FIG = ROOT / "reports" / "figures"
REP = ROOT / "reports"
TIPLER = ["TWF", "HDF", "PWF", "OSF", "RNF"]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def kaydet(fig, ad):
    fig.tight_layout()
    fig.savefig(FIG / ad, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1) Veri seti: boyut ve dağılımlar
# ---------------------------------------------------------------------------
def veri_dagilimi(ham):
    print(f"\n[1] Veri: {ham.shape[0]} satır x {ham.shape[1]} sütun; girdi sayısı: 6; çıkış sınıfı: 2")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    sinif = ham["Machine failure"].value_counts().sort_index()
    b = ax[0].bar(["0: arıza yok", "1: arıza"], sinif.values, color=["#7aa6e0", "#d9534f"])
    ax[0].bar_label(b, labels=[f"{v} (%{100 * v / len(ham):.1f})" for v in sinif.values])
    ax[0].set_title("Hedef sınıf dağılımı")
    ax[0].set_ylim(0, 11500)
    tip = ham["Type"].value_counts().reindex(["L", "M", "H"])
    oran = ham.groupby("Type")["Machine failure"].mean().reindex(["L", "M", "H"])
    b = ax[1].bar(tip.index, tip.values, color="#9bb7d4")
    ax[1].bar_label(b, labels=[f"{v}\narıza %{100 * o:.1f}" for v, o in zip(tip.values, oran.values)])
    ax[1].set_title("Ürün tipi (ve tip başına arıza oranı)")
    ax[1].set_ylim(0, 7800)
    t = ham[TIPLER].sum()
    b = ax[2].bar(t.index, t.values, color="#e0a07a")
    ax[2].bar_label(b)
    ax[2].set_title("Arıza tipleri (modele girmez)")
    kaydet(fig, "sinif_dagilimi.png")

    ist = ham[NUM].describe().T[["min", "mean", "std", "max"]].round(2)
    ist.to_csv(REP / "tanimlayici_istatistik.csv")
    print(ist.to_string())
    coklu = (ham[TIPLER].sum(axis=1) > 1).sum()
    tipsiz = ((ham["Machine failure"] == 1) & (ham[TIPLER].sum(axis=1) == 0)).sum()
    rnf_arizasiz = ((ham["RNF"] == 1) & (ham["Machine failure"] == 0)).sum()
    print(f"Birden çok tipi olan arıza: {coklu} · tipi belirsiz arıza: {tipsiz} · "
          f"RNF=1 ama arıza=0: {rnf_arizasiz}")


# ---------------------------------------------------------------------------
# 2) CV sapması ve ilerleme tablosu (ilk çalışma -> final)
# ---------------------------------------------------------------------------
def cv_ve_ilerleme(X_dev, y_dev, final_pipe):
    modeller = {
        "Dummy": make(DummyClassifier(strategy="prior")),
        "LogReg": make(LogisticRegression(class_weight="balanced", max_iter=1000)),
        "RandomForest": make(RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                    min_samples_leaf=2, n_jobs=-1, random_state=SEED)),
        "HistGB": make(HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)),
        "HistGB (ayarlı)": final_pipe,
    }
    skorlar = {ad: cross_val_score(m, X_dev, y_dev, cv=cv, scoring="average_precision", n_jobs=-1)
               for ad, m in modeller.items()}
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.boxplot(list(skorlar.values()), tick_labels=list(skorlar.keys()), showmeans=True)
    for i, s in enumerate(skorlar.values(), 1):
        ax.scatter(np.full(len(s), i) + np.random.RandomState(0).uniform(-.08, .08, len(s)), s, s=14, c="k", zorder=3)
    ax.set_ylabel("PR-AUC (5 katlı CV)")
    ax.set_title("Modellerin 5 katlı CV başarımı ve sapması")
    kaydet(fig, "cv_sapma.png")
    tablo = pd.DataFrame({ad: {"PR-AUC ort": s.mean(), "std": s.std(), "min": s.min(), "max": s.max()}
                          for ad, s in skorlar.items()}).T.round(3)
    tablo.to_csv(REP / "cv_karsilastirma.csv")
    print("\n[2] 5 katlı CV (train+val)\n", tablo.to_string())
    return tablo


# ---------------------------------------------------------------------------
# 3) Parametre etkisi
# ---------------------------------------------------------------------------
def parametre_etkisi(X_dev, y_dev):
    grid = {"model__learning_rate": [0.03, 0.05, 0.1, 0.2], "model__max_iter": [100, 200, 400],
            "model__max_leaf_nodes": [15, 31, 63], "model__min_samples_leaf": [10, 20, 40],
            "model__l2_regularization": [0.0, 0.1, 1.0]}
    base = make(HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED))
    rs = RandomizedSearchCV(base, grid, n_iter=20, scoring="average_precision", cv=cv,
                            random_state=SEED, n_jobs=-1).fit(X_dev, y_dev)
    r = pd.DataFrame(rs.cv_results_)
    kol = {f"param_model__{k}": k for k in ["learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf",
                                             "l2_regularization"]}
    sonuc = r[list(kol) + ["mean_test_score", "std_test_score"]].rename(columns=kol)
    sonuc = sonuc.rename(columns={"mean_test_score": "CV PR-AUC", "std_test_score": "std"})
    sonuc.insert(0, "deneme", range(1, len(sonuc) + 1))
    sonuc.round(4).to_csv(REP / "arama_sonuclari.csv", index=False)

    # Tek parametre etkisi: diğerleri en iyi değerde sabit, biri değişiyor (validation curve)
    en_iyi = rs.best_params_
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for a, (p, degerler) in zip(ax, [("model__learning_rate", [0.01, 0.03, 0.05, 0.1, 0.2, 0.4]),
                                     ("model__max_iter", [25, 50, 100, 200, 400, 800]),
                                     ("model__max_leaf_nodes", [3, 7, 15, 31, 63, 127])]):
        ort, sd = [], []
        for v in degerler:
            m = clone(base).set_params(**{**en_iyi, p: v})
            s = cross_val_score(m, X_dev, y_dev, cv=cv, scoring="average_precision", n_jobs=-1)
            ort.append(s.mean()); sd.append(s.std())
        ort, sd = np.array(ort), np.array(sd)
        a.plot(degerler, ort, "o-", color="#2b6cd4")
        a.fill_between(degerler, ort - sd, ort + sd, alpha=.2, color="#2b6cd4")
        a.axvline(en_iyi[p], ls="--", c="gray")
        a.set_xscale("log")
        a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        a.set_xticks(degerler); a.set_xticklabels([str(v) for v in degerler])
        a.set_title(p.replace("model__", ""))
        a.set_ylabel("CV PR-AUC")
    fig.suptitle("Parametre değiştikçe başarım (diğerleri en iyi değerde sabit; kesikli çizgi: seçilen değer)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG / "parametre_etkisi.png", dpi=150)
    plt.close(fig)
    print("\n[3] Arama: en iyi CV PR-AUC", round(rs.best_score_, 3), "en kötü", round(sonuc["CV PR-AUC"].min(), 3))
    return rs.best_score_, sonuc["CV PR-AUC"].min()


# ---------------------------------------------------------------------------
# 4) Confusion matrix + arıza tipine göre yakalanma
# ---------------------------------------------------------------------------
def confusion_ve_tip(model, X_test, y_test, esik, ham):
    p = model.predict_proba(X_test)[:, 1]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    for a, t in zip(ax, [0.5, esik]):
        cm = confusion_matrix(y_test, (p >= t).astype(int), labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=["arıza yok", "arıza"]).plot(ax=a, colorbar=False, cmap="Blues",
                                                                                values_format="d")
        a.set_title(f"Eşik {t:.2f}")
        a.set_xlabel("Tahmin"); a.set_ylabel("Gerçek")
    fig.suptitle("Final model (HistGB ayarlı) — test seti confusion matrix")
    kaydet(fig, "confusion_matrix.png")

    test = ham.loc[X_test.index].copy()
    test["alarm"] = (p >= esik).astype(int)
    satir = []
    for tip in TIPLER:
        g = test[(test[tip] == 1) & (test["Machine failure"] == 1)]
        satir.append({"arıza tipi": tip, "test sayısı": len(g), "yakalanan": int(g["alarm"].sum()),
                      "recall": round(g["alarm"].mean(), 3) if len(g) else None})
    g = test[(test["Machine failure"] == 1) & (test[TIPLER].sum(axis=1) == 0)]
    satir.append({"arıza tipi": "tipi belirsiz", "test sayısı": len(g), "yakalanan": int(g["alarm"].sum()),
                  "recall": round(g["alarm"].mean(), 3) if len(g) else None})
    tt = pd.DataFrame(satir)
    tt.to_csv(REP / "ariza_tipi_recall.csv", index=False)
    print("\n[4] Arıza tipine göre yakalanma (test, seçilen eşik)\n", tt.to_string(index=False))
    return p


# ---------------------------------------------------------------------------
# 5) Learning curve
# ---------------------------------------------------------------------------
def ogrenme_egrisi(final_pipe, X_dev, y_dev):
    boyut, tr, va = learning_curve(final_pipe, X_dev, y_dev, cv=cv, scoring="average_precision",
                                   train_sizes=np.linspace(0.1, 1.0, 8), n_jobs=-1, shuffle=True,
                                   random_state=SEED)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for s, ad, c in [(tr, "Eğitim", "#d9534f"), (va, "Doğrulama (CV)", "#2b6cd4")]:
        ax.plot(boyut, s.mean(1), "o-", label=ad, color=c)
        ax.fill_between(boyut, s.mean(1) - s.std(1), s.mean(1) + s.std(1), alpha=.2, color=c)
    ax.set_xlabel("Eğitim örneği sayısı"); ax.set_ylabel("PR-AUC")
    ax.set_title("Learning curve (HistGB ayarlı)"); ax.legend(); ax.set_ylim(0, 1.05)
    kaydet(fig, "ogrenme_egrisi.png")
    lc = pd.DataFrame({"egitim_boyutu": boyut, "egitim_PR-AUC": tr.mean(1).round(3),
                       "CV_PR-AUC": va.mean(1).round(3), "CV_std": va.std(1).round(3)})
    lc.to_csv(REP / "ogrenme_egrisi.csv", index=False)
    print("\n[5] Learning curve\n", lc.to_string(index=False))


# ---------------------------------------------------------------------------
# 6) Test sonuçlarının güven aralığı (bootstrap)
# ---------------------------------------------------------------------------
def bootstrap(y_test, p, esik, n=1000):
    rng = np.random.RandomState(SEED)
    y = np.asarray(y_test)
    pr, rc, pc = [], [], []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        a = (p[i] >= esik).astype(int)
        pr.append(average_precision_score(y[i], p[i]))
        rc.append(recall_score(y[i], a))
        pc.append(precision_score(y[i], a, zero_division=0))
    bt = pd.DataFrame({ad: {"değer": round(f(y, s), 3), "%95 alt": round(np.percentile(v, 2.5), 3),
                            "%95 üst": round(np.percentile(v, 97.5), 3)}
                       for ad, f, s, v in [("PR-AUC", average_precision_score, p, pr),
                                           ("Recall", recall_score, (p >= esik).astype(int), rc),
                                           ("Precision", precision_score, (p >= esik).astype(int), pc)]}).T
    bt.to_csv(REP / "bootstrap_test.csv")
    print("\n[6] Bootstrap %95 güven aralığı (test)\n", bt.to_string())


def main():
    ham = pd.read_csv(ROOT / "data" / "ai4i2020.csv")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data()
    X_dev, y_dev = pd.concat([X_train, X_val]), pd.concat([y_train, y_val])
    final = joblib.load(ROOT / "artifacts" / "model.joblib")["model"]
    esik = json.loads((ROOT / "artifacts" / "threshold.json").read_text())["threshold"]

    veri_dagilimi(ham)
    cv_ve_ilerleme(X_dev, y_dev, clone(final))
    parametre_etkisi(X_dev, y_dev)
    p = confusion_ve_tip(final, X_test, y_test, esik, ham)
    ogrenme_egrisi(clone(final), X_dev, y_dev)
    bootstrap(y_test, p, esik)


if __name__ == "__main__":
    main()
