"""
evaluate.py  —  Tuğçe'nin dosyası (değerlendirme + maliyet + eşik)

Bu dosya modeli EĞİTMEZ. Erdem'in ürettiği artifacts/predictions.csv dosyasını okur:
    sütunlar: row_id, split, model, y_true, y_proba
      split   -> "val" veya "test"
      y_true  -> gerçek cevap (1 = arıza, 0 = arıza yok)
      y_proba -> modelin verdiği risk skoru (0 ile 1 arası)

Çalıştırma (proje klasöründe, sanal ortam açıkken):
    python src/evaluate.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # grafikleri ekrana değil dosyaya çiz
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_score, recall_score, f1_score, balanced_accuracy_score,
    average_precision_score, confusion_matrix, precision_recall_curve,
)

PROJE = Path(__file__).resolve().parent.parent
TAHMIN_DOSYASI = PROJE / "artifacts" / "predictions.csv"
ESIK_DOSYASI = PROJE / "artifacts" / "threshold.json"
GRAFIK_KLASORU = PROJE / "reports" / "figures"

# DEĞİŞTİRİLEBİLİR AYAR — maliyet varsayımı: kaçırılan arıza (FN) 10 birim, yanlış alarm (FP) 1 birim.
# Değiştirince: python src/evaluate.py (eşik yeniden seçilir) ve python src/analiz.py
KACIRMA_MALIYETI = 10
YANLIS_ALARM_MALIYETI = 1


# ---------------------------------------------------------------------------
# 1) Temel metrikler  (2-3 Aralık görevi)
# ---------------------------------------------------------------------------
def alarm_uret(y_proba, esik):
    """Skor eşikten büyük veya eşitse alarm (1), değilse 0."""
    return (np.asarray(y_proba) >= esik).astype(int)


def metrikler(y_true, y_proba, esik=0.5):
    """Bir eşikte tüm metrikleri tek sözlükte döndürür."""
    y_pred = alarm_uret(y_proba, esik)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "esik": esik,
        "precision": precision_score(y_true, y_pred, zero_division=0),  # alarmların kaçı gerçek?
        "recall": recall_score(y_true, y_pred, zero_division=0),        # arızaların kaçını yakaladık?
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "pr_auc": average_precision_score(y_true, y_proba),             # eşikten bağımsız ana ölçü
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def pr_egrisi_ciz(df_val, dosya_adi="pr_egrisi.png"):
    """Her model için precision-recall eğrisini aynı grafikte çizer."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for model, g in df_val.groupby("model"):
        p, r, _ = precision_recall_curve(g["y_true"], g["y_proba"])
        auc = average_precision_score(g["y_true"], g["y_proba"])
        ax.plot(r, p, label=f"{model} (PR-AUC={auc:.3f})")
    oran = df_val["y_true"].mean()
    ax.axhline(oran, ls="--", c="gray", label=f"rastgele tahmin ({oran:.3f})")
    ax.set_xlabel("Recall (yakalanan arıza oranı)")
    ax.set_ylabel("Precision (doğru alarm oranı)")
    ax.set_title("Precision-Recall eğrisi (validation)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(GRAFIK_KLASORU / dosya_adi, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2) Maliyet ve eşik taraması  (4-7 Aralık görevi)
# ---------------------------------------------------------------------------
def maliyet(y_true, y_proba, esik, kacirma=KACIRMA_MALIYETI, yanlis_alarm=YANLIS_ALARM_MALIYETI):
    """Toplam maliyet = FN x kaçırma maliyeti + FP x yanlış alarm maliyeti."""
    y_true = np.asarray(y_true)
    y_pred = alarm_uret(y_proba, esik)
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return fn * kacirma + fp * yanlis_alarm


def esik_tara(y_true, y_proba, kacirma=KACIRMA_MALIYETI, yanlis_alarm=YANLIS_ALARM_MALIYETI):
    """Eşiği 0.01'den 0.99'a kadar değiştirip her eşikte maliyeti ve metrikleri hesaplar."""
    satirlar = []
    for esik in np.round(np.arange(0.01, 1.00, 0.01), 2):
        m = metrikler(y_true, y_proba, esik)
        m["maliyet"] = maliyet(y_true, y_proba, esik, kacirma, yanlis_alarm)
        satirlar.append(m)
    return pd.DataFrame(satirlar)


def en_iyi_esik(tarama):
    """En düşük maliyetli satır (eşitlikte küçük eşik seçilir: arıza kaçırmamak daha önemli)."""
    return tarama.loc[tarama["maliyet"].idxmin()]


def maliyet_esik_grafigi(taramalar, baslik, dosya_adi):
    """taramalar: {etiket: tarama_df}. Her biri için eşik-maliyet çizgisi ve en iyi nokta."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for etiket, t in taramalar.items():
        en_iyi = en_iyi_esik(t)
        ax.plot(t["esik"], t["maliyet"], label=f"{etiket}  (en iyi eşik={en_iyi['esik']:.2f})")
        ax.scatter([en_iyi["esik"]], [en_iyi["maliyet"]], zorder=3)
    ax.set_xlabel("Eşik (bu skorun üstünde alarm)")
    ax.set_ylabel("Toplam maliyet")
    ax.set_title(baslik)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(GRAFIK_KLASORU / dosya_adi, dpi=150)
    plt.close(fig)


def oran_analizi(y_true, y_proba, oranlar=(5, 10, 20)):
    """5:1, 10:1, 20:1 (ve seçilen) maliyet oranlarında en iyi eşik değişiyor mu?"""
    satirlar, taramalar = [], {}
    for oran in sorted(set(oranlar) | {KACIRMA_MALIYETI}):
        t = esik_tara(y_true, y_proba, kacirma=oran, yanlis_alarm=YANLIS_ALARM_MALIYETI)
        taramalar[f"{oran}:{YANLIS_ALARM_MALIYETI}"] = t
        b = en_iyi_esik(t)
        satirlar.append({
            "oran (FN:FP)": f"{oran}:{YANLIS_ALARM_MALIYETI}", "en_iyi_esik": b["esik"], "maliyet": b["maliyet"],
            "precision": round(b["precision"], 3), "recall": round(b["recall"], 3),
            "FN": b["FN"], "FP": b["FP"],
        })
    return pd.DataFrame(satirlar), taramalar


# ---------------------------------------------------------------------------
# 3) Sensör önemi (permutation importance) ve hata analizi
# ---------------------------------------------------------------------------
SENSORLER = {"Type": "Tip (L/M/H)", "Air temperature [K]": "Hava sıcaklığı",
             "Process temperature [K]": "İşlem sıcaklığı", "Rotational speed [rpm]": "Devir",
             "Torque [Nm]": "Tork", "Tool wear [min]": "Takım aşınması"}


def sensor_onemi(model, X, y, dosya_adi="sensor_onemi.png"):
    """Bir sensörü karıştırınca PR-AUC ne kadar düşüyor? Çok düşüyorsa o sensör önemli."""
    from sklearn.inspection import permutation_importance
    r = permutation_importance(model, X, y, scoring="average_precision", n_repeats=20, random_state=42, n_jobs=-1)
    onem = pd.DataFrame({"sensor": [SENSORLER[c] for c in X.columns],
                         "onem": r.importances_mean, "std": r.importances_std}).sort_values("onem")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(onem["sensor"], onem["onem"], xerr=onem["std"], color="#3b6fd4")
    ax.set_xlabel("PR-AUC'deki düşüş (karıştırınca)")
    ax.set_title("Hangi sensör ne kadar etkili? (permutation importance, test seti)")
    fig.tight_layout()
    fig.savefig(GRAFIK_KLASORU / dosya_adi, dpi=150)
    plt.close(fig)
    return onem.sort_values("onem", ascending=False)


def hata_analizi(X, y_true, y_proba, esik):
    """Kaçırılan arızalar (gerçek 1, alarm yok) ile yakalananları karşılaştır."""
    d = X.copy()
    d["y_true"], d["risk"] = np.asarray(y_true), np.asarray(y_proba)
    ariza = d[d["y_true"] == 1]
    kacan = ariza[ariza["risk"] < esik]
    yakalanan = ariza[ariza["risk"] >= esik]
    karsilastirma = pd.DataFrame({"kaçırılan (ortalama)": kacan.drop(columns=["Type"]).mean(),
                                  "yakalanan (ortalama)": yakalanan.drop(columns=["Type"]).mean()}).round(2)
    return kacan, karsilastirma


# ---------------------------------------------------------------------------
# 4) Hepsini çalıştır
# ---------------------------------------------------------------------------
def main():
    import joblib
    import sys
    sys.path.insert(0, str(PROJE / "src"))
    from train import split_data

    GRAFIK_KLASORU.mkdir(parents=True, exist_ok=True)
    RAPOR = PROJE / "reports"
    df = pd.read_csv(TAHMIN_DOSYASI)
    val, test = df[df["split"] == "val"], df[df["split"] == "test"]

    # (a) Modelleri validation'da karşılaştır
    print("\n=== Modeller (validation, eşik 0.5) ===")
    tablo = pd.DataFrame([{"model": m, **metrikler(g["y_true"], g["y_proba"], 0.5)} for m, g in val.groupby("model")])
    print(tablo.round(3).sort_values("pr_auc", ascending=False).to_string(index=False))
    pr_egrisi_ciz(val)

    # (b) Eşik: FINAL modelin VALIDATION tahminleriyle seçilir (test'e bakılmaz)
    final_model = [m for m in df["model"].unique() if m.startswith("FINAL_")][0]
    g = val[val["model"] == final_model]
    print(f"\n=== Maliyet analizi ({final_model}, validation) ===")
    oran_tablo, taramalar = oran_analizi(g["y_true"], g["y_proba"])
    print(oran_tablo.to_string(index=False))
    maliyet_esik_grafigi(taramalar, f"Eşik-maliyet ({final_model}, validation)", "maliyet_esik.png")
    oran_tablo.to_csv(RAPOR / "maliyet_tablosu.csv", index=False)
    oran_adi = f"{KACIRMA_MALIYETI}:{YANLIS_ALARM_MALIYETI}"
    esik = float(oran_tablo[oran_tablo["oran (FN:FP)"] == oran_adi].iloc[0]["en_iyi_esik"])
    ESIK_DOSYASI.write_text(json.dumps({"threshold": esik, "model": final_model,
                                        "maliyet_orani": oran_adi}, indent=2))
    print(f"Seçilen eşik ({oran_adi}): {esik:.2f}  -> {ESIK_DOSYASI.name}")

    # (c) TEST: tek seferlik final sınav. Hepsi aynı test setinde; Dummy de baseline olarak eklenir.
    satirlar = [{"model": "Dummy (hep 'arıza yok')", "eşik": 0.5,
                 **metrikler(test.groupby("row_id")["y_true"].first(), np.zeros(test["row_id"].nunique()), 0.5)}]
    for m, gt in test.groupby("model"):
        satirlar.append({"model": m, "eşik": 0.5, **metrikler(gt["y_true"], gt["y_proba"], 0.5)})
    gt = test[test["model"] == final_model]
    satirlar.append({"model": f"{final_model} (seçilen eşik)", "eşik": esik, **metrikler(gt["y_true"], gt["y_proba"], esik)})
    test_tablo = pd.DataFrame(satirlar).drop(columns=["esik"])
    test_tablo[f"maliyet ({oran_adi})"] = KACIRMA_MALIYETI * test_tablo["FN"] + YANLIS_ALARM_MALIYETI * test_tablo["FP"]
    test_tablo.round(3).to_csv(RAPOR / "test_karsilastirma.csv", index=False)
    print("\n=== TEST SETİ (final, tek sefer) ===")
    print(test_tablo.round(3).to_string(index=False))

    # (d) Sensör önemi + hata analizi (final model, test seti)
    paket = joblib.load(PROJE / "artifacts" / "model.joblib")
    _, _, X_test, _, _, y_test = split_data()
    proba = paket["model"].predict_proba(X_test)[:, 1]
    onem = sensor_onemi(paket["model"], X_test, y_test)
    onem.round(4).to_csv(RAPOR / "sensor_onemi.csv", index=False)
    print("\n=== Sensör önemi ===\n", onem.round(4).to_string(index=False))
    kacan, karsilastirma = hata_analizi(X_test, y_test, proba, esik)
    kacan.round(3).to_csv(RAPOR / "kacirilan_arizalar.csv")
    print(f"\n=== Hata analizi: {len(kacan)} kaçırılan arıza ===\n", karsilastirma)
    print("\nKaçırılan örnekler:\n", kacan.round(3).head(10).to_string())

    # Arıza tipleriyle birlikte (yalnız yorum için, modele girmez)
    ham = pd.read_csv(PROJE / "data" / "ai4i2020.csv")
    tipler = ham.loc[kacan.index, ["TWF", "HDF", "PWF", "OSF", "RNF"]].sum()
    print("\nKaçırılan arızaların tipi:\n", tipler.to_string())


if __name__ == "__main__":
    main()
