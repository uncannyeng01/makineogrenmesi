"""
Makine Arızası Erken Uyarı — Streamlit demosu
Çalıştırma:  streamlit run app.py
Model yeniden eğitilmez: src/infer.py, artifacts/model.joblib ve artifacts/threshold.json dosyalarını kullanır.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from infer import load_threshold, predict_risk  # noqa: E402

ESIK = load_threshold()
try:
    _oran = json.loads((ROOT / "artifacts" / "threshold.json").read_text()).get("maliyet_orani", "10:1")
except (OSError, ValueError):
    _oran = "10:1"

# Eğitim verisindeki gerçek aralıklar (dışına çıkınca uyarı veririz)
ARALIK = {
    "hava": (295.3, 304.5), "islem": (305.7, 313.8), "devir": (1168, 2886),
    "tork": (3.8, 76.6), "asinma": (0, 253),
}

SENARYOLAR = {
    "A": dict(tip="L", hava=300.0, islem=310.0, devir=1500, tork=40.0, asinma=50),   # normal çalışma
    "B": dict(tip="L", hava=302.5, islem=311.0, devir=1300, tork=65.0, asinma=210),  # yüksek tork + aşınmış takım
}


def alarm_seviyesi(risk):
    if risk >= ESIK:
        return "YÜKSEK", "error", "Alarm: bakım ekibine haber verin."
    if risk >= ESIK / 2:
        return "ORTA", "warning", "Eşiğe yakın: yakından izleyin."
    return "DÜŞÜK", "success", "Normal çalışma."


def girdi_formu(ad, v):
    st.subheader(f"Senaryo {ad}")
    tip = st.selectbox("Ürün tipi (kalite)", ["L", "M", "H"], index=["L", "M", "H"].index(v["tip"]), key=f"tip{ad}")
    hava = st.number_input("Hava sıcaklığı [K]", 250.0, 350.0, v["hava"], 0.1, key=f"hava{ad}")
    islem = st.number_input("İşlem sıcaklığı [K]", 250.0, 350.0, v["islem"], 0.1, key=f"islem{ad}")
    devir = st.number_input("Devir [rpm]", 0, 5000, v["devir"], 10, key=f"devir{ad}")
    tork = st.number_input("Tork [Nm]", 0.0, 150.0, v["tork"], 0.5, key=f"tork{ad}")
    asinma = st.number_input("Takım aşınması [dk]", 0, 400, v["asinma"], 1, key=f"asinma{ad}")
    return dict(tip=tip, hava=hava, islem=islem, devir=devir, tork=tork, asinma=asinma)


def kontrol_et(g):
    """Mantıksız girdiler için hata, eğitim aralığı dışı için uyarı listesi döndürür."""
    hatalar, uyarilar = [], []
    if g["devir"] <= 0:
        hatalar.append("Devir 0'dan büyük olmalı.")
    if g["tork"] <= 0:
        hatalar.append("Tork 0'dan büyük olmalı.")
    if g["islem"] < g["hava"]:
        hatalar.append("İşlem sıcaklığı hava sıcaklığından düşük olamaz.")
    for k, (lo, hi) in ARALIK.items():
        if not lo <= g[k] <= hi:
            uyarilar.append(f"{k}: {g[k]} eğitim verisi aralığının ({lo}–{hi}) dışında; tahmin güvenilir olmayabilir.")
    return hatalar, uyarilar


def risk_hesapla(g):
    return predict_risk(g["tip"], g["hava"], g["islem"], g["devir"], g["tork"], g["asinma"])


def sonuc_goster(g):
    hatalar, uyarilar = kontrol_et(g)
    if hatalar:
        for h in hatalar:
            st.error(h)
        return None
    risk = risk_hesapla(g)
    seviye, tur, mesaj = alarm_seviyesi(risk)
    st.metric("Arıza riski", f"%{risk * 100:.1f}")
    getattr(st, tur)(f"Alarm seviyesi: **{seviye}** — {mesaj}")
    for u in uyarilar:
        st.caption("⚠️ " + u)
    return risk


# --------------------------------------------------------------------------- sayfa
st.set_page_config(page_title="Makine Arızası Erken Uyarı", layout="wide")
st.title("Makine Arızası Erken Uyarı")
st.write(
    f"Sensör değerlerini girin; model 0–1 arası bir arıza riski verir. "
    f"Risk **{ESIK:.2f}** eşiğinin üstündeyse alarm verilir. Eşik, kaçırılan arıza : yanlış alarm maliyet "
    f"oranı **{_oran}** varsayımıyla toplam maliyeti en aza indirecek şekilde seçildi."
)
st.caption("Veri: UCI AI4I 2020 Predictive Maintenance — **sentetik** (bilgisayarla üretilmiş) bir veri setidir.")

kolonlar = st.columns(2)
girdiler, riskler = {}, {}
for kol, (ad, v) in zip(kolonlar, SENARYOLAR.items()):
    with kol:
        girdiler[ad] = girdi_formu(ad, v)
        riskler[ad] = sonuc_goster(girdiler[ad])

if None not in riskler.values():
    fark = riskler["B"] - riskler["A"]
    st.info(f"Senaryo B'nin riski, A'ya göre **{fark * 100:+.1f} puan** farklı.")

# --------------------------------------------------------------------------- kritik sensör grafiği
st.header("Kritik sensör: değeri değişince risk nasıl değişir?")
sensor_adlari = {"tork": "Tork [Nm]", "asinma": "Takım aşınması [dk]", "devir": "Devir [rpm]", "hava": "Hava sıcaklığı [K]"}
secim = st.selectbox("Sensör", list(sensor_adlari), format_func=sensor_adlari.get)
lo, hi = ARALIK[secim]
noktalar = [lo + (hi - lo) * i / 60 for i in range(61)]
egri = {}
for ad, g in girdiler.items():
    if kontrol_et(g)[0]:
        continue
    egri[f"Senaryo {ad}"] = [risk_hesapla({**g, secim: x}) for x in noktalar]
if egri:
    grafik = pd.DataFrame(egri, index=pd.Index(noktalar, name=sensor_adlari[secim]))
    grafik["Alarm eşiği"] = ESIK
    st.line_chart(grafik)
    st.caption("Diğer sensörler senaryodaki değerinde sabit tutulup yalnız seçilen sensör değiştirildi.")

sekil = ROOT / "reports" / "figures" / "sensor_onemi.png"
if sekil.exists():
    with st.expander("Genel olarak hangi sensör ne kadar etkili? (permutation importance)"):
        st.image(str(sekil))
