# Makine Arızası Erken Uyarı

Sensör ölçümlerinden (sıcaklıklar, devir, tork, takım aşınması) makinenin arıza riskini 0–1 arası tahmin eden,
alarm eşiğini yanlış alarm / kaçırılan arıza maliyetine göre seçen ve sonucu Streamlit arayüzünde gösteren proje.

> **Veri sentetiktir:** UCI AI4I 2020 Predictive Maintenance veri seti gerçek bir makineden değil, gerçekçi olacak
> şekilde bilgisayarla üretilmiştir (10.000 satır, %3,4 arıza).

## Kurulum
```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Veri
UCI sayfasından indirip `data/ai4i2020.csv` olarak koyun (veri GitHub'a eklenmez):
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

## Çalıştırma
```bash
python src/train.py      # modelleri eğitir, CV + parametre ayarı, artifacts/model.joblib ve predictions.csv
python src/evaluate.py   # metrikler, eşik-maliyet analizi, threshold.json, test sonucu, grafikler (reports/)
python src/analiz.py     # dağılımlar, CV sapması, parametre etkisi, confusion matrix, learning curve
pytest -q                # testler
streamlit run app.py     # demo
```
`artifacts/` klasöründeki model ve eşik dosyaları repoda olduğu için demo, eğitim yapmadan doğrudan çalışır.

## Yöntem (kısaca)
- Girdiler: Type, Air temperature, Process temperature, Rotational speed, Torque, Tool wear.
  **Sızıntıyı önlemek için** TWF, HDF, PWF, OSF, RNF (arıza tipleri) ile UDI ve Product ID modele verilmez.
- Stratified bölme %60 train / %20 validation / %20 test, `random_state=42`.
- Modeller: Dummy, Lojistik Regresyon (baseline), Random Forest, HistGradientBoosting (class_weight="balanced").
- 5 parçalı stratified CV ve RandomizedSearchCV yalnız train+validation üzerinde; test setine yalnız en sonda bir kez bakılır.
- Eşik, final modelin **yalnız train ile eğitilmiş** halinin validation tahminleri üzerinde,
  toplam maliyet = 10 × kaçırılan arıza + 1 × yanlış alarm en küçük olacak şekilde seçilir (5:1 ve 20:1 de denendi).

## Dosyalar
| Dosya | Açıklama |
|---|---|
| `erdem_model.ipynb` | Keşifsel analiz ve ilk modeller (Colab) |
| `src/train.py` | Eğitim hattı (defterin yerel, tekrar üretilebilir hali) |
| `src/evaluate.py` | Metrikler, maliyet/eşik, test, permutation importance, hata analizi |
| `src/analiz.py` | Veri dağılımları, CV sapması, parametre etkisi, confusion matrix, learning curve, bootstrap |
| `src/infer.py` | `predict_risk(tip, hava_sic, islem_sic, devir, tork, takim_asinmasi)` |
| `app.py` | Streamlit demosu |
| `artifacts/` | model.joblib, predictions.csv, threshold.json, sonuç tabloları |
| `reports/` | Grafikler ve sonuç tabloları |
