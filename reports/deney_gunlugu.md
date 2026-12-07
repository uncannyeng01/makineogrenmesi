# Deney Günlüğü

Tüm deneyler `random_state=42`, stratified %60/%20/%20 bölme. Ana ölçü PR-AUC (dengesiz veri: %3,4 arıza).

| # | Deney | Nerede | Sonuç | Karar |
|---|---|---|---|---|
| 1 | Dummy (hep çoğunluk) | validation | PR-AUC 0,034, recall 0 | Alt sınır |
| 2 | Lojistik Regresyon, class_weight=balanced | validation | PR-AUC 0,368, recall 0,82, precision 0,14 | Çok yanlış alarm; baseline |
| 3 | Random Forest (300 ağaç, balanced) | validation | PR-AUC 0,647 | Güçlü aday |
| 4 | HistGradientBoosting (balanced) | validation | PR-AUC 0,717 | En iyi aday |
| 5 | 5 parçalı CV (train+val) | CV | LogReg 0,445 · RF 0,745 · HistGB 0,811 (±0,036) | Sıralama tek bölmeyle tutarlı |
| 6 | RandomizedSearchCV, 20 deneme × 5 parça | CV | HistGB 0,826 · RF 0,800 | Final: ayarlı HistGB |
| 7 | Eşik taraması 0,01–0,99, maliyet 5:1 / 10:1 / 20:1 | validation (train ile eğitilmiş final ayar) | En iyi eşik 0,12 / 0,05 / 0,05 | 10:1 varsayımı → eşik 0,05 |
| 8 | Final test (tek sefer) | test | PR-AUC 0,845, eşik 0,05'te recall 0,79, precision 0,66, maliyet 168 (Dummy 680) | Raporlanan sonuç |
| 9 | Permutation importance | test | Tork > hava sıc. > devir > takım aşınması > işlem sıc. > tip | Rapor yorumu |
| 10 | Hata analizi | test | 14 kaçırılan arızanın 8'i TWF (rastgele takım aşınması arızası) | Kısıt olarak raporla |

Notlar:
- Erdem'in Colab defterindeki RandomForest validation PR-AUC'si (0,698) `src/train.py` ile yerelde 0,647 çıktı; fark scikit-learn
  sürüm farkından kaynaklanıyor. Raporda `src/train.py` sonuçları (requirements.txt sürümleri) kullanılır.
- Eşik, final modelin train+val ile yeniden eğitilmiş hali yerine yalnız train ile eğitilmiş aynı ayarlı modelin validation
  tahminleriyle seçildi; aksi halde validation "ezberlenmiş" olur ve eşik iyimser çıkar.
- SMOTE denenmedi (opsiyonel); dengesizlik class_weight="balanced" ile ele alındı.
