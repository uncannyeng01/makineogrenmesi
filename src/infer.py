import json
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_bundle = joblib.load(ROOT / "artifacts" / "model.joblib")
_model = _bundle["model"]


def load_threshold():
    p = ROOT / "artifacts" / "threshold.json"
    return json.loads(p.read_text())["threshold"] if p.exists() else 0.5


def predict_risk(tip, hava_sic, islem_sic, devir, tork, takim_asinmasi):
    """Arıza riskini 0-1 arası döndürür. tip: 'L', 'M' veya 'H'."""
    if tip not in ("L", "M", "H"):
        raise ValueError("tip 'L', 'M' veya 'H' olmalı")
    vals = [hava_sic, islem_sic, devir, tork, takim_asinmasi]
    if any(v is None for v in vals) or any(float(v) < 0 for v in vals):
        raise ValueError("Sensör değerleri boş veya negatif olamaz")
    row = pd.DataFrame([{
        "Type": tip,
        "Air temperature [K]": float(hava_sic),
        "Process temperature [K]": float(islem_sic),
        "Rotational speed [rpm]": float(devir),
        "Torque [Nm]": float(tork),
        "Tool wear [min]": float(takim_asinmasi),
    }])
    return float(_model.predict_proba(row)[0, 1])
