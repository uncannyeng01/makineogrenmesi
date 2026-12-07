import sys
from pathlib import Path
import joblib
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from infer import predict_risk  # noqa: E402

LEAK = {"TWF", "HDF", "PWF", "OSF", "RNF", "UDI", "Product ID", "Machine failure"}


def test_sizinti_sutunu_yok():
    feats = set(joblib.load(ROOT / "artifacts" / "model.joblib")["features"])
    assert not feats & LEAK


def test_cikti_0_1_araliginda():
    r = predict_risk("M", 300, 310, 1500, 40, 100)
    assert 0.0 <= r <= 1.0


def test_yuksek_tork_asinma_daha_riskli():
    dusuk = predict_risk("L", 300, 310, 1500, 35, 20)
    yuksek = predict_risk("L", 300, 310, 1300, 70, 240)
    assert yuksek > dusuk


def test_gecersiz_tip_hata():
    with pytest.raises(ValueError):
        predict_risk("X", 300, 310, 1500, 40, 100)


def test_negatif_deger_hata():
    with pytest.raises(ValueError):
        predict_risk("L", 300, 310, -5, 40, 100)


def test_girdi_semasi():
    """Model tam olarak bu 6 girdiyi bu sırayla bekler."""
    feats = joblib.load(ROOT / "artifacts" / "model.joblib")["features"]
    assert feats == ["Type", "Air temperature [K]", "Process temperature [K]",
                     "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]


def test_esik_dosyasi_gecerli():
    import json
    esik = json.loads((ROOT / "artifacts" / "threshold.json").read_text())["threshold"]
    assert 0.0 < esik < 1.0
