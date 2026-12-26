"""mo_hinh.py - mô hình nhận biết quả hỏng từ các số đo màu (dac_trung.py).
Mô hình: HistGradientBoosting (cây quyết định tăng cường, rất nhỏ). Huấn luyện từ du_lieu_huan_luyen.csv
(cột file, các số đo, nhan = tuoi/hong/kho). Ảnh 'kho' không dùng để huấn luyện.
Tự huấn luyện lại nếu chưa có file mô hình hoặc phiên bản sklearn khác (mất vài giây)."""
import os, csv
import numpy as np
import joblib, sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

THU_MUC = os.path.dirname(os.path.abspath(__file__))
CSV_HL = os.path.join(THU_MUC, "du_lieu_huan_luyen.csv")
FILE_MH = os.path.join(THU_MUC, "mo_hinh_hong.joblib")

def tao_mo_hinh():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.06, max_iter=250,
                                          class_weight="balanced", random_state=0)

def doc_du_lieu(chi_nhan=("tuoi", "hong")):
    R = list(csv.DictReader(open(CSV_HL, encoding="utf-8")))
    cot = [c for c in R[0] if c not in ("file", "nhan")]
    R = [r for r in R if r["nhan"] in chi_nhan]
    X = np.array([[float(r[c]) for c in cot] for r in R]); y = np.array([r["nhan"] == "hong" for r in R])
    return cot, X, y, [r["file"] for r in R]

def huan_luyen():
    cot, X, y, _ = doc_du_lieu()
    mh = tao_mo_hinh().fit(X, y)
    joblib.dump({"mh": mh, "cot": cot, "sk": sklearn.__version__}, FILE_MH)
    return {"mh": mh, "cot": cot, "sk": sklearn.__version__}

_CACHE = {}
def tai_mo_hinh():
    if "m" in _CACHE: return _CACHE["m"]
    d = None
    if os.path.exists(FILE_MH):
        try:
            d = joblib.load(FILE_MH)
            if d.get("sk") != sklearn.__version__: d = None
        except Exception:
            d = None
    if d is None: d = huan_luyen()
    _CACHE["m"] = d
    return d

def xac_suat_hong(f):
    """f: dict số đo từ dac_trung.dac_trung -> xác suất quả hỏng (0..1)."""
    d = tai_mo_hinh()
    x = np.array([[f[c] for c in d["cot"]]])
    return float(d["mh"].predict_proba(x)[0, 1])
