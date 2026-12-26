"""
fruitvision/eval/metrics_anomaly.py (TV2)
Đánh giá vùng bất thường phát hiện được so với đáp án giả lập: IoU, Dice, Precision, Recall.
"""
import numpy as np
import pandas as pd


def chi_so(du_doan, dap_an):
    """Các chỉ số trên mask nhị phân (cùng kích thước)."""
    assert du_doan.shape == dap_an.shape, "mask khác kích thước"
    p, t = du_doan > 0, dap_an > 0
    tp = int((p & t).sum()); fp = int((p & ~t).sum()); fn = int((~p & t).sum())
    return {"IoU": tp / max(tp + fp + fn, 1), "Dice": 2 * tp / max(2 * tp + fp + fn, 1),
            "Precision": tp / max(tp + fp, 1), "Recall": tp / max(tp + fn, 1),
            "Pixel đáp án": int(t.sum()), "Pixel dự đoán": int(p.sum())}


def bang_chi_so(ket_qua):
    """ket_qua: {tên: (du_doan, dap_an)} -> DataFrame."""
    return pd.DataFrame({k: chi_so(*v) for k, v in ket_qua.items()}).T.round(3)
