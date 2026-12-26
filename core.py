"""core.py - cầu nối TV1 -> TV2 cho web. Chỉ GỌI code của TV1, TV2; không sửa thuật toán.
Muốn đổi thuật toán: thay core_tv1.py hoặc fruitvision/anomaly.py, web không phải sửa."""
import numpy as np, cv2
from PIL import Image, ImageOps
import core_tv1 as t1
from fruitvision import anomaly as an
import dac_trung as dt
import mo_hinh as mh

NGUONG_KIEM_TRA = 5.0
NGUONG_NHIEU = 20.0
P_KIEM_TRA = 0.35
P_HONG = 0.60

def ket_luan_anh(p):
    if p < P_KIEM_TRA: return "Bình thường"
    if p < P_HONG: return "Cần kiểm tra"
    return "Nhiều khả năng hỏng"

def doc_file(f):
    """Đọc ảnh (đường dẫn hoặc file upload) -> RGB uint8, xoay đúng chiều, thu về 800 px."""
    a = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
    return t1.thu_nho(a)

def ket_luan(p):
    if p < NGUONG_KIEM_TRA: return "Bình thường"
    if p < NGUONG_NHIEU: return "Cần kiểm tra"
    return "Nhiều vùng bất thường"

def phan_tich(anh):
    """anh: RGB uint8 đã thu nhỏ. Trả về dict: mask, qua[], overlay, canh_bao."""
    mask, _ = t1.cat_mask(anh)
    ds = an.tach_tung_qua(mask)
    cao, rong = mask.shape
    canh_bao, qua, ma_bt_tong = [], [], np.zeros(mask.shape, np.uint8)
    if not ds:
        return {"mask": mask, "qua": [], "overlay": anh, "canh_bao": ["Không tìm thấy quả trong ảnh."], "anh": anh}
    for i, q in enumerate(ds, 1):
        r = an.phat_hien_bat_thuong(anh, q["mask"])
        t = an.tinh_ty_le(q["mask"], r["ma_bt"])
        ma_bt_tong |= r["ma_bt"]
        ys, xs = np.nonzero(q["mask"])
        cb = []
        if xs.min() <= 1 or ys.min() <= 1 or xs.max() >= rong - 2 or ys.max() >= cao - 2:
            cb.append("Quả chạm mép ảnh (có thể bị cắt)")
        if q["dien_tich"] > 0.9 * cao * rong:
            cb.append("Mask chiếm gần hết ảnh, nên kiểm tra tách nền")
        qua.append({"stt": i, "dien_tich_px": t["S_dt"], "ty_le_bat_thuong": round(t["P"], 2),
                    "pixel_sang": int(r["ma_sang"].sum()), "pixel_sam": int(r["ma_sam"].sum()),
                    "ket_luan": ket_luan(t["P"]), "canh_bao": "; ".join(cb), "mask": q["mask"]})
    if len(ds) == 1 and ds[0]["dien_tich"] > 0.35 * cao * rong:
        pass
    overlay = an.ve_khoanh_vung(anh, mask, ma_bt_tong)
    f = dt.dac_trung(anh, mask)
    p = mh.xac_suat_hong(f)
    return {"mask": mask, "qua": qua, "overlay": overlay, "canh_bao": canh_bao, "anh": anh,
            "p_hong": round(p, 3), "ket_luan_anh": ket_luan_anh(p), "so_do": f}

def bang(kq, ten=""):
    return [{"file": ten, "qua": q["stt"], "dien_tich_px": q["dien_tich_px"],
             "pct_bat_thuong": q["ty_le_bat_thuong"], "p_hong": kq["p_hong"],
             "ket_luan": kq["ket_luan_anh"], "canh_bao": q["canh_bao"]}
            for q in kq["qua"]]
