"""
fruitvision/color_analysis.py  (TV2 - Nhiệm vụ 1)
Lọc trung vị + phân tích màu sắc của quả.
Quy ước: ảnh là RGB uint8 (đúng như TV1: KET_QUA[ten]["prep"]["image_color"]),
mask là mảng 0/1 cùng kích thước ảnh. Mọi thống kê CHỈ tính trên pixel trong mask.
"""
import cv2
import numpy as np
import pandas as pd
from skimage.color import rgb2lab


def kiem_tra_dau_vao(anh, mask):
    """Kiểm tra ảnh/mask hợp lệ, trả về mask dạng uint8 0/1."""
    if anh is None or mask is None:
        raise ValueError("Ảnh hoặc mask bị rỗng (None).")
    if anh.ndim != 3 or anh.shape[2] != 3:
        raise ValueError("Ảnh phải là RGB 3 kênh, nhận được shape %s" % (anh.shape,))
    if anh.shape[:2] != mask.shape[:2]:
        raise ValueError("Ảnh %s và mask %s khác kích thước." % (anh.shape[:2], mask.shape[:2]))
    m = (mask > 0).astype(np.uint8)
    if m.sum() == 0:
        raise ValueError("Mask không có pixel nào thuộc quả.")
    return m


def loc_trung_vi(anh, mask, kich_thuoc=5):
    """
    Lọc trung vị (cv2.medianBlur) trên vùng quả.
    - Trước khi lọc, nền được thay bằng màu trung vị của quả để màu nền
      không "lem" vào mép quả.
    - Sau khi lọc chỉ lấy lại pixel trong mask; ngoài mask giữ nguyên ảnh gốc
      => mask của TV1 không bị thay đổi.
    - Kernel 3 hoặc 5 (nhỏ) để vẫn giữ đốm mốc/đốm thối nhỏ.
    """
    mask = kiem_tra_dau_vao(anh, mask)
    if kich_thuoc not in (3, 5):
        raise ValueError("kich_thuoc chỉ nên là 3 hoặc 5.")
    tam = anh.copy()
    mau_giua = np.median(anh[mask > 0], axis=0).astype(np.uint8)
    tam[mask == 0] = mau_giua
    loc = cv2.medianBlur(tam, kich_thuoc)
    ra = anh.copy()
    ra[mask > 0] = loc[mask > 0]
    return ra


def chuyen_khong_gian(anh):
    """
    Trả về (rgb, hsv, lab):
      rgb: float 0-255
      hsv: H độ 0-360, S 0-1, V 0-1
      lab: L 0-100, a, b (skimage, giống TV1)
    """
    hsv8 = cv2.cvtColor(anh, cv2.COLOR_RGB2HSV)
    hsv = np.stack([hsv8[..., 0] * 2.0, hsv8[..., 1] / 255.0, hsv8[..., 2] / 255.0], -1)
    lab = rgb2lab(anh)
    return anh.astype(np.float32), hsv.astype(np.float32), lab.astype(np.float32)


def _trung_binh_hue(h_do):
    """Trung bình vòng của Hue (độ), vì 359 và 1 là hai màu rất gần nhau."""
    r = np.deg2rad(h_do)
    return float(np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360)


KENH = [("R", "rgb", 0), ("G", "rgb", 1), ("B", "rgb", 2),
        ("H", "hsv", 0), ("S", "hsv", 1), ("V", "hsv", 2),
        ("L", "lab", 0), ("A", "lab", 1), ("B (LAB)", "lab", 2)]


def phan_tich_mau(anh, mask):
    """
    Thống kê màu của các pixel trong mask: mean, median, min, max, std
    cho 9 kênh R,G,B,H,S,V,L,A,B(LAB). Trả về DataFrame (mỗi hàng = 1 kênh).
    """
    mask = kiem_tra_dau_vao(anh, mask)
    rgb, hsv, lab = chuyen_khong_gian(anh)
    kg = {"rgb": rgb, "hsv": hsv, "lab": lab}
    dong = []
    for ten, ten_kg, i in KENH:
        v = kg[ten_kg][..., i][mask > 0]
        tb = _trung_binh_hue(v) if ten == "H" else float(v.mean())
        dong.append({"Kênh": ten, "Trung bình": tb, "Trung vị": float(np.median(v)),
                     "Min": float(v.min()), "Max": float(v.max()), "Độ lệch chuẩn": float(v.std())})
    return pd.DataFrame(dong).set_index("Kênh").round(3)


def bang_so_sanh(anh_goc, anh_loc, mask):
    """Bảng 'Thông số | Ảnh ban đầu | Ảnh sau lọc trung vị' như yêu cầu 3.3."""
    a = phan_tich_mau(anh_goc, mask)
    b = phan_tich_mau(anh_loc, mask)
    dong = []
    for k in a.index:
        dong.append(["Mean " + k, a.loc[k, "Trung bình"], b.loc[k, "Trung bình"]])
    for k in ["R", "G", "B", "L"]:
        dong.append(["Độ lệch chuẩn " + k, a.loc[k, "Độ lệch chuẩn"], b.loc[k, "Độ lệch chuẩn"]])
    df = pd.DataFrame(dong, columns=["Thông số", "Ảnh ban đầu", "Ảnh sau lọc trung vị"])
    df["Chênh lệch"] = (df["Ảnh sau lọc trung vị"] - df["Ảnh ban đầu"]).round(3)
    return df.set_index("Thông số")


def phan_nhom_mau(anh, mask, k=4, ten_nhom=None):
    """
    Chia các pixel của quả thành k nhóm màu bằng K-means trong không gian LAB.
    Chỉ dùng pixel trong mask. Trả về:
      nhan  : ảnh nhãn (-1 = nền, 0..k-1 = nhóm)
      bang  : DataFrame (nhóm, số pixel, %, màu RGB trung bình, tên gọi gợi ý)
      tam   : màu RGB đại diện mỗi nhóm
    ten_nhom: hàm (h,s,v) -> tên, dùng để gọi tên nhóm (do damage_detection cung cấp).
    """
    mask = kiem_tra_dau_vao(anh, mask)
    _, hsv, lab = chuyen_khong_gian(anh)
    idx = mask > 0
    dac_trung = np.stack([lab[..., 0][idx] * 0.5, lab[..., 1][idx], lab[..., 2][idx]], 1).astype(np.float32)
    k = int(max(2, min(k, len(dac_trung))))
    cv2.setRNGSeed(0)
    tc = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, nh, _ = cv2.kmeans(dac_trung, k, None, tc, 3, cv2.KMEANS_PP_CENTERS)
    nh = nh.ravel()
    nhan = np.full(mask.shape, -1, np.int32)
    nhan[idx] = nh
    tong = int(idx.sum())
    dong, tam = [], []
    for j in range(k):
        sel = nhan == j
        n = int(sel.sum())
        if n == 0:
            continue
        rgb_tb = anh[sel].mean(0)
        hh = _trung_binh_hue(hsv[..., 0][sel]); ss = float(hsv[..., 1][sel].mean()); vv = float(hsv[..., 2][sel].mean())
        ten = ten_nhom(hh, ss, vv) if ten_nhom else ""
        dong.append({"Nhóm": j, "Số pixel": n, "Tỷ lệ %": round(100 * n / tong, 2),
                     "R": int(rgb_tb[0]), "G": int(rgb_tb[1]), "B": int(rgb_tb[2]), "Gợi ý": ten})
        tam.append((j, rgb_tb))
    return nhan, pd.DataFrame(dong).set_index("Nhóm"), dict(tam)


def tien_xu_ly(anh, mask, k_loc=3, song_phuong=(9, 75, 75), kiem_phan_xa=True,
               phan_xa_V=0.96, phan_xa_S=0.10, phan_xa_L=92.0, phan_xa_dt_max=0.005, phan_xa_kc_max=0.03):
    """
    Bước 1: giảm nhiễu nhưng giữ biên vùng hỏng.
      1) lọc trung vị (kernel nhỏ 3 để giữ đốm nhỏ)
      2) cv2.bilateralFilter(9,75,75): làm phẳng nếp nhăn vỏ, GIỮ biên lành/hỏng
      3) (tùy chọn) khử điểm phản sáng bằng cv2.inpaint - chỉ cho đốm RẤT sáng (V,L cao, S thấp),
         NHỎ (<2% diện tích quả) và NHẴN (ít kết cấu). Mốc trắng có kết cấu xù xì/diện tích lớn hơn nên không bị xóa.
    Chỉ thay đổi pixel trong mask; ngoài mask giữ nguyên ảnh gốc.
    Trả về (anh_trung_vi, anh_tien_xu_ly, mask_phan_xa).
    """
    mask = kiem_tra_dau_vao(anh, mask)
    anh_tv = loc_trung_vi(anh, mask, k_loc)
    tam = anh_tv.copy()
    tam[mask == 0] = np.median(anh[mask > 0], axis=0).astype(np.uint8)
    d, sc, ss = song_phuong
    bl = cv2.bilateralFilter(tam, d, sc, ss)
    ma_px = np.zeros(mask.shape, np.uint8)
    if kiem_phan_xa:
        _, hsv, lab = chuyen_khong_gian(bl)
        cv_ = ((hsv[..., 2] > phan_xa_V) & (hsv[..., 1] < phan_xa_S) & (lab[..., 0] > phan_xa_L) & (mask > 0)).astype(np.uint8)
        v = hsv[..., 2]
        tb = cv2.blur(v, (7, 7)); kc = np.sqrt(np.maximum(cv2.blur(v * v, (7, 7)) - tb * tb, 0))
        vt = chuyen_khong_gian(tam)[1][..., 2]
        tb = cv2.blur(vt, (7, 7)); kc = np.sqrt(np.maximum(cv2.blur(vt * vt, (7, 7)) - tb * tb, 0))
        n, nhan, th, _ = cv2.connectedComponentsWithStats(cv_, connectivity=8)
        for i in range(1, n):
            c = nhan == i
            if th[i, cv2.CC_STAT_AREA] < phan_xa_dt_max * mask.sum() and vt[c].std() < phan_xa_kc_max:
                ma_px[c] = 1
        if ma_px.any():
            ma_px = cv2.dilate(ma_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) & mask
            bl = cv2.inpaint(bl, ma_px, 5, cv2.INPAINT_TELEA)
    ra = anh.copy()
    ra[mask > 0] = bl[mask > 0]
    return anh_tv, ra, ma_px
