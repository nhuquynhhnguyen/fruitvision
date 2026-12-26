"""
fruitvision/anomaly.py  (TV2)
Phát hiện VÙNG BẤT THƯỜNG về màu sắc bên trong mask đối tượng của TV1.
Không nhận dạng loại quả, không kết luận chất lượng/y tế - chỉ mô tả vùng khác màu.

Hai nhóm bất thường:
  - SÁNG/TRẮNG : ít bão hòa màu và sáng hơn hẳn màu chủ đạo (vd lớp phấn/xơ trắng)
  - SẪM/ĐỔI MÀU: tối hơn, nâu/đậm hơn, hoặc lệch Hue/độ bão hòa rõ rệt so với màu chủ đạo
Quy trình: tiền xử lý -> K-means LAB + ΔE (cấp nhóm & pixel) -> Closing/Opening -> lấp đầy contour -> làm mượt viền.
Mọi bước chỉ làm việc BÊN TRONG mask của TV1.
"""
import cv2
import numpy as np
import pandas as pd
import os
from .color_analysis import (kiem_tra_dau_vao, tien_xu_ly, chuyen_khong_gian, phan_nhom_mau,
                             bang_so_sanh, _trung_binh_hue)

THAM_SO = {
    "k_loc": 3, "song_phuong": (9, 75, 75), "k_nhom": 5,
    "xoi_vien": 3,
    "dE_nguong": 22.0,
    "dE_thap_ti_le": 0.6,
    "dE_tham_ti_le": 0.5, "tham_s": 0.9,
    "lech_hue": 8.0,
    "lech_hue_manh": 50.0,
    "ti_le_toi": 0.45,
    "do_bao_hoa_trang": 0.22, "do_sang_trang": 0.55,
    "bong_bien_max": 0.03, "bong_v_min": 0.55,
    "dien_tich_min": 12,
    "dong_ti_le": 0.05, "mo_kernel": 3, "lam_muot": 15,
    "bt_ty_le": 0.2,
}


def _le(k):
    k = int(k); return k if k % 2 == 1 else k + 1

def _lech_hue(h, tam):
    return np.abs((h - tam + 180) % 360 - 180)

def _thanh_phan(m, dt_min):
    n, nhan, th, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return nhan, [(i, int(th[i, cv2.CC_STAT_AREA])) for i in range(1, n) if th[i, cv2.CC_STAT_AREA] >= dt_min]

def _do_doc(v):
    gx = cv2.Sobel(v, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(v, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return np.hypot(gx, gy)

def _giu_vung_co_hat_giong(thap, hat):
    """Hysteresis: giữ vùng 'thap' (ngưỡng thấp) có chứa ít nhất 1 pixel 'hat' (ngưỡng cao)."""
    n, nhan = cv2.connectedComponents(thap.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros(thap.shape, np.uint8)
    co = np.zeros(n, bool); co[np.unique(nhan[hat & thap])] = True; co[0] = False
    return co[nhan].astype(np.uint8)

def _lap_day(m, dt_min, gioi_han):
    """RETR_EXTERNAL + drawContours(thickness=-1): tô đặc, xóa lỗ thủng, giữ MỌI vùng đủ diện tích."""
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    ra = np.zeros(m.shape, np.uint8)
    cv2.drawContours(ra, [c for c in cs if cv2.contourArea(c) >= 0.5 * dt_min or len(c) >= dt_min], -1, 1, thickness=-1)
    return ra & gioi_han


def mau_chu_dao(hsv, lab, vung):
    """
    Màu 'bình thường' của đối tượng, KHÔNG cần biết loại quả: lấy trung vị màu của nửa số pixel
    rực màu nhất (chroma cao) và đủ sáng. Vùng trắng/xám (chroma thấp) và vùng quá tối không được dùng làm chuẩn.
    """
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    nguong = np.percentile(chroma[vung], 50)
    sel = vung & (chroma >= nguong) & (hsv[..., 2] > 0.25)
    if sel.sum() < 20:
        sel = vung
    return {"H": _trung_binh_hue(hsv[..., 0][sel]), "S": float(np.median(hsv[..., 1][sel])),
            "V": float(np.median(hsv[..., 2][sel])), "L": float(np.median(lab[..., 0][sel])),
            "a": float(np.median(lab[..., 1][sel])), "b": float(np.median(lab[..., 2][sel]))}


def _phan_loai_nhom(tam_hsv, tam_lab, ref, ts):
    """Đánh giá MỌI nhóm K-means theo ΔE, độ sáng, bão hòa, Hue -> 'bt' | 'sang' | 'sam'."""
    T = ts["dE_nguong"]; kq, dEs = {}, {}
    for j in tam_hsv:
        h, s, v = tam_hsv[j]; L, a, b = tam_lab[j]
        dE = float(np.sqrt((0.5 * (L - ref["L"])) ** 2 + (a - ref["a"]) ** 2 + (b - ref["b"]) ** 2))
        dEs[j] = dE; lh = float(_lech_hue(np.array(h), ref["H"]))
        sang = s < max(ts["do_bao_hoa_trang"], 0.35 * ref["S"]) and v > ts["do_sang_trang"] and dE > 0.6 * T
        doi = lh >= ts["lech_hue_manh"] and s >= 0.15 and v > 0.3 and dE >= 1.2 * T
        sam = dE >= T or (dE >= ts["dE_thap_ti_le"] * T and v < 0.9 * ref["V"] and
                          (lh >= ts["lech_hue"] or s < 0.8 * ref["S"] or v < 0.6 * ref["V"]))
        kq[j] = "sang" if sang else ("sam" if (sam or doi) else "bt")
    return kq, dEs


def phat_hien_bat_thuong(anh, mask, tham_so=None):
    ts = dict(THAM_SO); ts.update(tham_so or {})
    mask = kiem_tra_dau_vao(anh, mask)
    gioi_han = mask.astype(np.uint8); dt_qua = int(mask.sum())
    anh_tv, anh_tx, ma_px = tien_xu_ly(anh, mask, ts["k_loc"], ts["song_phuong"])
    r = ts["xoi_vien"]
    vung8 = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) if r > 0 else mask
    if vung8.sum() < 0.3 * dt_qua: vung8 = mask
    vung = vung8 > 0
    _, hsv, lab = chuyen_khong_gian(anh_tx)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    ref = mau_chu_dao(hsv, lab, vung)
    T = ts["dE_nguong"]; T_thap = ts["dE_thap_ti_le"] * T
    dE = np.sqrt((0.5 * (lab[..., 0] - ref["L"])) ** 2 + (lab[..., 1] - ref["a"]) ** 2 + (lab[..., 2] - ref["b"]) ** 2)
    lech_h = _lech_hue(h, ref["H"])

    nhan, bang_nhom, tam = phan_nhom_mau(anh_tx, vung8, ts["k_nhom"], lambda a, b, c: "")
    tam_hsv, tam_lab = {}, {}
    for j in tam:
        sel = nhan == j
        tam_hsv[j] = (_trung_binh_hue(h[sel]), float(s[sel].mean()), float(v[sel].mean()))
        tam_lab[j] = tuple(float(lab[..., c][sel].mean()) for c in range(3))
    loai_nhom, dE_nhom = _phan_loai_nhom(tam_hsv, tam_lab, ref, ts)
    trong_sang = np.isin(nhan, [j for j, t in loai_nhom.items() if t == "sang"])
    trong_sam = np.isin(nhan, [j for j, t in loai_nhom.items() if t == "sam"])

    trang = vung & (s < max(ts["do_bao_hoa_trang"], 0.35 * ref["S"])) & (v > ts["do_sang_trang"]) & (dE > 0.6 * T)
    sang_tho = _giu_vung_co_hat_giong(trang | (trong_sang & vung), trang | (trong_sang & vung & (s < 0.35)))

    bong_px = vung & (lech_h < ts["lech_hue"]) & (s >= 0.9 * ref["S"]) & (v >= 0.4 * ref["V"]) & (v < 0.9 * ref["V"])
    toi = vung & (v < ts["ti_le_toi"] * ref["V"])
    doi_mau = vung & (lech_h >= ts["lech_hue_manh"]) & (s >= 0.15) & (v > 0.3) & (dE >= 1.2 * T)
    hat = ((trong_sam & (dE >= T_thap)) | toi | doi_mau | (vung & (dE > T) & (v < 0.85 * ref["V"]) & ~trang)) & ~bong_px
    tham = vung & (s < ts["tham_s"] * ref["S"]) & (dE >= ts["dE_tham_ti_le"] * T) & (v < 0.95 * ref["V"]) & ~trang & ~bong_px
    hat = hat | tham
    thap = vung & (dE >= T_thap) & ((lech_h >= ts["lech_hue"]) | (s < 0.85 * ref["S"]) | (v < 0.5 * ref["V"])) \
           & (v < 0.95 * ref["V"]) & ~trang & (sang_tho == 0) & ~bong_px
    thap = thap | tham
    sam_tho = _giu_vung_co_hat_giong(thap | (hat & vung), hat & vung & (sang_tho == 0))

    dd_ = _do_doc(v); ke3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ma_bong = (cv2.morphologyEx(bong_px.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0).astype(np.uint8)
    nh, ds = _thanh_phan(sam_tho, ts["dien_tich_min"]); loc = np.zeros(mask.shape, np.uint8)
    for i, dt in ds:
        c = nh == i; c8 = c.astype(np.uint8)
        vien = (cv2.dilate(c8, ke3) - cv2.erode(c8, ke3)) > 0
        mem = dd_[vien].mean() if vien.any() else 1.0
        dung_sac = _lech_hue(np.array(h[c].mean()), ref["H"]) < 12 and s[c].mean() >= 0.95 * ref["S"]
        if mem < ts["bong_bien_max"] and dung_sac and v[c].mean() > ts["bong_v_min"] * ref["V"]:
            ma_bong[c] = 1
        else:
            loc[c] = 1
    sam_tho = loc & (1 - sang_tho); sang_tho = sang_tho.astype(np.uint8)

    kc = _le(np.clip(round(ts["dong_ti_le"] * np.sqrt(dt_qua)), 5, 21))
    ke_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc))
    ke_o = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_le(ts["mo_kernel"]),) * 2)
    def morph(m):
        mp = cv2.copyMakeBorder(m.astype(np.uint8), kc, kc, kc, kc, cv2.BORDER_CONSTANT, value=0)
        mp = cv2.morphologyEx(cv2.morphologyEx(mp, cv2.MORPH_CLOSE, ke_c), cv2.MORPH_OPEN, ke_o)
        m2 = mp[kc:-kc, kc:-kc] & gioi_han
        n, nl, th, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            if th[i, cv2.CC_STAT_AREA] >= ts["dien_tich_min"]: m2[nl == i] = 1
        return m2 & gioi_han
    sang_m, sam_m = morph(sang_tho), morph(sam_tho)
    sam_m = sam_m & (1 - sang_m)
    ma_morph = ((sang_m > 0) | (sam_m > 0)).astype(np.uint8)

    dt_min = max(ts["dien_tich_min"], 1)
    sang_d, sam_d = _lap_day(sang_m, dt_min, gioi_han), _lap_day(sam_m, dt_min, gioi_han)
    kg = _le(ts["lam_muot"])
    def muot(m):
        if not m.any(): return m
        _, b = cv2.threshold(cv2.GaussianBlur(m * 255, (kg, kg), 0), 127, 255, cv2.THRESH_BINARY)
        return (b > 0).astype(np.uint8) & gioi_han
    sang_f = muot(sang_d)
    sam_f = muot(sam_d) & (1 - sang_f)
    sam_f |= (sam_d & (cv2.dilate(sam_f, ke3) == 0) & (1 - sang_f)).astype(np.uint8)
    sam_f &= gioi_han
    return {"ma_sang": sang_f, "ma_sam": sam_f, "ma_bt": ((sang_f > 0) | (sam_f > 0)).astype(np.uint8),
            "ma_sang_tho": sang_tho, "ma_sam_tho": sam_tho, "ma_morph": ma_morph, "ma_bong": ma_bong,
            "ma_phan_xa": ma_px, "dE": dE * vung, "ref": ref, "anh_loc": anh_tv, "anh_tien_xu_ly": anh_tx,
            "nhan_nhom": nhan, "tam_nhom": tam, "bang_nhom": bang_nhom, "loai_nhom": loai_nhom, "dE_nhom": dE_nhom}


def tinh_ty_le(mask_tong, ma_bt):
    """P = S_bt / S_dt * 100 (%). S_dt = pixel trong mask đối tượng, S_bt = pixel vùng bất thường."""
    s_dt = int((mask_tong > 0).sum()); s_bt = int(((ma_bt > 0) & (mask_tong > 0)).sum())
    return {"S_dt": s_dt, "S_bt": s_bt, "P": 100.0 * s_bt / max(s_dt, 1)}


def _font(size):
    from PIL import ImageFont
    import matplotlib
    for p in [os.path.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans.ttf"),
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()

def ve_khoanh_vung(anh, mask_tong, ma_bt, do_dam=0.35):
    """Ảnh kết quả: viền XANH LÁ = ranh giới đối tượng (mask TV1), viền ĐỎ + tô đỏ bán trong suốt = vùng bất thường."""
    ra = anh.copy()
    bt = ma_bt > 0
    do = np.zeros_like(anh); do[..., 0] = 255
    ra[bt] = (anh[bt] * (1 - do_dam) + do[bt] * do_dam).astype(np.uint8)
    cs, _ = cv2.findContours((mask_tong > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(ra, cs, -1, (0, 200, 0), 2)
    cs, _ = cv2.findContours(ma_bt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(ra, cs, -1, (255, 0, 0), 2)
    return ra

def them_tieu_de(a, chu, cao=34):
    """Thêm dải tiêu đề trắng phía trên ảnh (hỗ trợ tiếng Việt có dấu)."""
    from PIL import Image, ImageDraw
    bang = Image.new("RGB", (a.shape[1], cao), (255, 255, 255))
    ImageDraw.Draw(bang).text((8, 4), chu, fill=(0, 0, 0), font=_font(20))
    return np.vstack([np.array(bang), a])

def ghep_so_sanh(anh_goc, anh_kv, p):
    """Ảnh ghép: trái = ảnh gốc, phải = ảnh khoanh vùng + tỷ lệ %."""
    t = them_tieu_de(anh_goc, "Ảnh gốc"); f = them_tieu_de(anh_kv, "Vùng bất thường: %.2f%%" % p)
    return np.hstack([t, np.full((t.shape[0], 6, 3), 255, np.uint8), f])


def tach_tung_qua(mask_tong, dt_min_ti_le=0.003):
    n, nhan, th, _ = cv2.connectedComponentsWithStats((mask_tong > 0).astype(np.uint8), connectivity=8)
    return [{"mask": (nhan == i).astype(np.uint8), "dien_tich": int(th[i, cv2.CC_STAT_AREA])}
            for i in range(1, n) if th[i, cv2.CC_STAT_AREA] >= dt_min_ti_le * mask_tong.size]

def tao_ket_qua_tu_tv1(ds_anh, doc_anh, cat_mask, thu_muc="mask_ra"):
    """
    Dựng KET_QUA từ kết quả TV1 (không sửa code TV1): ưu tiên đọc ảnh + mask TV1 đã lưu trong 'mask_ra'
    (<tên>_anh.png, <tên>_nhi_phan.png), nếu chưa có thì gọi doc_anh()/cat_mask() của TV1.
    """
    from PIL import Image
    kq = {}
    for ten in ds_anh:
        goc = os.path.splitext(os.path.basename(ten))[0]
        fa, fm = os.path.join(thu_muc, goc + "_anh.png"), os.path.join(thu_muc, goc + "_nhi_phan.png")
        if os.path.exists(fa) and os.path.exists(fm):
            anh = np.array(Image.open(fa).convert("RGB")); mask = (np.array(Image.open(fm)) > 0).astype(np.uint8)
        else:
            anh = doc_anh(ten); mask, _ = cat_mask(anh)
        kq[ten] = {"prep": {"image_color": anh}, "mask": mask, "ds_qua": tach_tung_qua(mask)}
    return kq


def chay_tv2(KET_QUA, tham_so=None):
    """
    Mỗi ẢNH -> 1 kết quả: gộp các đối tượng (xử lý độc lập từng đối tượng bằng mask riêng).
    Trả về (KET_QUA_TV2, bảng thống kê). KET_QUA của TV1 chỉ được ĐỌC.
    """
    KET_QUA_TV2, dong = {}, []
    for ten, d in KET_QUA.items():
        anh = d["prep"]["image_color"]; mask = d["mask"]
        if anh.shape[:2] != mask.shape[:2]:
            print("Bỏ qua", ten, ": ảnh và mask khác kích thước"); continue
        if not d["ds_qua"]:
            print("Bỏ qua", ten, ": TV1 không tách được đối tượng"); continue
        ma_sang = np.zeros(mask.shape, np.uint8); ma_sam = np.zeros_like(ma_sang); ds = []
        for q in d["ds_qua"]:
            kq = phat_hien_bat_thuong(anh, q["mask"], tham_so); ds.append(kq)
            ma_sang |= kq["ma_sang"]; ma_sam |= kq["ma_sam"]
        ma_sam = ma_sam & (1 - ma_sang); ma_bt = ((ma_sang > 0) | (ma_sam > 0)).astype(np.uint8)
        mask_tong = np.zeros_like(ma_sang)
        for q in d["ds_qua"]: mask_tong |= q["mask"]
        tl = tinh_ty_le(mask_tong, ma_bt)
        anh_kv = ve_khoanh_vung(anh, mask_tong, ma_bt)
        n_sang = cv2.connectedComponents(ma_sang, connectivity=8)[0] - 1
        n_sam = cv2.connectedComponents(ma_sam, connectivity=8)[0] - 1
        KET_QUA_TV2[ten] = {"ds": ds, "mask_tong": mask_tong, "ma_sang": ma_sang, "ma_sam": ma_sam, "ma_bt": ma_bt,
                            "ty_le": tl, "anh_khoanh": anh_kv,
                            "anh_loc": np.where(mask_tong[..., None] > 0, 0, anh)}
        loc = anh.copy()
        for q, kq in zip(d["ds_qua"], ds): loc[q["mask"] > 0] = kq["anh_loc"][q["mask"] > 0]
        KET_QUA_TV2[ten]["anh_loc"] = loc
        dong.append({"Ảnh": ten, "Số đối tượng": len(ds), "S_dt (px)": tl["S_dt"],
                     "Pixel sáng/trắng": int(ma_sang.sum()), "Pixel sẫm/đổi màu": int(ma_sam.sum()),
                     "S_bt (px)": tl["S_bt"], "Tỷ lệ bất thường %": round(tl["P"], 2),
                     "Số vùng sáng": n_sang, "Số vùng sẫm": n_sam,
                     "Nhận xét": "Không phát hiện vùng bất thường rõ rệt" if tl["P"] < (tham_so or {}).get("bt_ty_le", THAM_SO["bt_ty_le"])
                                 else "Có vùng bất thường về màu sắc"})
    return KET_QUA_TV2, pd.DataFrame(dong)


def hien_thi_tung_buoc(ten, KET_QUA, KET_QUA_TV2):
    """Hiển thị: ảnh gốc, sau lọc nhiễu, bản đồ ΔE, nhóm màu, mask bất thường, ảnh khoanh vùng."""
    import matplotlib.pyplot as plt
    anh = KET_QUA[ten]["prep"]["image_color"]; r = KET_QUA_TV2[ten]; m = r["mask_tong"]
    de = np.zeros(m.shape, np.float32); nhom = np.full(anh.shape, 255, np.uint8)
    for q, kq in zip(KET_QUA[ten]["ds_qua"], r["ds"]):
        de += kq["dE"]
        for j, c in kq["tam_nhom"].items(): nhom[kq["nhan_nhom"] == j] = np.clip(c, 0, 255).astype(np.uint8)
    heat = (plt.cm.inferno(np.clip(de / 60.0, 0, 1))[..., :3] * 255).astype(np.uint8); heat[m == 0] = 255
    mk = np.full(anh.shape, 255, np.uint8); mk[m > 0] = (anh[m > 0] * 0.3 + 255 * 0.7).astype(np.uint8)
    mk[r["ma_sam"] > 0] = (200, 0, 0); mk[r["ma_sang"] > 0] = (0, 90, 255)
    ds = [(anh, "Ảnh gốc"), (r["anh_loc"], "Sau lọc trung vị"), (heat, "Phân tích màu (ΔE so với màu chủ đạo)"),
          (nhom, "Nhóm màu K-means LAB"), (mk, "Mask: đỏ=sẫm/đổi màu, xanh=sáng/trắng"),
          (r["anh_khoanh"], "Khoanh vùng: %.2f%%" % r["ty_le"]["P"])]
    f, ax = plt.subplots(2, 3, figsize=(15, 10))
    for a, (im, t) in zip(ax.ravel(), ds): a.imshow(im); a.set_title(t); a.axis("off")
    plt.suptitle(ten); plt.tight_layout(); plt.show()


def tai_zip_ket_qua(KET_QUA, KET_QUA_TV2, ten_zip="Ket_qua_so_sanh.zip", thu_muc="Ket_qua_so_sanh", tai_xuong=True):
    """
    Lưu mỗi ảnh vào thư mục riêng: Anh_01/anh_goc.png + Anh_01/anh_khoanh_vung.png (tên tương ứng),
    đóng gói ZIP và (nếu chạy trên Colab) tải về máy.
    """
    import shutil, zipfile
    from PIL import Image
    if os.path.exists(thu_muc): shutil.rmtree(thu_muc)
    os.makedirs(thu_muc)
    for i, ten in enumerate(KET_QUA_TV2, 1):
        sub = os.path.join(thu_muc, "Anh_%02d" % i); os.makedirs(sub)
        r = KET_QUA_TV2[ten]
        Image.fromarray(KET_QUA[ten]["prep"]["image_color"]).save(os.path.join(sub, "anh_goc.png"))
        Image.fromarray(them_tieu_de(r["anh_khoanh"], "Vùng bất thường: %.2f%%" % r["ty_le"]["P"])).save(os.path.join(sub, "anh_khoanh_vung.png"))
    with zipfile.ZipFile(ten_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for goc, _, fs in os.walk(thu_muc):
            for f in fs:
                p = os.path.join(goc, f); z.write(p, os.path.relpath(p, thu_muc))
    print("Đã tạo", ten_zip, "gồm", len(KET_QUA_TV2), "ảnh.")
    if tai_xuong:
        from google.colab import files
        files.download(ten_zip)
    return ten_zip
