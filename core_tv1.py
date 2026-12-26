"""TV1: tách quả khỏi nền (bản trong notebook Final.ipynb, giữ nguyên thuật toán)."""
import os, cv2, numpy as np
from PIL import Image, ImageOps
from skimage.color import rgb2lab
CANH_MAX = 800
VONG_GRABCUT = 6
DO_DAC = 0.80
HE_SO_BONG = 0.15

def doc_anh(duong_dan):
    return thu_nho(ImageOps.exif_transpose(Image.open(duong_dan)).convert("RGB"))

def thu_nho(a):
    r, c = a.size[1], a.size[0]
    ti_le = min(1.0, CANH_MAX / max(r, c))
    if ti_le < 1:
        a = a.resize((int(c * ti_le), int(r * ti_le)), Image.LANCZOS)
    return np.array(a)

def uoc_luong_nen(lab):
    cao, rong = lab.shape[:2]
    b = max(4, int(0.05 * min(cao, rong)))
    vien = np.zeros((cao, rong), bool)
    vien[:b], vien[-b:], vien[:, :b], vien[:, -b:] = True, True, True, True
    yy, xx = np.mgrid[0:cao, 0:rong]
    x = (xx / rong).astype(np.float32); y = (yy / cao).astype(np.float32)
    A = np.stack([np.ones_like(x), x, y], -1)
    giu = vien.copy()
    nen = np.zeros_like(lab)
    for _ in range(4):
        for k in range(3):
            he_so, *_ = np.linalg.lstsq(A[giu], lab[..., k][giu], rcond=None)
            nen[..., k] = A @ he_so
        sai = np.linalg.norm(lab - nen, axis=2)
        mad = np.median(sai[vien]) + 1e-6
        giu = vien & (sai < max(6.0, 3 * mad))
        if giu.sum() < 50:
            break
    return nen

def lap_lo(m):
    m = m.astype(np.uint8)
    cao, rong = m.shape
    to = np.pad(m, 1)
    ff = to.copy(); mk = np.zeros((cao + 4, rong + 4), np.uint8)
    cv2.floodFill(ff, mk, (0, 0), 2)
    return ((ff != 2)[1:-1, 1:-1]).astype(np.uint8)

def don_dep(m, dien_tich_min):
    m = lap_lo(m)
    n, nhan, th, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    ra = np.zeros_like(m)
    for i in range(1, n):
        if th[i, cv2.CC_STAT_AREA] >= dien_tich_min:
            ra[nhan == i] = 1
    return ra

def mask_so_bo(anh):
    lab = rgb2lab(anh).astype(np.float32)
    nen = uoc_luong_nen(lab)
    d = lab - nen
    d[..., 0] = np.where(d[..., 0] < 0, d[..., 0] * HE_SO_BONG, d[..., 0])
    kc = np.linalg.norm(d, axis=2)
    kc = cv2.GaussianBlur(kc, (0, 0), 1.2)
    k8 = np.clip(kc * 255 / max(kc.max(), 1e-6), 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(k8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    nguong = max(0.8 * t * kc.max() / 255, 7.0)
    m = (kc > nguong).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    m = don_dep(m, 0.003 * m.size)
    return m, kc, nguong

def iou(a, b):
    h = (a > 0) | (b > 0)
    return ((a > 0) & (b > 0)).sum() / max(h.sum(), 1)

def bao_loi(m):
    ra = m.copy()
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:
        h = cv2.convexHull(c)
        if cv2.contourArea(c) >= DO_DAC * max(cv2.contourArea(h), 1):
            cv2.fillPoly(ra, [h], 1)
    return ra

def grabcut_tinh_chinh(anh, m0, kc, nguong):
    if not m0.any():
        return m0
    hull = bao_loi(m0)
    dt = cv2.distanceTransform(m0, cv2.DIST_L2, 5)
    loi = (dt >= 0.5 * np.minimum(dt.max(), 12)).astype(np.uint8)
    vanh = int(max(5, min(0.25 * dt.max(), 20)))
    gan = cv2.dilate(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * vanh + 1,) * 2))
    gc = np.full(m0.shape, cv2.GC_BGD, np.uint8)
    gc[gan > 0] = cv2.GC_PR_BGD
    gc[hull > 0] = cv2.GC_PR_FGD
    gc[loi > 0] = cv2.GC_FGD
    gc[(gan > 0) & (kc < 0.25 * nguong)] = cv2.GC_BGD
    bg = np.zeros((1, 65), np.float64); fg = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(cv2.cvtColor(anh, cv2.COLOR_RGB2BGR), gc, None, bg, fg, VONG_GRABCUT, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return m0
    m1 = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    m1 = cv2.morphologyEx(m1, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    m1 = don_dep(m1, 0.003 * m1.size)
    if iou(hull, m1) < 0.5:
        return m0
    return m1

def lam_min_vien(m):
    m = cv2.medianBlur(m * 255, 5)
    m = cv2.GaussianBlur(m, (0, 0), 1.0)
    return (m > 127).astype(np.uint8)

def cat_mask(anh):
    m0, kc, nguong = mask_so_bo(anh)
    m = grabcut_tinh_chinh(anh, m0, kc, nguong)
    m = lam_min_vien(m)
    return m, m0