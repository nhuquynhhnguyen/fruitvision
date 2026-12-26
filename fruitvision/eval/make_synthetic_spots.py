"""
fruitvision/eval/make_synthetic_spots.py (TV2)
Tạo vùng bất thường GIẢ LẬP (đốm sẫm và đốm sáng/trắng) bên trong mask để kiểm thử thuật toán,
kèm mask đáp án (ground truth) để đo bằng metrics_anomaly.
"""
import numpy as np, cv2


def them_dom_gia_lap(anh, mask, so_dom_sam=2, so_dom_sang=1, ban_kinh_ti_le=(0.08, 0.16), seed=0):
    """Vẽ đốm sẫm (nâu đậm, mép mờ) và đốm sáng (trắng, xù nhẹ) vào vị trí ngẫu nhiên nằm trong mask.
    Trả về (anh_moi, dap_an_sam, dap_an_sang)."""
    rng = np.random.default_rng(seed)
    ra = anh.astype(np.float32).copy()
    ys, xs = np.where(cv2.erode(mask.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0)
    cao, rong = mask.shape; yy, xx = np.mgrid[:cao, :rong]
    r_qua = np.sqrt(mask.sum() / np.pi)
    ds_sam = np.zeros(mask.shape, bool); ds_sang = np.zeros(mask.shape, bool)
    vi_tri = []
    def chon():
        for _ in range(200):
            k = rng.integers(len(ys)); y, x = ys[k], xs[k]
            if all(np.hypot(y - a, x - b) > 2.2 * rb for a, b, rb in vi_tri[-1:] ) or not vi_tri:
                return y, x
        return ys[0], xs[0]
    for _ in range(so_dom_sam):
        rb = rng.uniform(*ban_kinh_ti_le) * r_qua; y, x = chon(); vi_tri.append((y, x, rb))
        d = np.hypot(yy - y, xx - x); w = np.clip((rb * 1.25 - d) / (0.25 * rb + 1e-6), 0, 1)
        mau = np.array([75, 45, 25], np.float32) + rng.normal(0, 6, 3)
        ra = ra * (1 - 0.95 * w[..., None]) + mau * (0.95 * w[..., None])
        ds_sam |= d < rb
    for _ in range(so_dom_sang):
        rb = rng.uniform(*ban_kinh_ti_le) * r_qua; y, x = chon(); vi_tri.append((y, x, rb))
        d = np.hypot(yy - y, xx - x)
        nhieu = cv2.GaussianBlur(rng.random(mask.shape).astype(np.float32), (0, 0), 2)
        vung = (d < rb) & (nhieu > 0.40)
        ra[vung] = np.array([240, 240, 235]) + rng.normal(0, 8, (vung.sum(), 3))
        ds_sang |= vung
    m = mask > 0
    return np.clip(ra, 0, 255).astype(np.uint8), ds_sam & m, ds_sang & m


def tao_qua_nen(mau_rgb, kich_thuoc=500, ban_kinh=170, seed=0):
    """Tạo ảnh 'quả' nhân tạo (đĩa tròn có đổ sáng/bóng nhẹ trên nền xám) để thử nghiệm nhiều màu khác nhau."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:kich_thuoc, :kich_thuoc]; c = kich_thuoc // 2
    nen = np.full((kich_thuoc, kich_thuoc, 3), [205, 205, 200], np.float32) + rng.normal(0, 2, (kich_thuoc, kich_thuoc, 3))
    sang = np.clip(1.05 - 0.35 * np.hypot(xx - c + 60, yy - c + 60) / ban_kinh, 0.5, 1.1)
    bong = np.clip((xx - c + yy - c) / (ban_kinh * 1.2), 0, 1) ** 2
    qua = np.array(mau_rgb, np.float32) * (sang * (1 - 0.3 * bong))[..., None] + rng.normal(0, 5, (kich_thuoc, kich_thuoc, 1))
    nen[np.hypot(xx - c, yy - c) < ban_kinh] = qua[np.hypot(xx - c, yy - c) < ban_kinh]
    return np.clip(nen, 0, 255).astype(np.uint8)
