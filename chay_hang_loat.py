"""Chạy hàng loạt: python chay_hang_loat.py <thu_muc_anh> [thu_muc_ra]
Ghi ket_qua.csv (mỗi quả một dòng) + thư mục anh_ket_qua/ (ảnh khoanh vùng thu nhỏ).
Chạy lại sẽ BỎ QUA ảnh đã xử lý (tiếp tục được khi bị ngắt). Chạy song song nhiều tiến trình."""
import sys, os, glob, csv
from multiprocessing import Pool
import cv2
import core

def xu_ly(args):
    f, ra = args
    ten = os.path.relpath(f, os.path.dirname(ra)) if False else os.path.basename(f)
    try:
        kq = core.phan_tich(core.doc_file(f))
        v = cv2.resize(kq["overlay"], None, fx=0.5, fy=0.5) if max(kq["overlay"].shape[:2]) > 400 else kq["overlay"]
        cv2.imwrite(os.path.join(ra, "anh_ket_qua", os.path.splitext(ten)[0] + ".jpg"), cv2.cvtColor(v, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        rows = core.bang(kq, ten) or [{"file": ten, "qua": 0, "dien_tich_px": 0, "pct_bat_thuong": "", "p_hong": "", "ket_luan": "Không có quả", "canh_bao": ""}]
        return rows
    except Exception as e:
        return [{"file": ten, "qua": "", "dien_tich_px": "", "pct_bat_thuong": "", "p_hong": "", "ket_luan": "LOI", "canh_bao": str(e)[:80]}]

if __name__ == "__main__":
    nguon = sys.argv[1]; ra = sys.argv[2] if len(sys.argv) > 2 else "ket_qua_web"
    os.makedirs(os.path.join(ra, "anh_ket_qua"), exist_ok=True)
    csv_path = os.path.join(ra, "ket_qua.csv")
    da_xong = set()
    if os.path.exists(csv_path):
        da_xong = {r["file"] for r in csv.DictReader(open(csv_path, encoding="utf-8-sig"))}
    ds = [f for f in sorted(glob.glob(os.path.join(nguon, "**", "*.*"), recursive=True))
          if f.lower().endswith((".jpg", ".jpeg", ".png")) and os.path.basename(f) not in da_xong]
    print("Cần xử lý:", len(ds), "ảnh (đã xong trước đó:", len(da_xong), ")")
    cot = ["file", "qua", "dien_tich_px", "pct_bat_thuong", "p_hong", "ket_luan", "canh_bao"]
    moi = not os.path.exists(csv_path)
    with Pool() as p, open(csv_path, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, cot)
        if moi: w.writeheader()
        for k, rows in enumerate(p.imap(xu_ly, [(f, ra) for f in ds], chunksize=4), 1):
            w.writerows(rows); fh.flush()
            if k % 50 == 0: print(k, "/", len(ds), flush=True)
    print("XONG ->", csv_path)
