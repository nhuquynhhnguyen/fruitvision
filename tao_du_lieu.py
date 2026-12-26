import sys, os, re, csv
from multiprocessing import Pool
import core, core_tv1 as t1, dac_trung as dt

def xu_ly(args):
    thu_muc, f = args
    a = core.doc_file(os.path.join(thu_muc, f))
    mask, _ = t1.cat_mask(a)
    nhan = "hong" if f.startswith("rotten_") else "kho" if f.startswith("kho_") else "tuoi"
    ten = re.sub(r"^(rotten_|kho_)", "", f)
    return ten, dt.dac_trung(a, mask), nhan

if __name__ == "__main__":
    thu_muc = sys.argv[1]
    ra = sys.argv[2] if len(sys.argv) > 2 else "du_lieu_huan_luyen_moi.csv"
    ds = sorted(f for f in os.listdir(thu_muc) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    print("So anh:", len(ds))
    with Pool() as p:
        kq = p.map(xu_ly, [(thu_muc, f) for f in ds], chunksize=10)
    cot = list(kq[0][1].keys())
    with open(ra, "w", encoding="utf-8", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["file"] + cot + ["nhan"])
        for ten, f, nhan in kq:
            w.writerow([ten] + [f[c] for c in cot] + [nhan])
    print("XONG ->", ra)
