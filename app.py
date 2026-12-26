"""FruitVision - giao diện web (Streamlit). Chạy: streamlit run app.py"""
import os, io, sys, glob, time, subprocess, html
import numpy as np, pandas as pd, streamlit as st
import core

st.set_page_config(page_title="FruitVision", page_icon="🍎", layout="wide")

XANH, VANG, DO = "#16a34a", "#d97706", "#dc2626"
MAU = {"Bình thường": XANH, "Cần kiểm tra": VANG, "Nhiều khả năng hỏng": DO}
NEN = {"Bình thường": "linear-gradient(135deg,#dcfce7,#bbf7d0)", "Cần kiểm tra": "linear-gradient(135deg,#fef3c7,#fde68a)",
       "Nhiều khả năng hỏng": "linear-gradient(135deg,#fee2e2,#fecaca)"}
GRAD = {"Bình thường": "linear-gradient(135deg,#22c55e,#15803d)", "Cần kiểm tra": "linear-gradient(135deg,#fbbf24,#d97706)",
        "Nhiều khả năng hỏng": "linear-gradient(135deg,#f87171,#b91c1c)"}
ICON = {"Bình thường": "✅", "Cần kiểm tra": "⚠️", "Nhiều khả năng hỏng": "⛔"}

st.markdown("""
<style>
.stApp {background: linear-gradient(160deg,#eef6f4 0%,#f7faf9 45%,#e8f1ee 100%);}
.block-container {padding-top: 1.1rem; max-width: 1280px;}
.hero {position:relative; overflow:hidden; background: linear-gradient(120deg,#0f766e 0%,#0d9488 45%,#115e59 100%); color:#fff;
       padding: 24px 30px; border-radius: 20px; margin-bottom: 20px;
       box-shadow: 0 10px 28px rgba(15,118,110,.35), inset 0 1px 0 rgba(255,255,255,.35);}
.hero:after {content:""; position:absolute; top:-60%; left:-20%; width:70%; height:200%;
       background: linear-gradient(100deg, rgba(255,255,255,.18), rgba(255,255,255,0)); transform: rotate(8deg);}
.hero h1 {margin:0; font-size: 2.1rem; color:#fff; text-shadow: 0 2px 6px rgba(0,0,0,.25);}
.hero p {margin:6px 0 0 0; opacity:.93; font-size:.95rem; position:relative;}
.card {background: linear-gradient(180deg,#ffffff,#f6fbfa); border-radius:18px; padding:18px 20px; margin-bottom:14px;
       box-shadow: 0 8px 22px rgba(15,60,55,.12), inset 0 1px 0 #fff; border:1px solid rgba(15,118,110,.10);}
.badge {display:inline-block; padding:7px 16px; border-radius:999px; font-weight:800; font-size:1.05rem; color:#fff;
       box-shadow: 0 4px 10px rgba(0,0,0,.22), inset 0 1px 0 rgba(255,255,255,.45); text-shadow: 0 1px 2px rgba(0,0,0,.25);}
.bar {height:16px; border-radius:10px; background:#e2e8f0; overflow:hidden; margin-top:8px; box-shadow: inset 0 2px 4px rgba(0,0,0,.15);}
.bar > div {height:100%; border-radius:10px; box-shadow: inset 0 1px 0 rgba(255,255,255,.5);}
.small {color:#475569; font-size:.85rem;}
.kpi {border-radius:18px; padding:16px 12px; text-align:center; color:#fff; font-weight:600;
      box-shadow: 0 8px 20px rgba(0,0,0,.18), inset 0 1px 0 rgba(255,255,255,.4); position:relative; overflow:hidden;}
.kpi b {font-size:2.2rem; display:block; text-shadow: 0 2px 4px rgba(0,0,0,.25);}
.kpi:after {content:""; position:absolute; top:-50%; left:-30%; width:60%; height:200%;
      background: linear-gradient(100deg, rgba(255,255,255,.22), rgba(255,255,255,0)); transform: rotate(10deg);}
table.bg {width:100%; border-collapse:separate; border-spacing:0 6px; font-size:.92rem;}
table.bg th {text-align:left; padding:10px 14px; color:#fff; background: linear-gradient(135deg,#0f766e,#115e59);
      font-weight:700;}
table.bg th:first-child {border-radius:12px 0 0 12px;} table.bg th:last-child {border-radius:0 12px 12px 0;}
table.bg td {padding:10px 14px; background:#fff; box-shadow: 0 3px 8px rgba(15,60,55,.08);}
table.bg td:first-child {border-radius:12px 0 0 12px;} table.bg td:last-child {border-radius:0 12px 12px 0;}
table.bg tr:hover td {background:#f0fdfa;}
.pill {display:inline-block; padding:3px 12px; border-radius:999px; font-weight:700; color:#fff; font-size:.82rem;
       box-shadow: 0 2px 6px rgba(0,0,0,.2), inset 0 1px 0 rgba(255,255,255,.4);}
.mini {height:9px; border-radius:6px; background:#e2e8f0; width:110px; display:inline-block; vertical-align:middle; overflow:hidden;}
.mini > div {height:100%; border-radius:6px;}
.stButton>button {border-radius:12px; font-weight:700; border:0; color:#fff;
      background: linear-gradient(135deg,#14b8a6,#0f766e); box-shadow: 0 5px 12px rgba(15,118,110,.35), inset 0 1px 0 rgba(255,255,255,.4);}
.stButton>button:hover {filter:brightness(1.08); transform: translateY(-1px); color:#fff;}
.stButton>button:disabled {background:#cbd5e1; box-shadow:none; color:#64748b;}
button[data-baseweb="tab"] {font-weight:700;}
section[data-testid="stSidebar"] {background: linear-gradient(180deg,#d9ece7,#e9f3f0);
      box-shadow: 4px 0 18px rgba(15,60,55,.12);}
div[data-testid="stImage"] img {border-radius:14px; box-shadow: 0 6px 16px rgba(0,0,0,.2);}
</style>
<div class="hero"><h1>🍎 FruitVision</h1>
<p>Phân tích tình trạng bề mặt trái cây bằng xử lý ảnh · kết luận dựa trên số đo màu của cả quả.</p></div>
""", unsafe_allow_html=True)


def the_ket_luan(p, kl):
    return ('<div class="card"><span class="badge" style="background:%s">%s %s</span>'
            '<div style="margin-top:12px"><b style="font-size:1.9rem;color:%s">%.0f%%</b> '
            '<span class="small">xác suất quả hỏng (mô hình)</span></div>'
            '<div class="bar"><div style="width:%.0f%%;background:%s"></div></div></div>'
            % (GRAD[kl], ICON[kl], kl, MAU[kl], 100 * p, 100 * p, GRAD[kl]))

def pill(kl):
    return '<span class="pill" style="background:%s">%s</span>' % (GRAD.get(kl, "#64748b"), html.escape(str(kl)))

def thanh(p, kl=None, rong=110):
    p = float(p); m = GRAD.get(kl) or ("linear-gradient(135deg,#14b8a6,#0f766e)")
    return '<span class="mini" style="width:%dpx"><div style="width:%.0f%%;background:%s"></div></span> %.0f%%' % (rong, min(100, 100 * p), m, 100 * p)

def bang_html(tieu_de, dong):
    h = "<table class='bg'><tr>" + "".join("<th>%s</th>" % t for t in tieu_de) + "</tr>"
    for r in dong:
        h += "<tr>" + "".join("<td>%s</td>" % c for c in r) + "</tr>"
    return h + "</table>"

def chon_thu_muc():
    """Mở hộp thoại chọn thư mục của Windows (web chạy trên máy bạn nên dùng được)."""
    code = ("import tkinter as tk\nfrom tkinter import filedialog\nr = tk.Tk()\nr.withdraw()\n"
            "r.attributes('-topmost', True)\nprint(filedialog.askdirectory(title='Chọn thư mục chứa ảnh'))")
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8",
                             env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        return out.stdout.strip()
    except Exception:
        return ""

def dem_anh(thu_muc):
    return [f for f in glob.glob(os.path.join(thu_muc, "**", "*.*"), recursive=True) if f.lower().endswith((".jpg", ".jpeg", ".png"))]

def so_anh_xong(csv_path):
    try:
        return pd.read_csv(csv_path, usecols=["file"])["file"].nunique()
    except Exception:
        return 0

@st.cache_data(show_spinner=False)
def chay(byte_anh):
    return core.phan_tich(core.doc_file(io.BytesIO(byte_anh)))


with st.sidebar:
    st.header("⚙️ Ngưỡng xác suất hỏng")
    core.P_KIEM_TRA = st.slider("Từ mức này: Cần kiểm tra", 0.05, 0.9, core.P_KIEM_TRA, 0.01)
    core.P_HONG = st.slider("Từ mức này: Nhiều khả năng hỏng", 0.1, 0.99, core.P_HONG, 0.01)
    st.caption("0,35 là ngưỡng chọn từ nhãn của nhóm.")
    st.divider()
    st.header("📤 Tải ảnh (1–30 ảnh)")
    st.file_uploader("Chọn một hoặc nhiều ảnh", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="anh_tai_len")
    st.divider()
    st.header("📂 Chạy cả thư mục")
    if st.button("📁 Chọn thư mục ảnh..."):
        d_ = chon_thu_muc()
        if d_: st.session_state["nguon"] = d_
    nguon = st.text_input("Thư mục chứa ảnh", key="nguon", placeholder=r"D:\dataset")
    ra = st.text_input("Thư mục lưu kết quả", "ket_qua_web", key="ra")
    ds = dem_anh(nguon) if nguon and os.path.isdir(nguon) else []
    if nguon and not ds: st.error("Không thấy ảnh trong thư mục này.")
    if ds: st.success("Tìm thấy %d ảnh." % len(ds))
    csv_path = os.path.join(ra, "ket_qua.csv")
    proc = st.session_state.get("proc")
    chay_dang = proc is not None and proc.poll() is None
    c1, c2 = st.columns(2)
    if c1.button("▶️ Chạy", disabled=(not ds) or chay_dang):
        here = os.path.dirname(os.path.abspath(__file__))
        st.session_state["proc"] = subprocess.Popen([sys.executable, os.path.join(here, "chay_hang_loat.py"), nguon, ra],
                                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=here)
        st.rerun()
    if c2.button("⏹️ Dừng", disabled=not chay_dang):
        proc.terminate(); st.session_state["proc"] = None; st.rerun()
    if proc is not None and ds:
        xong = so_anh_xong(csv_path)
        st.progress(min(xong / max(len(ds), 1), 1.0), text="Đã xử lý %d / %d ảnh" % (xong, len(ds)))
        if not chay_dang:
            st.success("Hoàn tất! Xem ở tab **Xem kết quả**.")
            st.session_state["proc"] = None


TEN_DO = {"brown": "Tỷ lệ nâu", "grey": "Tỷ lệ xám", "white": "Tỷ lệ trắng", "mold": "Mốc (trắng có kết cấu)",
          "dark_rel": "Tối hơn màu quả", "lowC_dark": "Xỉn và tối", "blob_hue45": "Vùng lệch màu lớn nhất",
          "green_on_warm": "Xanh trên nền ấm", "lowC_bright": "Xám sáng", "blob_dark": "Đốm tối lớn nhất"}

def hien_thi(kq, ten):
    st.subheader(ten)
    p = kq["p_hong"]; kl = core.ket_luan_anh(p)
    c1, c2, c3, c4 = st.columns(4)
    c1.image(kq["anh"], caption="Ảnh gốc (thu nhỏ)")
    mk = kq["anh"].copy(); mk[kq["mask"] == 0] = 255
    c2.image(mk, caption="Tách nền (TV1)")
    c3.image(kq["overlay"], caption="Vùng bất thường (đỏ) · ranh giới (xanh lá)")
    c4.markdown(the_ket_luan(p, kl), unsafe_allow_html=True)
    for cb in kq["canh_bao"]: st.warning(cb)
    if not kq["qua"]:
        return None
    with st.expander("📐 Các số đo màu dùng để kết luận"):
        sd = kq["so_do"]
        st.markdown(bang_html(["Số đo", "Mức"], [[TEN_DO[k], thanh(min(float(sd[k]), 1.0), None, 220)] for k in TEN_DO]), unsafe_allow_html=True)
    df = pd.DataFrame(core.bang(kq, ten))
    for q in kq["qua"]:
        if q["canh_bao"]: st.warning("Quả %d: %s" % (q["stt"], q["canh_bao"]))
    dong = [[int(r.qua), "{:,}".format(int(r.dien_tich_px)), "%.1f%%" % r.pct_bat_thuong, thanh(r.p_hong, r.ket_luan),
             pill(r.ket_luan), html.escape(str(r.canh_bao) if str(r.canh_bao) != "nan" else "")] for r in df.itertuples()]
    st.markdown(bang_html(["Quả", "Diện tích (px)", "Vùng bất thường", "Xác suất hỏng", "Kết luận", "Cảnh báo"], dong), unsafe_allow_html=True)
    return df


tab1, tab3 = st.tabs(["🔍 Phân tích ảnh", "📊 Xem kết quả"])

with tab1:
    files = st.session_state.get("anh_tai_len")
    if not files:
        st.info("Chọn ảnh ở khung **Tải ảnh** bên trái để bắt đầu. Muốn xử lý cả dataset, dùng mục **Chạy cả thư mục** ở thanh bên.")
    if files and len(files) > 30:
        st.warning("Nhiều hơn 30 ảnh: chỉ xử lý 30 ảnh đầu.")
        files = files[:30]
    tat_ca = []
    for f in files or []:
        with st.spinner("Đang phân tích %s ..." % f.name):
            kq = chay(f.getvalue())
        d = hien_thi(kq, f.name)
        if d is not None: tat_ca.append(d)
        st.divider()
    if tat_ca:
        st.download_button("⬇️ Tải bảng kết quả (CSV)", pd.concat(tat_ca).to_csv(index=False).encode("utf-8-sig"), "ket_qua.csv")

with tab3:
    thu_muc = st.text_input("Thư mục kết quả", st.session_state.get("ra", "ket_qua_web"), key="tm_kq")
    p = os.path.join(thu_muc, "ket_qua.csv")
    if not os.path.exists(p):
        st.info("Chưa thấy %s. Chạy ở mục **Chạy cả thư mục** (thanh bên) trước." % p)
    else:
        df = pd.read_csv(p)
        dfa = df.drop_duplicates("file").copy()
        k = dfa["ket_luan"].value_counts()
        cols = st.columns(4)
        cols[0].markdown('<div class="kpi" style="background:linear-gradient(135deg,#14b8a6,#0f766e)"><b>%d</b>ảnh đã xử lý</div>' % len(dfa), unsafe_allow_html=True)
        for c, kl in zip(cols[1:], MAU):
            c.markdown('<div class="kpi" style="background:%s"><b>%d</b>%s %s</div>' % (GRAD[kl], int(k.get(kl, 0)), ICON[kl], kl), unsafe_allow_html=True)
        st.write("")
        st.bar_chart(pd.DataFrame({"Số ảnh": [int(k.get(x, 0)) for x in MAU]}, index=list(MAU)))
        loc = st.multiselect("Lọc theo kết luận", list(MAU), default=list(MAU))
        sx = st.radio("Sắp xếp", ["Theo tên file", "Xác suất hỏng giảm dần"], horizontal=True)
        d = dfa[dfa["ket_luan"].isin(loc)]
        d = d.sort_values("p_hong", ascending=False) if sx.startswith("Xác") else d.sort_values("file")
        dong = [[html.escape(str(r.file)), thanh(r.p_hong, r.ket_luan), pill(r.ket_luan),
                 ("%.1f%%" % r.pct_bat_thuong) if str(r.pct_bat_thuong) != "nan" else "", html.escape(str(r.canh_bao) if str(r.canh_bao) != "nan" else "")]
                for r in d.head(200).itertuples()]
        st.markdown(bang_html(["Ảnh", "Xác suất hỏng", "Kết luận", "Vùng bất thường", "Cảnh báo"], dong), unsafe_allow_html=True)
        if len(d) > 200: st.caption("Hiển thị 200 dòng đầu trong %d ảnh. Tải CSV để xem đủ." % len(d))
        st.download_button("⬇️ Tải CSV đã lọc", d.to_csv(index=False).encode("utf-8-sig"), "ket_qua_loc.csv")
        if len(d):
            chon = st.selectbox("Xem ảnh kết quả", d["file"].tolist()[:3000])
            anh_p = os.path.join(thu_muc, "anh_ket_qua", os.path.splitext(chon)[0] + ".jpg")
            r = d[d["file"] == chon].iloc[0]
            x, y_ = st.columns([2, 1])
            if os.path.exists(anh_p): x.image(anh_p, caption=chon)
            y_.markdown(the_ket_luan(float(r["p_hong"]), r["ket_luan"]), unsafe_allow_html=True)

if False:
    st.write("Đo độ chính xác bằng **chia chéo** trên ảnh đã gán nhãn (`du_lieu_huan_luyen.csv`, bỏ nhóm `kho`). "
             "Mỗi ảnh được dự đoán bởi mô hình chưa từng thấy ảnh đó.")
    if st.button("🎯 Tính độ chính xác (khoảng 20–40 giây)"):
        from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_val_predict
        from sklearn.metrics import confusion_matrix, roc_auc_score
        import mo_hinh as M
        cot, X, y, files_ = M.doc_du_lieu()
        ids = np.array([int(f[:5]) for f in files_]); thr = core.P_KIEM_TRA
        with st.spinner("Đang tính..."):
            pa = cross_val_predict(M.tao_mo_hinh(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=1), method="predict_proba")[:, 1]
            pb = cross_val_predict(M.tao_mo_hinh(), X, y, cv=GroupKFold(8), groups=ids // 120, method="predict_proba")[:, 1]
        for ten, pp in (("(A) Chia ngẫu nhiên", pa), ("(B) Chia theo khối ảnh (khó hơn)", pb)):
            tn, fp, fn, tp = confusion_matrix(y, pp >= thr).ravel()
            st.subheader(ten)
            m = st.columns(4)
            for c, (nhan, val, g) in zip(m, [("Độ đúng", 100 * (tp + tn) / len(y), "linear-gradient(135deg,#14b8a6,#0f766e)"),
                                             ("Bắt được ảnh hỏng", 100 * tp / (tp + fn), GRAD["Nhiều khả năng hỏng"]),
                                             ("Nhận đúng ảnh tươi", 100 * tn / (tn + fp), GRAD["Bình thường"]),
                                             ("AUC", None, "linear-gradient(135deg,#6366f1,#4338ca)")]):
                v = ("%.1f%%" % val) if val is not None else "%.3f" % roc_auc_score(y, pp)
                c.markdown('<div class="kpi" style="background:%s"><b>%s</b>%s</div>' % (g, v, nhan), unsafe_allow_html=True)
            st.markdown(bang_html(["", "Đoán: tươi", "Đoán: hỏng"],
                                  [["<b>Thật: tươi</b>", "%d" % tn, "%d" % fp], ["<b>Thật: hỏng</b>", "%d" % fn, "%d" % tp]]), unsafe_allow_html=True)
        sai = [(files_[i], float(pa[i]), "hỏng" if y[i] else "tươi") for i in range(len(y)) if (pa[i] >= thr) != y[i]]
        st.subheader("Ảnh bị nhầm (cách A): %d ảnh" % len(sai))
        st.markdown(bang_html(["Ảnh", "Xác suất hỏng (dự đoán)", "Nhãn thật"],
                              [[html.escape(f), thanh(p_), "<b>%s</b>" % t] for f, p_, t in sai[:200]]), unsafe_allow_html=True)

_p = st.session_state.get("proc")
if _p is not None and _p.poll() is None:
    time.sleep(2)
    st.rerun()
