"""cham_diem.py - Đo độ chính xác bằng chia chéo (cross-validation) trên du_lieu_huan_luyen.csv.
Chạy: python cham_diem.py
Hai cách đo:
  (A) Chia ngẫu nhiên 5 phần: ảnh nào cũng được dự đoán bởi mô hình KHÔNG thấy ảnh đó (có thể hơi lạc quan
      nếu dataset có ảnh gần giống nhau / cùng nguồn).
  (B) Chia theo KHỐI ảnh liên tiếp (dataset xếp theo loại quả): mô hình không thấy khối cùng loại quả -> số thấp hơn,
      gần với tình huống gặp dataset/loại quả mới.
Nhóm 'kho' không tính điểm, chỉ báo tỷ lệ bị báo hỏng."""
import numpy as np, mo_hinh as M
from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, confusion_matrix

def bao_cao(ten, y, pp, thr):
    pr = pp >= thr; tn, fp, fn, tp = confusion_matrix(y, pr).ravel()
    print("%-28s ngưỡng %.2f | đúng %.1f%% | bắt được hỏng %.1f%% (%d/%d) | nhận đúng tươi %.1f%% (%d/%d) | AUC %.3f"
          % (ten, thr, 100*(tp+tn)/len(y), 100*tp/(tp+fn), tp, tp+fn, 100*tn/(tn+fp), tn, tn+fp, roc_auc_score(y, pp)))

if __name__ == "__main__":
    thr = 0.35
    cot, X, y, files = M.doc_du_lieu()
    ids = np.array([int(f[:5]) for f in files])
    print("Số ảnh có nhãn: %d (hỏng %d, tươi %d)" % (len(y), y.sum(), (~y).sum()))
    pa = cross_val_predict(M.tao_mo_hinh(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=1), method="predict_proba")[:, 1]
    bao_cao("(A) chia ngẫu nhiên", y, pa, thr)
    pb = cross_val_predict(M.tao_mo_hinh(), X, y, cv=GroupKFold(8), groups=ids // 120, method="predict_proba")[:, 1]
    bao_cao("(B) chia theo khối ảnh", y, pb, thr)
    print("\nĐộ đúng (B) theo từng khoảng 100 ảnh liên tiếp:")
    for a in range(1, 1983, 100):
        m = (ids >= a) & (ids < a + 100)
        if m.sum() > 10: print("  %4d-%4d: %.0f%% (%d ảnh, %d hỏng)" % (a, a+99, 100*((pb[m] >= thr) == y[m]).mean(), m.sum(), y[m].sum()))
