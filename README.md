# FruitVision

Ứng dụng web phân tích tình trạng bề mặt trái cây từ ảnh bằng xử lý ảnh: tách quả khỏi nền, khoanh vùng màu bất thường, kết luận 3 mức (Bình thường / Cần kiểm tra / Nhiều khả năng hỏng). 

## Thành viên và phần việc
| Thành viên | Mã số | Phần việc |
|---|---|---|
| Đào Như Ngọc | 745102072 | TV1: tách quả khỏi nền (ước lượng nền trong Lab, ngưỡng Otsu, mask sơ bộ (phép biến đổi hình thái, giảm nhiễu), bao lồi (conveHull, đo độ đặc và lấp lỗ rỗng của quả), GrabCut,). File: `core_tv1.py` |
| Nguyễn Hà My | 745102065 | TV2: phát hiện vùng màu bất thường (lọc nhiễu, ΔE, K-means, hysteresis, hình thái học). Thư mục: `fruitvision/` |
| Nguyễn Thị Như Quỳnh | 745102090 | TV3: kết luận tươi/hỏng bằng mô hình học từ nhãn, ghép các phần, giao diện web, đánh giá. File: `core.py`, `dac_trung.py`, `mo_hinh.py`, `app.py`, `chay_hang_loat.py`, `cham_diem.py` |

## Cách chạy
```
pip install -r requirements.txt
streamlit run app.py
```
Chạy cả thư mục ảnh: `python chay_hang_loat.py "<thư mục ảnh>" ket_qua_web`
Đo độ chính xác: `python cham_diem.py`

## Quy trình
Ảnh → tách quả → tiền xử lý → màu chủ đạo và ΔE → K-means → phân loại vùng sáng/sẫm → hình thái học → tỷ lệ và khoanh vùng → 54 đặc trưng màu → xác suất hỏng → kết luận 3 mức.

Vùng khoanh đỏ chỉ mô tả vùng khác màu chủ đạo. Kết luận do mô hình HistGradientBoosting học từ nhãn của nhóm (p < 0,35 là Bình thường, từ 0,35 đến dưới 0,60 là Cần kiểm tra, từ 0,60 trở lên là Nhiều khả năng hỏng).

## Số đo
Kiểm tra chéo trên 1915 ảnh có nhãn, ngưỡng 0,35:

| | Chia ngẫu nhiên | Chia theo khối ảnh |
|---|---|---|
| Độ đúng | 93,7% | 88,3% |
| Bắt được ảnh hỏng | 92,9% (365/393) | 73,5% (289/393) |
| Nhận đúng ảnh tươi | 93,9% | 92,0% |
| AUC | 0,984 | 0,913 |

Đoán toàn bộ là tươi thì đúng 79,5%. Các số chỉ đo trên dữ liệu của nhóm, trên bộ dữ liệu khác có thể thấp hơn.

## Phân tích ảnh sai
- **Bỏ sót quả hỏng** (cách chia theo khối chỉ bắt được 73,5%): quả có vết mốc hoặc thối nhỏ cục bộ (dâu, cam), quả héo, lựu khô.
- **Báo nhầm quả tươi:** quả vốn sẫm hoặc xỉn màu (măng cụt, sầu riêng, chuối đỏ), quả có đốm hoặc màu tự nhiên (thanh long vàng, bưởi).
- Quả dính nhau bị tính là một quả; ảnh có quả tươi lẫn quả hỏng chỉ cho một kết luận chung.
- Vùng khoanh đỏ chỉ là gợi ý, chưa chắc là vùng hỏng.

## Dữ liệu
1982 ảnh, 16 loại quả, chỉ dùng cho mục đích học tập. Nhãn do nhóm tự gắn bằng mắt và lưu trong tên file: không tiền tố là tươi (1522 ảnh), `rotten_` là hỏng (393 ảnh), `kho_` là khó phân biệt (67 ảnh, không tính điểm).
