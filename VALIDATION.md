# Hồ sơ kiểm chứng thực nghiệm

Lần kiểm chứng ngày 01/12/2026 dùng Python 3.12.14 trên CPU x86-64, PyTorch 2.15.0+cpu với bốn luồng. Bản gốc được lưu trong lịch sử Git. Kết quả huấn luyện lại nằm ở thư mục riêng. [Hồ sơ tiếp nhận](https://github.com/MatteoPhan926/GCD_temp/tree/864f787249bde891977866ee53a85ef285a76f75) · [Dự đoán và nhật ký](results/kiem_chung/)

## Digits

Đã chạy lại từ dữ liệu của scikit-learn. Ba tệp gồm bảng 160 lượt, dự đoán và 40 tập chia giống bản gốc đến từng byte. Kiểm tra độc lập đối chiếu chỉ số mẫu với nhãn của bộ Digits, kiểm tra đủ mọi tổ hợp, hai tập rời nhau, đếm hạn ngạch cứng, chấm lại bốn chỉ số và tính lại các khoảng ghép cặp. Sáu tài liệu nguồn trong danh mục gồm ba bài báo và ba tệp mã GET cũng đã được tải và đối chiếu đúng mã SHA-256. [Nhật ký Digits](results/kiem_chung/rq1.log) · [Danh mục nguồn](results/sources_manifest.json)

## CIFAR-10

Trọng số OpenCLIP ở phiên bản `a6f597a30f7b82c51704746581f9a4e41421e878` trùng SHA-256 khai báo. Trạng thái bộ mã hóa văn bản tái tạo cũng trùng đến từng byte. Có hai phép kiểm chứng độc lập.

1. **Từ ảnh nguồn.** Tải CIFAR-10, kiểm tra gói nguồn, trích lại hai góc nhìn của 250 ảnh. Chỉ số mẫu, nhãn và mặt nạ có nhãn trùng khớp. Sai lệch tuyệt đối lớn nhất ở đặc trưng ảnh là 6,676 × 10⁻⁶, ở năm véc-tơ tham chiếu văn bản là 2,384 × 10⁻⁷. Giá trị nhỏ này vẫn làm mã băm của tệp đặc trưng thay đổi. [Thông tin lần trích xuất](results/kiem_chung/rq2_trich_xuat.json)
2. **Từ đặc trưng đóng gói.** Chạy lại đủ chín lượt trên đúng tệp đặc trưng bàn giao và trọng số văn bản đã phục hồi. So trực tiếp mã cụm của từng ảnh, rồi chấm lại bằng phép ghép toàn cục. Bảy lượt khớp cả 200 dự đoán. Hai lượt có sai khác được ghi dưới đây. [Bảng gốc](results/rq2_runs.csv) · [Bảng chạy lại](results/kiem_chung/rq2_runs.csv)

| Nhánh tiền huấn luyện | Dự đoán thay đổi / 200 | Chính xác chung, gốc → chạy lại | Lớp mới, gốc → chạy lại |
|---|---:|---:|---:|
| Khởi tạo 0 | 0 | 72,5% → 72,5% | 52% → 52% |
| Khởi tạo 1 | 13 | 71,0% → 75,0% | 47% → 57% |
| Khởi tạo 2 | 19 | 55,5% → 62,0% | 16% → 31% |

Hai nhánh còn lại giữ nguyên mọi dự đoán ở cả ba lần. Hiệu số độ chính xác chung giữa trọng số tiền huấn luyện và ngẫu nhiên thay đổi từ −9,0 thành −5,5 điểm phần trăm. Sai khác chưa được quy về một nguyên nhân cụ thể. Dùng cùng dữ liệu và cùng giá trị khởi tạo chưa bảo đảm hai môi trường tính toán tái tạo được toàn bộ quỹ đạo tối ưu.

## Phân tích bổ sung

- **Ước lượng phân phối biên.** Có 40 tổ hợp giữa lần chia và tỷ số mất cân bằng. Lấy tần suất lớp dự đoán theo điểm cực đại, làm trơn bằng cách cộng một cho mỗi cụm. Đối chiếu trên cùng điểm số với gán thẳng, biên đều và biên thật. [Mã phân tích](experiments/phan_tich_bo_sung.py) · [Kết quả](results/rq1_prior_uoc_luong.csv)
- **Kiểm tra cấu trúc cụm.** Đếm số cụm có ảnh, số ảnh mới rơi vào cụm ghép với lớp cũ và tính chỉ số Rand hiệu chỉnh trên phân hoạch lớp mới. Hàng và cột của ma trận tương tác giữ nguyên ánh xạ tối ưu trên toàn tập. Khi có nhiều nghiệm ghép tối ưu, cách phân bổ điểm theo nhóm có thể phụ thuộc vào nghiệm mà bộ giải chọn. [Bảng chẩn đoán](results/rq2_cau_truc_cum.csv)
- **Mở rộng số khởi tạo.** Chạy nhánh chỉ ảnh cho các giá trị 3–14 trên cùng tập ảnh. Cả 12 lượt đều được lưu và chấm lại từ dự đoán. Đây là phân tích thăm dò, thực hiện sau khi xem ba lượt gốc. [Bảng chỉ số](results/rq2_stabilite_visuelle.csv) · [Dự đoán](results/rq2_stabilite_visuelle.npz)

## Phạm vi

Khoảng ghép cặp dùng phân phối Student ở cấp lần chia hoặc lần khởi tạo, tùy thí nghiệm. Ảnh trong cùng một tập không được coi là các lần huấn luyện độc lập. Các kết quả chưa đo khả năng khái quát sang một cách chia CIFAR-10 mới. Các lệnh dựng lại, kiểm tra và biên dịch nằm trong [hướng dẫn của kho](README.md).
