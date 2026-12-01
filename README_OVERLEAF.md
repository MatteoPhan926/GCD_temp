# Mở và biên dịch trên Overleaf

1. New Project → Upload Project → chọn ZIP này.
2. Chọn main document `main.tex` và compiler **XeLaTeX**.
3. Recompile. Font tiếng Việt đã kèm trong `fonts/`, không cần cài font riêng.
4. Sửa `section/memlist.tex` để bổ sung tên và MSSV của ba thành viên/role.
5. Nếu có logo trường chính thức, thêm `picture/hcmut.png`; logo không bắt buộc để biên dịch.

Bản PDF đã được biên dịch và kiểm tra gồm 28 trang. Các bảng/hình kết quả đã kèm; không cần chạy Python trên Overleaf. Mã thực nghiệm và kết quả thô nằm trong gói Experiments riêng. Các section có thể sửa độc lập: `problem.tex`, `gcd.tex`, `uno.tex`, `get.tex`, `bonus.tex`, `rq2_results.tex`, `conclusion.tex`.

RQ1 là pilot kiểm tra cơ chế imbalance. RQ2 dùng pretrained CLIP thật nhưng pipeline frozen-feature/adapter rút gọn; không phải tái lập đầy đủ GET. Kết quả âm và variance được giữ nguyên trong báo cáo.
