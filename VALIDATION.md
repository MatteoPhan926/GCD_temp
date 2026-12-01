# Kiểm tra đã thực hiện — 01/12/2026

- RQ1: hoàn tất 160 hàng kết quả (10 seeds × 4 mức imbalance × 4 điều kiện).
- RQ2: hoàn tất 9 lượt chạy (3 seeds × visual-only/random-text/pretrained-text).
- Metric bất biến với hoán vị cluster IDs; chỉ một Hungarian map toàn cục.
- All = 0.5 × Old + 0.5 × New trong các split đã chạy.
- Split labeled/unlabeled không giao nhau, số mẫu/histogram đúng cấu hình.
- RQ1 quota cứng khớp histogram dự đoán; marginal mềm đúng sai số yêu cầu.
- Toàn bộ prediction arrays khớp các cột metric trong CSV.
- Hai nhánh dual RQ2 có cùng số tham số stage 1, stage 2 và frozen text pathway.
- PDF 28 trang biên dịch thành công với XeLaTeX; không còn undefined citations, missing characters hoặc overfull boxes.
- Đã render và kiểm tra bố cục, bảng, biểu đồ và font tiếng Việt.

Các kiểm tra xác minh tính nhất quán kỹ thuật của pilot, không chứng minh tính tổng quát của kết luận hoặc equivalence với official training code.
