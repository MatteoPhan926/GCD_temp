# GCD – UNO – GET: báo cáo và thực nghiệm

Bản báo cáo tiếng Việt với ba phần phương pháp, hai giả thuyết nghiên cứu, mã chạy và kết quả pilot. Số công bố của paper và số pilot được phân biệt trong nội dung. Không phải bản tái lập đầy đủ GCD/UNO/GET.

## Biên dịch báo cáo

- Upload ZIP Overleaf, chọn `main.tex` làm main document và compiler **XeLaTeX**.
- `format.tex` chứa cấu hình độc lập, không cần project cũ.
- Sửa `section/memlist.tex` để thêm tên/MSSV chính thức. Bản hiện tại chỉ ghi ba role vì chưa có danh sách thành viên.
- Logo là tùy chọn: nếu có file chính thức, đặt tại `picture/hcmut.png`.
- Có thể ghép `section/problem.tex`, `gcd.tex`, `uno.tex`, `get.tex`, `bonus.tex` vào project cũ, nhưng phải giữ các macro/packages trong `format.tex`, file `section/rq2_results.tex`, thư mục `results/` (các bảng `.tex`) và `figures/`.
- Không cần chạy lại Python để biên dịch; bảng và hình đã có.

## Chạy thí nghiệm

Python 3.12 được dùng ở lần chạy này. Tạo môi trường riêng, cài `requirements.txt`; xem `environment_versions.json` để biết phiên bản đã chạy. Máy không cần GPU.

```bash
python experiments/rq1.py
python experiments/prepare_clip.py
python experiments/rq2.py
python experiments/summarize.py
python experiments/check_results.py
```

`prepare_clip.py` tải OpenAI CLIP ViT-B/32 qua OpenCLIP và CIFAR-10. Cần Internet và khoảng vài GB dung lượng tạm. Chỉ năm tên lớp cũ được dùng làm prompts. Feature cache nhỏ được kèm trong gói thực nghiệm; text weights lớn được tải qua script, không đóng gói lại. Nếu đã có `cache/cifar10_features.pt` nhưng chưa có `cache/text_state.pt`, vẫn chạy prepare để tạo text weights tương ứng.

Các phép thử:

- **RQ1-A:** Digits, 10 seed × 4 mức imbalance × 2 constrained clustering variants. PCA 16D, 100 labeled, 400 unlabeled, 5 old/5 new. Nhãn U chỉ dùng để thiết lập benchmark và chấm metric.
- **RQ1-B:** scores tổng hợp cố định có class signal, Sinkhorn với uniform hoặc true (oracle) marginal. Oracle không phải phương pháp triển khai.
- **RQ2:** CIFAR-10 250 ảnh, 3 seed tối ưu, ba control: visual-only, random frozen text transformer, pretrained frozen text transformer. Hai control dual cùng kiến trúc, optimizer budget và trainable parameters. Stage 2 dùng visual adapter trên feature frozen; không phải official GET fine-tuning.

Không trộn kết quả task-aware NCD của UNO với All/Old/New trong GCD. Metric dùng một Hungarian map trên toàn bộ U rồi mới cắt Old/New. Không dùng labels U để chọn checkpoint. `check_results.py` kiểm tra các bất biến này ở cấp metric, split và kết quả đã lưu; kiểm tra này không thay thế audit toàn pipeline.

## Dữ liệu và provenance

- `results/*protocol.json`: cấu hình được ghi trước các lượt tính kết quả.
- `results/*runs.csv`: metric theo seed và phương pháp.
- `results/rq1_predictions.json`, `rq2_predictions_*.npy`: prediction arrays.
- `results/*splits.json`, `rq2_data_protocol.json`: chỉ số mẫu và split.
- `results/*paired_ci.json`: khoảng paired-t mô tả; ba seed RQ2 không đủ cho khẳng định tổng quát.
- `results/sources_manifest.json`: URL và SHA-256 của các nguồn paper/code đã đối chiếu.
- `results/rq2_cache_manifest.json`: hash feature/text snapshots.
- `results/environment_versions.json`: phiên bản thư viện.
- `SHA256SUMS.txt`: kiểm tra toàn bộ tệp đóng gói.

Các dependency và dataset tuân theo giấy phép riêng của chủ sở hữu. Không kèm lại PDF paper, code official repository hay toàn bộ ảnh/weights nguồn. Mã experiment trong gói là implementation pilot mới, sử dụng thư viện đã dẫn nguồn.
