# Khám phá lớp mới từ dữ liệu thiếu nhãn

Hai thí nghiệm khảo sát ảnh hưởng của **phân phối lớp** và **trọng số văn bản CLIP** trong bài toán khám phá lớp tổng quát. Báo cáo tiếng Việt trình bày nền tảng GCD, UNO và GET, sau đó đối chiếu các giả thuyết với dự đoán trên Digits và CIFAR-10.

[Trang đồ án](https://matteophan926.github.io/GCD_temp/) · [Báo cáo PDF](docs/bao-cao.pdf) · [Tải bản v1.0.0](https://github.com/MatteoPhan926/GCD_temp/archive/refs/tags/v1.0.0.zip) · [Hồ sơ kiểm chứng](VALIDATION.md)

## Hai câu hỏi nghiên cứu

| Câu hỏi | Thiết kế đối chứng | Kết quả |
|---|---|---|
| Ép mỗi cụm nhận cùng số ảnh có lợi khi nào? | Digits, 10 lần chia, 4 mức mất cân bằng. Mỗi lần so hai quy tắc gán trên cùng biểu diễn và cùng khởi tạo. | Hạn ngạch đều tăng 3,925 điểm phần trăm ở tỷ số 1 và giảm 14,925 điểm ở tỷ số mục tiêu 20. |
| Trọng số văn bản tiền huấn luyện có cải thiện khám phá lớp mới? | CIFAR-10, 250 ảnh, 3 lần khởi tạo. Hai bộ mã hóa văn bản có cùng kiến trúc và ngân sách học. | Trên độ chính xác chung, tiền huấn luyện trừ ngẫu nhiên đạt −9,0 điểm ở bản gốc và −5,5 điểm khi chạy lại. Ba cặp trên một tập ảnh chưa đủ để khẳng định ưu thế. |

### Những gì phần mở rộng làm rõ

- **Giới hạn của hạn ngạch.** Ở tỷ số mục tiêu 20, dù biểu diễn hoàn hảo, hạn ngạch 40 ảnh mỗi cụm chỉ cho phép đúng tối đa 242 trong 400 ảnh. Trên điểm tổng hợp, gán trực tiếp đạt 93,450%, biên ước lượng từ điểm đạt 93,675% và biên đều đạt 60,625%. Đối chứng gán trực tiếp cho thấy tín hiệu lớp đã mạnh trước bước hiệu chỉnh. [Số liệu theo từng lần chia](results/rq1_prior_uoc_luong.csv)
- **Cấu trúc lỗi trên lớp mới.** Ở lần khởi tạo 1, nhánh chỉ ảnh đạt 1% trên lớp mới. Có 98 trong 100 ảnh mới bị đưa vào các cụm ghép với lớp cũ. Chỉ số Rand hiệu chỉnh trên riêng 100 ảnh mới vẫn đạt 0,565. [Phân tích cụm](results/rq2_cau_truc_cum.csv)
- **Độ nhạy theo khởi tạo.** Mười hai lần bổ sung của riêng nhánh chỉ ảnh đạt 71–93% trên lớp mới. Bảy trong chín lượt chạy lại của thí nghiệm ba đối chứng khớp từng dự đoán. Hai lượt sai khác đều thuộc nhánh văn bản tiền huấn luyện. [Kết quả bổ sung](results/rq2_stabilite_visuelle.csv) · [Kết quả chạy lại](results/kiem_chung/rq2_runs.csv)

## Đọc hồ sơ

| Thành phần | Nội dung |
|---|---|
| [Báo cáo](main.tex) | Nguồn XeLaTeX, phương pháp, công thức, đối chứng, giới hạn và tài liệu tham khảo. |
| [Mã thí nghiệm](experiments/) | Phân cụm, huấn luyện, tổng hợp, phân tích bổ sung và kiểm tra tự động. |
| [Kết quả](results/) | Chỉ số từng lượt, dự đoán, cấu hình, chỉ số mẫu, phiên bản và nguồn dữ liệu. |
| [Kết quả kiểm chứng](results/kiem_chung/) | Dự đoán CIFAR-10 của lượt chạy độc lập, nhật ký huấn luyện và thông tin trích xuất đặc trưng. |
| [Trang trình bày](docs/) | Biểu đồ Digits và ma trận nhầm lẫn có thể tra cứu theo đối chứng, lần khởi tạo và lần chạy. |
| [Hồ sơ ban đầu](https://github.com/MatteoPhan926/GCD_temp/tree/864f787249bde891977866ee53a85ef285a76f75) | Toàn bộ tài liệu và kết quả tại thời điểm tiếp nhận, trước khi biên tập và kiểm chứng. |

## Kiểm tra bản bàn giao

Dùng Python 3.12 trên CPU. Từ thư mục gốc, tạo môi trường riêng. Các lệnh dưới đây dùng cú pháp của Linux hoặc macOS. Các bản PyTorch được khóa theo môi trường Linux x86-64 đã kiểm chứng.

```bash
sha256sum -c SHA256SUMS.txt
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiments/check_results.py
python experiments/kiem_tra_doi_chieu.py
```

## Chạy lại và dựng trang

Nên chạy trong một bản sao riêng vì các chương trình huấn luyện ghi kết quả vào thư mục `results/`. Có thể dùng gói đặc trưng đi kèm để bỏ qua bước trích ảnh. Lần đầu cần mạng để tải trọng số văn bản. Trình chuẩn bị kiểm tra SHA-256 của tệp trọng số ở phiên bản đã cố định.

```bash
python experiments/rq1.py
python experiments/prepare_clip.py --text-only
python experiments/rq2.py
python experiments/phan_tich_bo_sung.py
python experiments/stabilite_visuelle.py
python experiments/summarize.py
python experiments/check_results.py
python experiments/kiem_tra_doi_chieu.py
python experiments/tao_trang.py
latexmk -xelatex main.tex
cp main.pdf docs/bao-cao.pdf
```

Để trích lại đặc trưng từ ảnh CIFAR-10, chạy `python experiments/prepare_clip.py` không kèm tùy chọn, trước khi chạy thí nghiệm thứ hai. Nếu đã tải tệp trọng số của phiên bản quy định, có thể truyền đường dẫn qua `--weights`. Trang web đọc dữ liệu tĩnh, có thể mở `docs/index.html` trực tiếp. Nguồn trang nằm trong thư mục `docs/` của nhánh `main`. GitHub Pages phục vụ bản sao nội dung thư mục này tại gốc nhánh `gh-pages`. [Biên dịch bằng Overleaf](README_OVERLEAF.md)

## Phạm vi diễn giải

Nhãn thật của tập chưa gán nhãn dùng để lập tập chia, sinh bài toán chẩn đoán và chấm điểm. Chỉ đối chứng biết biên thực được cấp tần suất đúng. Phép chấm ghép cụm một lần trên toàn bộ tập chưa gán nhãn rồi giữ ánh xạ khi tính riêng lớp cũ và lớp mới. Kết quả CIFAR-10 dùng một tập chia, bộ mã hóa ảnh đóng băng và bộ điều chỉnh đặc trưng. Thực nghiệm đầy đủ trên CUB và Stanford Cars vẫn là đề cương. [Thiết kế nghiên cứu tiếp theo](experiments/full_study_protocol.yaml)

Dữ liệu, trọng số và phông chữ có nguồn và giấy phép riêng. Các công trình GCD, UNO, GET và CLIP được dẫn trong [tài liệu tham khảo](references.tex).
