# STIDGCN cải tiến – dự báo lưu lượng giao thông trên PEMS08

Mã nguồn phần cải tiến mô hình **STIDGCN** (Liu & Zhang, *Spatial-Temporal Interactive Dynamic Graph
Convolution Network for Traffic Forecasting*, arXiv:2205.08689) và phần giải thích mô hình (XAI).
Code gốc của tác giả: https://github.com/Aoyu-Liu/STIDGCN

## Các file

| File | Nội dung |
|---|---|
| `model.py`, `train.py` | Code gốc của tác giả, giữ nguyên để so sánh |
| `util.py` | DataLoader, chuẩn hoá z-score, các hàm MAE/RMSE/MAPE có mặt nạ (của tác giả) |
| `ranger21.py` | Optimizer Ranger, đổi sang cú pháp PyTorch 2.x, thuật toán giữ nguyên |
| `model_improved.py` | Mô hình cải tiến: sửa lỗi `memory3`, sửa kỹ thuật nhúng thời gian, ghép chẵn/lẻ nhanh hơn |
| `train_improved.py` | Script huấn luyện mới, có các preset `baseline` / `improved` / `final` |
| `xai.py` | Giải thích mô hình: phân tích lỗi, Integrated Gradients + GradientSHAP, ma trận kề động |
| `ket_qua/` | Kết quả thực nghiệm (16 run, 50 epoch, GPU T4 trên Kaggle) |
| `docs/MO_TA_CAI_TIEN.md` | Mô tả chi tiết từng cải tiến và kết quả |

## Các thay đổi so với code gốc

1. **Sửa lỗi `memory3`**: code gốc khai báo `memory3` nhưng khối IDGCN3 dùng nhầm `memory2`, nên 48.960 tham số
   không bao giờ được học. Bản cải tiến cho IDGCN3 dùng đúng `memory3` (số tham số không đổi: 1.243.845).
2. **Xáo trộn tập train ở mỗi epoch**: code gốc chỉ xáo trộn một lần lúc nạp dữ liệu.
3. **EMA (trung bình động của trọng số)**, dùng để đánh giá và chọn checkpoint.
4. **Sửa quy trình đánh giá**: chọn checkpoint chỉ theo tập validation (code gốc, sau epoch 100, chọn theo tập test),
   tập test chỉ đánh giá một lần ở cuối.
5. Sửa kỹ thuật: chỉ số nhúng thời gian tính trên GPU (làm tròn, chặn biên), `squeeze(-1)`, ghép xen kẽ bằng tensor,
   cú pháp mới cho Ranger.

Tiền xử lý dữ liệu giữ nguyên của tác giả: cửa sổ 12 bước vào, 12 bước ra; chia train/val/test 6:2:2 theo thời gian;
chuẩn hoá z-score kênh lưu lượng bằng thống kê của tập train; bỏ các giá trị thật bằng 0 khi tính loss và chỉ số.

## Kết quả (PEMS08, 50 epoch, trung bình 3 seed 6666 / 1 / 2)

| Cấu hình | Test MAE | Test RMSE | Test MAPE |
|---|---|---|---|
| Baseline (code gốc) | 14,054 ± 0,010 | 23,243 ± 0,010 | 9,49 ± 0,33% |
| **Final** (shuffle + EMA + sửa memory3) | **13,903 ± 0,022** | **23,042 ± 0,017** | **9,06 ± 0,01%** |

Chi tiết từng run và từng bước dự báo nằm trong thư mục `ket_qua/`.

## Cách chạy

```
pip install -r requirements.txt
```

Dữ liệu PEMS08 (`train.npz`, `val.npz`, `test.npz`) lấy từ thư mục `data/PEMS08` trong repo của tác giả,
đặt vào `data/PEMS08/` cạnh các file code.

```
# Huấn luyện
python train_improved.py --data PEMS08 --preset final --epochs 50 --seed 6666
python train_improved.py --data PEMS08 --preset baseline --epochs 50 --seed 6666   # code gốc để so sánh

# Chạy thử nhanh (1 epoch, 5 batch)
python train_improved.py --preset final --epochs 1 --max_batches 5 --out_dir smoke
```

Kết quả mỗi run lưu ở `runs/<tên run>/`: `best.pt`, `last.pt`, `history.csv`, `results.json`, `test_horizons.csv`.

```
# XAI: cần checkpoint đã huấn luyện ở checkpoints/ckpt_s6666.zip, ckpt_s1.zip, ckpt_s2.zip
python xai.py --quick   # chạy thử
python xai.py           # kết quả trong xai_output/
```
