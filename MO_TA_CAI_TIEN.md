# MÔ TẢ CHI TIẾT PHẦN CẢI TIẾN STIDGCN VÀ KẾT QUẢ THỰC NGHIỆM

Tài liệu này ghi lại đầy đủ: mô hình gốc, các vấn đề tìm thấy trong code gốc, từng cải tiến
(lý do, cách làm, đoạn code), cách kiểm chứng, thiết kế thực nghiệm 3 đợt và toàn bộ kết quả.
Mọi con số đều lấy từ các lần chạy thật trên Kaggle (file CSV đi kèm).
Quy ước: trong tài liệu dùng dấu phẩy thập phân (14,054); trong file CSV dùng dấu chấm (14.054).

---

## 1. Bối cảnh

### 1.1. Bài báo và code gốc
- Bài báo: Aoyu Liu, Yaying Zhang, *"Spatial-Temporal Interactive Dynamic Graph Convolution Network
  for Traffic Forecasting"*, arXiv:2205.08689v5 (09/2022). Bản đã xuất bản trên IEEE Transactions on
  Intelligent Transportation Systems (TITS, 2024) với tên *"Spatial–Temporal Dynamic Graph Convolutional
  Network With Interactive Learning for Traffic Forecasting"*.
- Code chính thức: https://github.com/Aoyu-Liu/STIDGCN (bản TITS'24). Gồm `model.py`, `train.py`,
  `util.py`, `ranger21.py`, `model_grid.py`, `train_grid.py`.
- **Lưu ý quan trọng:** code (bản TITS) khác với mô tả trong file PDF arXiv v5:
  - PDF v5 mô tả Gumbel-Softmax, ma trận kề định nghĩa trước (đồ thị đường) với ma trận chuyển tiếp
    xuôi/ngược, và ma trận kề thích nghi `E1·E2ᵀ`.
  - Code không dùng Gumbel-Softmax và không dùng đồ thị định nghĩa trước (dòng cộng `adj` bị comment).
    Thay vào đó, code dùng bộ sinh đồ thị gồm ma trận "memory" học được và độ tương đồng dữ liệu,
    cộng thêm nhúng thời gian (giờ trong ngày, ngày trong tuần).
  - Khi viết báo cáo, phần mô tả mô hình nên bám theo **code** (mục 1.3), vì đó là thứ thực sự được chạy.

### 1.2. Bài toán và dữ liệu (PEMS08)
- Dự báo lưu lượng giao thông: dùng 12 bước quá khứ (1 giờ, mỗi bước 5 phút) để dự báo 12 bước tương lai.
- PEMS08: 170 cảm biến, 17.856 bước thời gian, 07/2016 – 08/2016, vùng San Bernardino (Caltrans PeMS).
- Dữ liệu tiền xử lý của tác giả (có sẵn trong repo GitHub): chia train/val/test theo tỉ lệ 6:2:2.
  Sau khi tạo cửa sổ trượt: **10.699 mẫu train, 3.567 mẫu val, 3.567 mẫu test**.
  Mỗi mẫu đầu vào có kích thước (12 bước × 170 nút × 3 đặc trưng).
- 3 đặc trưng đầu vào: lưu lượng; giờ trong ngày (k/288, trong [0, 1)); ngày trong tuần (0–6).
- Lưu lượng được chuẩn hoá z-score bằng trung bình và độ lệch chuẩn của tập train.
- Giá trị 0 (thiếu dữ liệu, khoảng 0,34% trong tập train) được **loại khỏi** loss và metric (masked).

### 1.3. Kiến trúc STIDGCN theo code (`model.py`)
Ký hiệu: B = batch, N = 170 nút, T = 12 bước, C = 48 kênh (cấu hình của tác giả cho PEMS08).

1. **Nhúng đầu vào:**
   - Conv 1×1 biến 3 đặc trưng thành C kênh.
   - Nhúng thời gian: bảng giờ-trong-ngày (288 × C) cộng bảng ngày-trong-tuần (7 × C).
   - Ghép (concat) hai phần trên thành 2C = 96 kênh, tensor kích thước (B, 96, N, 12).
2. **Cây IDGCN (học tương tác)** gồm 3 khối IDGCN:
   - IDGCN1 tách chuỗi 12 bước thành bước chẵn và bước lẻ (6 + 6).
   - IDGCN2 xử lý nhánh chẵn, IDGCN3 xử lý nhánh lẻ; mỗi khối lại tách 6 thành 3 + 3.
   - Trong mỗi khối IDGCN (công thức (3)–(6) trong bài):
     `d = x_odd ⊙ tanh(DGCN(Conv1(x_even)))`, `c = x_even ⊙ tanh(DGCN(Conv2(x_odd)))`,
     `x_odd_out = d + DGCN(Conv3(c))`, `x_even_out = c + DGCN(Conv4(d))`.
     Conv1..4 là khối tích chập thời gian riêng biệt; DGCN dùng chung trong một khối.
   - Các nhánh con được ghép xen kẽ trở lại đúng thứ tự thời gian (12 bước), cộng residual với đầu vào cây.
3. **DGCN (tích chập đồ thị động)**, với H là đặc trưng ẩn:
   - Conv 1×1, sau đó **bộ sinh đồ thị** tạo hai ma trận kề:
     - `A1 = softmax(ReLU(H·M / √C))`, với M là ma trận "memory" học được, kích thước C × N.
     - `A2 = softmax(ReLU(ΣₜH · ΣₜHᵀ / √C))`, là độ tương đồng giữa các nút theo dữ liệu.
   - A1 và A2 được trộn bằng `Linear(2, 1)` rồi softmax, sau đó chỉ giữ top-k = 80% cạnh mạnh nhất mỗi hàng.
   - Diffusion GCN trên đồ thị đó, nhân từng phần tử với tham số `memory` của khối
     (kích thước C × N × T'), rồi cộng residual.
4. **Đầu ra:** GLU + residual, ReLU, rồi Conv (1 × 12) cho ra 12 bước dự báo, kích thước (B, 12, N, 1).

### 1.4. Cấu hình huấn luyện gốc (giữ nguyên cho MỌI thí nghiệm)
| Thành phần | Giá trị |
|---|---|
| Optimizer | Ranger = RAdam + Lookahead (k = 6, α = 0,5) + Gradient Centralization; betas (0,95; 0,999); eps 1e-5 |
| Learning rate | 0,001 |
| Weight decay | 1e-4 |
| Batch size | 64 (168 vòng lặp/epoch) |
| Dropout | 0,1 |
| Gradient clipping | 5 |
| Số kênh | C = 48 (ẩn 96) |
| Loss | MAE có mask (bỏ giá trị thật ≤ 0), tính trên giá trị đã đảo chuẩn hoá |
| Metric | MAE, RMSE, MAPE có mask, tính cho từng bước 1–12 rồi lấy trung bình (giống code gốc) |
| Số epoch | **50** (bài báo: tối đa 500 + early stopping) |
| Số tham số | 1.243.845 |

### 1.5. Môi trường chạy
- Kaggle Notebook, GPU NVIDIA Tesla T4 × 2. Mỗi run dùng 1 GPU, hai run chạy song song.
- PyTorch 2.x (bản cài sẵn trên Kaggle), cuDNN deterministic.
- Seed: 6666 (seed mặc định của tác giả), 1, 2.

---

## 2. Các vấn đề tìm thấy trong code gốc

| # | File (dòng) | Vấn đề | Hậu quả |
|---|---|---|---|
| V1 | `train.py` (302–370) | Sau epoch 100, checkpoint được chọn theo **MAE trên tập test** (`if np.mean(amae) < test_log`) | Rò rỉ tập test vào việc chọn mô hình, nên kết quả báo cáo lạc quan hơn thực tế. Ở 50 epoch, nhánh này chưa bao giờ chạy |
| V2 | `train.py` (302, 311) | Hai điều kiện `if i < 100` và `elif i > 100` bỏ sót epoch 100 | Epoch 100 không được xét để lưu mô hình |
| V3 | `train.py` (213) | Dòng `# dataloader['train_loader'].shuffle()` bị comment | Dữ liệu chỉ được xáo trộn 1 lần lúc nạp, nên mọi epoch duyệt **cùng một thứ tự batch** |
| V4 | `train.py` (85) | Hàm `eval` không dùng `torch.no_grad()` | Validation dựng đồ thị gradient thừa, tốn thời gian và bộ nhớ |
| V5 | `model.py` (240, 264) | Khai báo `self.memory3`, nhưng IDGCN3 lại truyền `emb=self.memory2` | `memory3` (96 × 170 × 3 = **48.960 tham số**, khoảng 3,9% mô hình) không bao giờ nhận gradient. IDGCN2 và IDGCN3 dùng chung một memory |
| V6 | `model.py` (37, 41) | `.type(torch.LongTensor)` tạo chỉ số trên **CPU** ở mỗi lần forward | Đồng bộ GPU↔CPU thừa, làm chậm |
| V7 | `model.py` (98) | `.squeeze()` không chỉ định trục | Đổi shape khi batch = 1 (vẫn chạy được, nhưng dễ gây lỗi) |
| V8 | `model.py` (concat) | Ghép xen kẽ chẵn/lẻ bằng vòng lặp Python | Chậm hơn thao tác tensor |
| V9 | `ranger21.py` | Dùng cú pháp đã deprecated: `add_(scalar, tensor)`, `addcmul_(scalar, t1, t2)`... | Cảnh báo trên PyTorch 2.x; sẽ lỗi khi PyTorch bỏ hẳn các cú pháp này |

---

## 3. Các thay đổi đã thực hiện

Code mới gồm 4 file, đặt cùng thư mục với code gốc:
- `model_improved.py`: mô hình, có cờ bật/tắt từng thay đổi.
- `train_improved.py`: script huấn luyện thay `train.py`, có preset `baseline` / `improved` / `final`.
- `ranger21.py`: bản sửa cú pháp, thuật toán giữ nguyên.
- `compare_results.py`: tổng hợp kết quả.

Preset `baseline` dùng **nguyên `model.py` gốc** và quy trình huấn luyện gốc, để so sánh công bằng.

### 3.1. Ba cải tiến có trong cấu hình cuối cùng (`--preset final`)

#### (1) Xáo trộn lại tập train ở mỗi epoch (cờ `--shuffle 1`), sửa V3
- **Lý do:** trong code gốc, thứ tự các batch giống hệt nhau ở mọi epoch. Gradient vì thế mang thiên lệch
  theo thứ tự cố định đó, và mô hình mất đi tính ngẫu nhiên của SGD vốn giúp tổng quát hoá tốt hơn.
  Xáo trộn mỗi epoch là thực hành chuẩn khi huấn luyện mạng nơ-ron.
- **Cách làm:** gọi lại hàm `shuffle()` có sẵn trong `util.DataLoader` của tác giả
  (hoán vị ngẫu nhiên `np.random.permutation`, có seed) ở đầu mỗi epoch:
  ```python
  for epoch in range(start_epoch, args.epochs):
      if args.shuffle:
          train_loader.shuffle()
  ```
- **Chi phí:** không thêm tham số, thời gian không đáng kể.

#### (2) Trung bình động luỹ thừa của trọng số – EMA (cờ `--ema 1`, `--ema_decay 0.999`)
- **Lý do:** với learning rate cố định, trọng số dao động quanh vùng tối ưu. Val MAE của baseline vì thế
  nhảy lên xuống giữa các epoch (ví dụ 14,76 → 15,20 → 14,60 ở epoch 24–26).
  EMA lấy trung bình các trọng số gần đây, cho một điểm nằm "giữa" vùng dao động, thường tổng quát hoá tốt hơn.
- **Cách làm:** giữ một bản sao mô hình θ_EMA; sau **mỗi bước optimizer** cập nhật
  `θ_EMA ← d·θ_EMA + (1 − d)·θ`, với `d = min(0,999; (1 + n)/(10 + n))`
  (n là số lần cập nhật; công thức này giúp EMA bắt kịp nhanh ở đầu quá trình).
  Với 168 bước/epoch, hằng số thời gian khoảng 1.000 bước, tức khoảng 6 epoch.
  **Validation, chọn checkpoint và test đều dùng θ_EMA.** Huấn luyện vẫn cập nhật θ như bình thường.
  ```python
  class ModelEMA:
      def __init__(self, model, decay):
          self.module = copy.deepcopy(model).eval()
          self.decay, self.updates = decay, 0
      @torch.no_grad()
      def update(self, model):
          self.updates += 1
          d = min(self.decay, (1 + self.updates) / (10 + self.updates))
          for e, m in zip(self.module.parameters(), model.parameters()):
              e.mul_(d).add_(m.detach(), alpha=1 - d)
  ```
- **Chi phí:** không thêm tham số học; thêm 1 bản sao trọng số trong bộ nhớ; thời gian không đáng kể.

#### (3) Sửa lỗi `memory3` (cờ `--fix_memory3 1`), sửa V5
- **Lý do:** đây là lỗi copy-paste. `memory3` được khai báo nhưng không được dùng,
  nên nhánh lẻ (IDGCN3) bị buộc dùng chung tham số với nhánh chẵn (IDGCN2).
- **Cách làm:**
  ```python
  # Gốc:  self.IDGCN3 = IDGCN(..., emb=self.memory2)
  self.IDGCN3 = IDGCN(..., emb=self.memory3 if fix_memory3 else self.memory2)
  ```
- **Chi phí:** số tham số **không đổi** (memory3 vốn đã có, chỉ là trước đây không được dùng).

### 3.2. Sửa quy trình đánh giá (áp dụng cho CẢ baseline và bản cải tiến), sửa V1, V2, V4
- Chọn checkpoint **chỉ theo val MAE**, xét ở mọi epoch.
- Tập test được đánh giá **đúng một lần** ở cuối, với checkpoint tốt nhất theo validation.
- Validation chạy trong `torch.no_grad()`.
- Metric test tính giống code gốc: MAE/RMSE/MAPE có mask cho từng bước 1–12, rồi lấy trung bình.

### 3.3. Sửa kỹ thuật (không làm thay đổi kết quả), sửa V6–V9
- Chỉ số nhúng thời gian tính trên GPU, có làm tròn và chặn biên:
  `torch.round(x * 288).long().clamp_(0, 287)`.
- `squeeze(-1)` thay cho `squeeze()`.
- Ghép xen kẽ bằng `torch.stack([even, odd], -1).reshape(B, C, N, 2T)`.
- `ranger21.py` chuyển sang cú pháp mới: `add_(t, alpha=…)`, `addcmul_(t1, t2, value=…)`, `addcdiv_(…, value=…)`.
- Thêm resume (`last.pt`), lưu `history.csv` / `results.json` / `test_horizons.csv` cho mỗi run.

### 3.4. Hai thay đổi đã thử nhưng LOẠI BỎ (có số liệu chứng minh)

#### (4) Nhúng định danh nút – node embedding (cờ `--node_emb 1`)
- **Ý tưởng** (từ STID, Shao et al., CIKM 2022): mô hình gốc chỉ nhúng thời gian, nên hai cảm biến có cùng
  lưu lượng tại cùng thời điểm có đầu vào giống hệt nhau. Thêm cho mỗi nút một vector học được,
  `E ∈ R^(N × 2C)`, khởi tạo Xavier, cộng vào biểu diễn đầu vào: `X' = X + Eᵀ`.
  Số tham số thêm: 170 × 96 = 16.320.
- **Kết quả: có hại.** Thêm riêng vào baseline, test MAE tăng **+0,20** (14,254 so với 14,054).
- **Nguyên nhân: overfitting.** Mọi run có node embedding đều có train loss cuối khoảng 13,28–13,29,
  thấp hơn rõ mọi run không có node embedding (13,46–13,65), nhưng val MAE lại cao hơn.
  Embedding riêng cho từng nút giúp mô hình "học thuộc" đặc điểm từng cảm biến trên tập train.

#### (5) Lịch learning rate "flat + cosine" (cờ `--sched flatcos`)
- **Ý tưởng:** giữ LR = 0,001 trong 50% số epoch đầu, sau đó giảm theo cosine về 1% (1e-5):
  `lr(e) = lr₀ · [r + (1 − r) · 0,5 · (1 + cos(π·t))]`, với `t = (e − flat + 1)/(E − flat)`, r = 0,01.
- **Kết quả:**
  - Thêm riêng vào baseline thì có ích nhẹ (MAE −0,07).
  - Khi đi cùng shuffle + EMA (ứng viên A) lại **kém hơn** không dùng nó (ứng viên B) ở cả 3 seed:
    val MAE cao hơn 0,08–0,11. Cách giải thích hợp lý: EMA và giảm LR đều làm "mượt" trọng số ở cuối
    quá trình huấn luyện, nên tác dụng trùng nhau; giảm LR còn làm mất phần khám phá có lợi của LR lớn.
  - Vì vậy bị loại khỏi cấu hình cuối.

---

## 4. Kiểm chứng tính đúng đắn của code mới

1. **Tương đương với bản gốc:** khi tắt mọi cờ cải tiến, `model_improved.py` nạp được trọng số của
   `model.py` gốc và cho đầu ra **giống hệt** trên dữ liệu PEMS08 thật (sai khác tuyệt đối lớn nhất = 0,0).
   Như vậy các sửa kỹ thuật ở mục 3.3 không làm thay đổi mô hình.
2. **Ranger mới giống hệt bản cũ:** với cùng gradient, sau 1 / 6 / 7 / 14 bước, trọng số trùng khớp hoàn toàn (sai khác 0,0).
3. Đã kiểm tra trên PyTorch 2.x:
   - `memory3.grad is None` ở bản gốc, nhưng có gradient ở bản sửa.
   - Toàn bộ pipeline (train → val → chọn checkpoint → test → resume) chạy đúng.
   - Notebook Kaggle chạy trọn luồng.

---

## 5. Thiết kế thực nghiệm (3 đợt, tất cả 50 epoch, cùng GPU T4, cùng siêu tham số)

| Đợt | Mục đích | Các run |
|---|---|---|
| 1 | So sánh nhanh baseline với bản "improved" bật cả 5 thay đổi (1–5) | baseline, improved (seed 6666) |
| 2 | **Ablation cộng dần:** thêm TỪNG thay đổi vào baseline; đo nhiễu giữa các seed | baseline seed 1 và 2; baseline + shuffle / + EMA / + flatcos / + memory3 / + node_emb; improved bỏ flatcos (seed 6666) |
| 3 | Xác nhận cấu hình cuối trên 3 seed; **chọn theo val MAE** | Ứng viên A: shuffle + EMA + flatcos + memory3; Ứng viên B: shuffle + EMA + memory3 (seed 6666, 1, 2) |

Nguyên tắc: so sánh trong cùng môi trường; chọn cấu hình bằng tập validation, **không** bằng tập test;
báo cáo trung bình ± độ lệch chuẩn trên 3 seed.

---

## 6. Kết quả

### 6.1. Đợt 1 (seed 6666)
| Cấu hình | Val MAE | Test MAE | Test RMSE | Test MAPE | Best epoch |
|---|---|---|---|---|---|
| Baseline | 14,123 | **14,044** | **23,251** | **9,21%** | 49 |
| Improved (bật cả 5 thay đổi) | 14,286 | 14,178 | 23,288 | 9,37% | 44 |

Improved kém hơn ở cả 12 bước dự báo (+0,10 đến +0,18 MAE mỗi bước).
Train loss cuối của improved thấp hơn (13,28 so với 13,56), nhưng val MAE lại cao hơn: dấu hiệu overfitting.

Sau đợt 1, giả thuyết ban đầu là lịch flatcos gây hại. **Giả thuyết này sai**: đợt 2 cho thấy nguyên nhân là node embedding.

### 6.2. Đợt 2 – ablation (thêm riêng từng thay đổi vào baseline)
Mức nhiễu: baseline 3 seed có test MAE 14,044 / 14,064 / 14,053, tức **14,054 ± 0,010**.

| Cấu hình (seed 6666) | Val MAE | Test MAE | Δ MAE so với baseline* | Test RMSE | Test MAPE | Train loss cuối |
|---|---|---|---|---|---|---|
| Baseline (TB 3 seed) | 14,132 ± 0,014 | 14,054 ± 0,010 | — | 23,243 ± 0,010 | 9,49 ± 0,33% | 13,60 |
| + shuffle | 14,026 | **13,922** | **−0,13** | 23,129 | 9,12% | 13,54 |
| + EMA | 14,023 | **13,926** | **−0,13** | **23,048** | 9,13% | 13,56 |
| + flatcos | 14,092 | 13,988 | −0,07 | 23,093 | 9,11% | 13,55 |
| + sửa memory3 | 14,084 | 14,000 | −0,05 | 23,158 | 9,25% | 13,59 |
| + node embedding | 14,332 | 14,254 | **+0,20** | 23,641 | 9,43% | **13,29** |
| Improved bỏ flatcos (vẫn có node_emb) | 14,233 | 14,140 | +0,09 | 23,405 | 9,40% | 13,29 |

\* So với trung bình baseline 3 seed (14,054).

### 6.3. Đợt 3 – cấu hình cuối (trung bình ± độ lệch chuẩn, 3 seed)
| Cấu hình | Val MAE | Test MAE | Test RMSE | Test MAPE |
|---|---|---|---|---|
| Baseline (code gốc) | 14,132 ± 0,014 | 14,054 ± 0,010 | 23,243 ± 0,010 | 9,49 ± 0,33% |
| Ứng viên A: shuffle + EMA + flatcos + memory3 | 14,071 ± 0,035 | 13,992 ± 0,025 | 23,092 ± 0,054 | 9,10 ± 0,01% |
| **Ứng viên B (FINAL): shuffle + EMA + memory3** | **13,972 ± 0,034** | **13,903 ± 0,022** | **23,042 ± 0,017** | **9,06 ± 0,01%** |

Từng seed:
| Seed | Baseline MAE / RMSE / MAPE | Final (B) MAE / RMSE / MAPE | Δ MAE | Δ RMSE |
|---|---|---|---|---|
| 6666 | 14,044 / 23,251 / 9,21% | 13,879 / 23,056 / 9,07% | −0,164 | −0,196 |
| 1 | 14,064 / 23,247 / 9,41% | 13,923 / 23,022 / 9,04% | −0,141 | −0,224 |
| 2 | 14,053 / 23,233 / 9,85% | 13,906 / 23,047 / 9,06% | −0,147 | −0,186 |

**Chọn B** vì có val MAE trung bình thấp nhất (và thấp hơn A ở cả 3 seed).

### 6.4. Tổng kết: bản cải tiến cuối (B) so với code gốc
| Chỉ số | Baseline | Final | Thay đổi |
|---|---|---|---|
| Test MAE | 14,054 ± 0,010 | 13,903 ± 0,022 | **−0,151 (−1,07%)** |
| Test RMSE | 23,243 ± 0,010 | 23,042 ± 0,017 | **−0,201 (−0,87%)** |
| Test MAPE | 9,49 ± 0,33% | 9,06 ± 0,01% | **−0,43 điểm %** (−4,6% tương đối) |
| Số tham số | 1.243.845 | 1.243.845 | không đổi |
| Thời gian/epoch (T4)** | ≈ 118 s | ≈ 105 s | nhanh hơn ≈ 11% |

\*\* Hai run chạy song song trên 2 GPU, dùng chung 4 vCPU, nên thời gian chỉ mang tính tham khảo.
Phần nhanh hơn đến từ các sửa kỹ thuật (mục 3.3).

Kiểm định Welch t-test (3 seed mỗi bên):
- MAE: t = −10,7; df ≈ 2,8; p ≈ 0,002.
- RMSE: t = −17,5; p ≈ 0,0004.
- (Ứng viên A so với baseline, MAE: p ≈ 0,035.)

Chỉ có 3 seed nên kiểm định có độ tin cậy hạn chế. Tuy vậy, bản cải tiến tốt hơn ở **cả 3 seed** và **cả 12 bước dự báo**.

### 6.5. Kết quả theo từng bước dự báo (trung bình 3 seed)
| Bước (phút) | MAE gốc | MAE A | MAE final | RMSE gốc | RMSE final | MAPE gốc | MAPE final |
|---|---|---|---|---|---|---|---|
| 1 (5) | 12,504 | 12,421 | 12,345 | 19,780 | 19,666 | 8,93% | 8,05% |
| 2 (10) | 12,841 | 12,842 | 12,754 | 20,754 | 20,679 | 8,63% | 8,30% |
| 3 (15) | 13,209 | 13,193 | 13,106 | 21,584 | 21,464 | 8,82% | 8,52% |
| 4 (20) | 13,531 | 13,498 | 13,411 | 22,279 | 22,149 | 9,25% | 8,70% |
| 5 (25) | 13,831 | 13,764 | 13,671 | 22,886 | 22,708 | 9,26% | 8,87% |
| 6 (30) | 14,023 | 13,974 | 13,885 | 23,345 | 23,158 | 9,54% | 9,03% |
| 7 (35) | 14,296 | 14,209 | 14,118 | 23,832 | 23,599 | 9,82% | 9,17% |
| 8 (40) | 14,505 | 14,411 | 14,321 | 24,207 | 23,970 | 9,77% | 9,32% |
| 9 (45) | 14,685 | 14,605 | 14,516 | 24,583 | 24,292 | 9,71% | 9,46% |
| 10 (50) | 14,850 | 14,772 | 14,689 | 24,882 | 24,605 | 9,87% | 9,60% |
| 11 (55) | 15,055 | 14,974 | 14,879 | 25,189 | 24,907 | 9,95% | 9,74% |
| 12 (60) | 15,315 | 15,246 | 15,141 | 25,600 | 25,302 | 10,35% | 9,95% |

---

## 7. Phân tích và kết luận
1. **Cải tiến hiệu quả nhất là hai thay đổi trong quy trình huấn luyện**: xáo trộn dữ liệu mỗi epoch
   và EMA, mỗi cái giảm khoảng 0,13 MAE. Cả hai không thêm tham số và gần như không tốn thêm thời gian.
2. **Sửa lỗi memory3** giúp thêm một chút (−0,05) và làm mô hình đúng với thiết kế (không còn tham số "chết").
3. **Hiệu quả không cộng dồn:** riêng shuffle −0,13, riêng EMA −0,13, gộp cả ba thay đổi −0,15.
   Lý do là các cơ chế này đều giảm nhiễu/dao động trong huấn luyện, nên tác dụng chồng lên nhau.
4. **Không phải "thêm thành phần" nào cũng tốt hơn:**
   - Node embedding (một kỹ thuật được chứng minh hiệu quả ở mô hình khác) gây overfitting trên STIDGCN/PEMS08.
     Có thể vì mô hình đã có các tham số theo từng nút (memory trong bộ sinh đồ thị và trong DGCN).
   - Lịch giảm LR có ích khi đứng riêng nhưng có hại khi kết hợp với EMA.
   - Điều này cho thấy giá trị của ablation từng phần, thay vì gộp mọi thay đổi rồi đánh giá một lần (bài học từ đợt 1).
5. **Độ ổn định tăng:** MAPE của baseline dao động 9,21–9,85% giữa các seed; bản cải tiến chỉ 9,04–9,07%.
6. **Mô hình chưa hội tụ hẳn:** cả 3 seed của bản cuối đều đạt best ở epoch 50 (val vẫn đang giảm).

---

## 8. Hạn chế và hướng phát triển
- Chỉ thực nghiệm trên **1 dataset (PEMS08)** và **50 epoch** (bài báo dùng tối đa 500 epoch).
  Cải tiến chưa được kiểm chứng trên PEMS03/04/07 hoặc khi huấn luyện dài.
- Ablation ở đợt 2 mỗi thay đổi chỉ chạy **1 seed**; độ lệch chuẩn được ước lượng từ 3 seed.
- Mức cải thiện tuyệt đối nhỏ (khoảng 1% MAE), dù nhất quán.
- Hướng tiếp theo:
  - Chạy baseline và final trên PEMS04 (notebook có sẵn `ROUND = 4`).
  - Huấn luyện 150–300 epoch.
  - Thử regularization cho node embedding (dropout, số chiều nhỏ hơn).
  - Đưa đồ thị đường định nghĩa trước vào bộ sinh đồ thị (như mô tả trong bài báo v5).

---

## 9. Lưu ý khi so sánh với con số trong bài báo
- Bảng 3 của bài báo (arXiv v5), STIDGCN trên PEMS08: MAE 14,03; RMSE 23,35; MAPE 9,15%.
  Kết quả này huấn luyện tới 500 epoch, và từ phiên bản mô hình cũ hơn code hiện tại.
- Log PEMS08 trong repo của tác giả (đúng code hiện tại):
  - Ở epoch 50: val MAE 14,03.
  - Tốt nhất ở epoch 195: test MAE 13,48; RMSE 23,49; MAPE 8,93%. Checkpoint này được **chọn theo tập test** (vấn đề V1).
- Vì khác số epoch và khác quy trình chọn mô hình, **không** nên so trực tiếp kết quả 50 epoch với các con số trên.
  Kết luận đúng là: *"Trong cùng điều kiện (50 epoch, cùng siêu tham số, cùng phần cứng, chọn mô hình
  theo validation), bản cải tiến giảm MAE 1,07%, RMSE 0,87% và MAPE 0,43 điểm % so với code gốc,
  nhất quán trên 3 seed và 12 bước dự báo, không tăng số tham số."*

---

## 10. Các file dữ liệu đi kèm
- `ket_qua_tong_hop_PEMS08.csv`: 16 run (3 đợt). Cột: cấu hình, run_name, seed, best_epoch,
  val_mae, test_mae, test_rmse, test_mape_pct, sec_per_epoch.
- `ket_qua_theo_buoc_du_bao_PEMS08.csv`: test MAE/RMSE/MAPE theo từng bước 1–12 của mọi run.
  Dùng để vẽ biểu đồ sai số theo bước dự báo.
- `lich_su_huan_luyen_PEMS08.csv`: theo từng epoch của mọi run (lr, train_loss, val_mae, val_rmse, val_mape).
  Dùng để vẽ đường học (learning curve).
- Code: `model_improved.py`, `train_improved.py` (bản cải tiến); `model.py`, `train.py` (bản gốc của tác giả).
