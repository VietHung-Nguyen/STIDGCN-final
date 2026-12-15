import os, re, sys, glob, json, math, pickle, zipfile, time, shutil, tempfile, argparse, urllib.request
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")                      # chỉ lưu file PNG, không mở cửa sổ
import matplotlib.pyplot as plt

try:
    sys.stdout.reconfigure(encoding="utf-8")   # in tiếng Việt đúng trên console Windows
except Exception:
    pass

try:
    import captum
    from captum.attr import IntegratedGradients, GradientShap
except ImportError:
    sys.exit("Chưa cài captum. Chạy:  pip install -r requirements.txt")

# =====================================================================================
# CẤU HÌNH - sửa ở đây nếu bạn đặt file ở chỗ khác
# =====================================================================================
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))      # thư mục chứa xai.py và model_improved.py

CHECKPOINTS = {                                                # seed -> file checkpoint (.zip/.pt) hoặc thư mục đã giải nén
    6666: os.path.join(PROJECT_DIR, "checkpoints", "ckpt_s6666.zip"),
    1:    os.path.join(PROJECT_DIR, "checkpoints", "ckpt_s1.zip"),
    2:    os.path.join(PROJECT_DIR, "checkpoints", "ckpt_s2.zip"),
}
DATA_DIR = os.path.join(PROJECT_DIR, "data", "PEMS08")         # chứa train.npz, val.npz, test.npz
ADJ_PKL = os.path.join(PROJECT_DIR, "data", "adj_mx.pkl")      # tuỳ chọn, phải là ma trận 170x170 của PEMS08
DISTANCE_CSV = os.path.join(PROJECT_DIR, "data", "PEMS08_distance.csv")  # tuỳ chọn; không có thì tự tải về
DISTANCE_URL = "https://raw.githubusercontent.com/wanhuaiyu/ASTGCN/master/data/PEMS08/distance.csv"
XAI_OUT = os.path.join(PROJECT_DIR, "xai_output")              # nơi lưu kết quả

DATASET, NUM_NODES, CHANNELS, GRANULARITY, INPUT_DIM = "PEMS08", 170, 48, 288, 3
SEEDS = [6666, 1, 2]
MAIN_SEED = 6666              # seed dùng cho IG/GradientSHAP và ma trận kề động
HORIZONS = [1, 6, 12]         # bước dự báo cần giải thích (5, 30, 60 phút)
NODE_HORIZON = 3              # bước dự báo khi giải thích riêng từng cảm biến đích (15 phút)
TOPK = 5                      # số láng giềng mạnh nhất mỗi nút trong ma trận kề động
BATCH = 64
PEAK_HOURS = [7, 8, 16, 17, 18]   # giờ cao điểm (sáng 7-9h, chiều 16-19h), chỉ áp dụng ngày thường
NIGHT_HOURS = [0, 1, 2, 3, 4, 5]

# Số mẫu cho phần XAI: (số mẫu giải thích, số bước IG, số mẫu nhiễu GradientSHAP, số baseline SHAP, số mẫu cho ma trận kề)
PRESETS = {
    "quick": (8, 4, 4, 4, 256),          # vài phút - chỉ để kiểm tra
    "cpu":   (32, 16, 8, 16, 3567),      # mặc định khi không có GPU, khoảng 8-20 phút
    "full":  (96, 32, 16, 32, 3567),     # giống bản Kaggle
}
# =====================================================================================

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="chạy thử nhanh với rất ít mẫu")
ap.add_argument("--full", action="store_true", help="cấu hình đầy đủ (giống Kaggle)")
ap.add_argument("--cpu", action="store_true", help="bắt buộc dùng CPU dù có GPU")
args, _ = ap.parse_known_args()

DEVICE = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
preset = "quick" if args.quick else "full" if (args.full or DEVICE.type == "cuda") else "cpu"
N_XAI, IG_STEPS, GS_SAMPLES, N_SHAP_BASE, N_ADJ = PRESETS[preset]
if DEVICE.type == "cpu":
    torch.set_num_threads(max(1, os.cpu_count() or 1))
os.makedirs(XAI_OUT, exist_ok=True)
for sub in ["loi", "ig_shap", "do_thi"]:
    os.makedirs(os.path.join(XAI_OUT, sub), exist_ok=True)
print(f"captum {captum.__version__} | torch {torch.__version__} | thiết bị: {DEVICE} | chế độ: {preset}")
print("Kết quả ->", XAI_OUT)
T_START = time.time()

def step(title):
    print(f"\n===== {title}  (đã chạy {time.time() - T_START:.0f}s) =====", flush=True)

# Màu: lưu lượng / giờ / thứ (thứ tự cố định)
C_FLOW, C_TOD, C_DOW, C_GREY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
FEAT_NAMES = ["Lưu lượng", "Giờ trong ngày", "Thứ trong tuần"]
FEAT_COLORS = [C_FLOW, C_TOD, C_DOW]
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "font.size": 10})

def savefig(fig, name):
    path = os.path.join(XAI_OUT, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("  đã lưu", path)

def savecsv(df, name, index=False):
    path = os.path.join(XAI_OUT, name)
    df.to_csv(path, index=index, encoding="utf-8-sig")
    print("  đã lưu", path)

def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")

def find_checkpoint(seed):
    path = CHECKPOINTS.get(seed)
    if not path or not os.path.exists(path):
        alt = [p for p in glob.glob(os.path.join(PROJECT_DIR, "checkpoints", f"*s{seed}*"))
               if re.search(rf"s{seed}(?![0-9])", os.path.basename(p))]
        if not alt:
            return None, None
        path = alt[0]
    if os.path.isdir(path):                       # thư mục đã giải nén: tìm data.pkl rồi đóng gói lại
        pkls = glob.glob(os.path.join(path, "**", "data.pkl"), recursive=True)
        if not pkls:
            return None, None
        root = os.path.dirname(pkls[0])
        dst = os.path.join(tempfile.gettempdir(), f"ckpt_s{seed}.pt")
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED, strict_timestamps=False) as z:
            for dp, _, fs in os.walk(root):
                for f in fs:
                    p = os.path.join(dp, f)
                    z.write(p, os.path.join("best", os.path.relpath(p, root)).replace(os.sep, "/"))
        obj = torch_load(dst)
    else:
        obj = torch_load(path)
    if isinstance(obj, dict) and isinstance(obj.get("model"), dict):
        obj = obj["model"]
    return obj, path

if not all(os.path.exists(os.path.join(DATA_DIR, f)) for f in ["train.npz", "val.npz", "test.npz"]):
    sys.exit(f"Không thấy train.npz / val.npz / test.npz trong {DATA_DIR}. Sửa DATA_DIR ở đầu file.")
DATA_DIR_XAI = DATA_DIR

# =====================================================================================
# nạp dữ liệu (z-score theo train), nạp 3 mô hình, dự báo toàn bộ tập test
# =====================================================================================
step("Bước 1/6: nạp dữ liệu và mô hình")
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
from model_improved import STIDGCN

x_train_flow = np.load(os.path.join(DATA_DIR_XAI, "train.npz"))["x"][..., 0]
MEAN, STD = float(x_train_flow.mean()), float(x_train_flow.std())   # giống util.StandardScaler của tác giả
tod_train = np.load(os.path.join(DATA_DIR_XAI, "train.npz"))["x"][:, -1, 0, 1]
dow_train = np.load(os.path.join(DATA_DIR_XAI, "train.npz"))["x"][:, -1, 0, 2]
flow_train_last = x_train_flow[:, -1, :].mean(1)
print(f"Chuẩn hoá z-score theo train: mean = {MEAN:.3f}, std = {STD:.3f}")

# Xác định 2 ngày cuối tuần từ dữ liệu: 2 giá trị day-of-week có lưu lượng cao điểm sáng (7-9h) thấp nhất.
morning = (tod_train * 24 >= 7) & (tod_train * 24 < 9)
dow_peak = pd.Series(flow_train_last[morning]).groupby(np.round(dow_train[morning]).astype(int)).mean()
WEEKEND = sorted(dow_peak.nsmallest(2).index.tolist())
print("Lưu lượng TB 7-9h theo mã thứ:", dow_peak.round(1).to_dict(), "-> mã cuối tuần:", WEEKEND)
# PEMS08 bắt đầu 01/07/2016 (thứ Sáu) nên mã 0 = thứ Sáu, mã 1-2 = thứ Bảy, Chủ nhật.

test = np.load(os.path.join(DATA_DIR_XAI, "test.npz"))
x_test_raw = test["x"].astype(np.float32)                    # (S, 12, N, 3)
y_test = test["y"][..., 0].transpose(0, 2, 1).astype(np.float32)  # (S, N, 12)
x_test = x_test_raw.copy()
x_test[..., 0] = (x_test[..., 0] - MEAN) / STD
S = x_test.shape[0]

def load_model(seed):
    sd, src = find_checkpoint(seed)
    if sd is None:
        print(f"  seed {seed}: KHÔNG tìm thấy checkpoint")
        return None
    m = STIDGCN(DEVICE, INPUT_DIM, NUM_NODES, CHANNELS, GRANULARITY, 0.1,
                use_node_emb=False, fix_memory3=True)          # cấu hình FINAL
    m.load_state_dict(sd)
    print(f"  seed {seed}: nạp từ {src}")
    return m.to(DEVICE).eval()

models = {}
for s in SEEDS:
    m_ = load_model(s)
    if m_ is not None:
        models[s] = m_
if not models:
    sys.exit("Không tìm thấy checkpoint nào. Kiểm tra CHECKPOINTS ở đầu file (mặc định: thư mục checkpoints/).")
missing = [s for s in SEEDS if s not in models]
if missing:
    print(f"!! Thiếu checkpoint cho seed {missing} -> chỉ phân tích với seed {list(models)}")
SEEDS = list(models)
if MAIN_SEED not in models:
    MAIN_SEED = SEEDS[0]
print("Seed dùng:", SEEDS, "| seed chính cho IG/GradientSHAP và ma trận kề:", MAIN_SEED)

def to_input(xb):
    return torch.from_numpy(xb).float().to(DEVICE).transpose(1, 3)   # (B, 3, N, T)

@torch.no_grad()
def predict_all(m, x):
    out = []
    for i in range(0, len(x), BATCH):
        o = m(to_input(x[i:i + BATCH]))                  # (B, 12, N, 1)
        out.append((o[..., 0].transpose(1, 2) * STD + MEAN).cpu().numpy())  # (B, N, 12)
    return np.concatenate(out)

t0 = time.time()
preds = {s: predict_all(models[s], x_test) for s in SEEDS}   # mỗi phần tử (S, N, 12)
print(f"Dự báo xong {S} mẫu test x {len(SEEDS)} seed trong {time.time() - t0:.1f}s")

MASK = y_test > 0                                           # giống train.py: bỏ các giá trị thật = 0

def masked_metrics(p, r):
    m = r > 0
    e = p[m] - r[m]
    return dict(MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()), MAPE=(np.abs(e) / r[m]).mean() * 100)

rows = []
for s in SEEDS:
    hz = [masked_metrics(preds[s][..., h], y_test[..., h]) for h in range(12)]
    rows.append(dict(seed=s, **{k: np.mean([d[k] for d in hz]) for k in ["MAE", "RMSE", "MAPE"]}))
overall = pd.DataFrame(rows)
print("Kiểm tra: kết quả test (trung bình 12 bước) - phải khớp với kết quả huấn luyện")
print(overall.round(3).to_string(index=False))
savecsv(overall, "loi/tong_quan_theo_seed.csv")

# =====================================================================================
# phân tích lỗi (giờ, cao điểm/thấp điểm, ngày thường/cuối tuần, cảm biến, bước dự báo)
# =====================================================================================
step("Bước 2/6: phân tích lỗi")
# Thời điểm của từng giá trị được dự báo: bước đầu vào cuối + h * 5 phút
slot_last = np.round(x_test_raw[:, -1, 0, 1] * GRANULARITY).astype(int)
dow_last = np.round(x_test_raw[:, -1, 0, 2]).astype(int)
slot = slot_last[:, None] + np.arange(1, 13)[None, :]                     # (S, 12)
dow_t = (dow_last[:, None] + slot // GRANULARITY) % 7
hour_t = (slot % GRANULARITY) * 24 // GRANULARITY                        # giờ 0-23
weekend_t = np.isin(dow_t, WEEKEND)

def period_of(hour, weekend):
    p = np.full(hour.shape, "Thấp điểm ban ngày", dtype=object)
    p[np.isin(hour, [7, 8])] = "Cao điểm sáng (7-9h)"
    p[np.isin(hour, [16, 17, 18])] = "Cao điểm chiều (16-19h)"
    p[np.isin(hour, NIGHT_HOURS)] = "Ban đêm (0-6h)"
    p[np.isin(hour, [19, 20, 21, 22, 23])] = "Tối (19-24h)"
    return p
PERIODS = ["Cao điểm sáng (7-9h)", "Cao điểm chiều (16-19h)", "Thấp điểm ban ngày", "Tối (19-24h)", "Ban đêm (0-6h)"]
period_t = period_of(hour_t, weekend_t)

def bcast(a):            # (S, 12) -> (S, N, 12)
    return np.broadcast_to(a[:, None, :], y_test.shape)

def group_table(keys: dict):
    """Lỗi theo nhóm cho từng seed rồi lấy trung bình ± độ lệch chuẩn qua 3 seed."""
    df = pd.DataFrame({k: v[MASK] for k, v in keys.items()})
    df["real"] = y_test[MASK]
    for s in SEEDS:
        e = preds[s][MASK] - df["real"].values
        df[f"ae_{s}"], df[f"se_{s}"], df[f"ape_{s}"] = np.abs(e), e ** 2, np.abs(e) / df["real"].values
    g = df.groupby(list(keys))
    out = pd.DataFrame({"so_diem": g.size(), "luu_luong_tb": g["real"].mean()})
    mae = pd.concat([g[f"ae_{s}"].mean() for s in SEEDS], axis=1)
    rmse = pd.concat([np.sqrt(g[f"se_{s}"].mean()) for s in SEEDS], axis=1)
    mape = pd.concat([g[f"ape_{s}"].mean() * 100 for s in SEEDS], axis=1)
    out["MAE"], out["MAE_std_seed"] = mae.mean(axis=1), mae.std(axis=1)
    out["RMSE"], out["MAPE_%"] = rmse.mean(axis=1), mape.mean(axis=1)
    return out.reset_index()

daytype = np.where(weekend_t, "Cuối tuần", "Ngày thường")
# 3a. Theo giờ x loại ngày
by_hour = group_table({"loai_ngay": bcast(daytype), "gio": bcast(hour_t)})
savecsv(by_hour.round(4), "loi/loi_theo_gio.csv")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for dt, c in [("Ngày thường", C_FLOW), ("Cuối tuần", C_TOD)]:
    d = by_hour[by_hour.loai_ngay == dt]
    axes[0].plot(d.gio, d.MAE, color=c, lw=2, marker="o", ms=4, label=dt)
    axes[0].fill_between(d.gio, d.MAE - d.MAE_std_seed, d.MAE + d.MAE_std_seed, color=c, alpha=0.15)
    axes[1].plot(d.gio, d.luu_luong_tb, color=c, lw=2, marker="o", ms=4, label=dt)
for a in axes:
    a.axvspan(7, 9, color=C_GREY, alpha=0.12); a.axvspan(16, 19, color=C_GREY, alpha=0.12)
    a.set_xlabel("Giờ trong ngày"); a.set_xticks(range(0, 24, 2)); a.legend()
axes[0].set_ylabel("MAE (xe/5 phút)"); axes[0].set_title("MAE theo giờ (dải mờ: ±1 độ lệch chuẩn qua 3 seed)")
axes[1].set_ylabel("Lưu lượng thực TB"); axes[1].set_title("Lưu lượng thực tế theo giờ (vùng xám: giờ cao điểm)")
savefig(fig, "loi/loi_theo_gio.png")

# 3b. Theo khung giờ (cao điểm / thấp điểm) x loại ngày
by_period = group_table({"loai_ngay": bcast(daytype), "khung_gio": bcast(period_t)})
by_period["khung_gio"] = pd.Categorical(by_period.khung_gio, PERIODS, ordered=True)
by_period = by_period.sort_values(["loai_ngay", "khung_gio"])
savecsv(by_period.round(4), "loi/loi_theo_khung_gio.csv")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
w = 0.38
for j, (col, lab) in enumerate([("MAE", "MAE"), ("MAPE_%", "MAPE (%)")]):
    for i, (dt, c) in enumerate([("Ngày thường", C_FLOW), ("Cuối tuần", C_TOD)]):
        d = by_period[by_period.loai_ngay == dt].set_index("khung_gio").reindex(PERIODS)
        axes[j].bar(np.arange(len(PERIODS)) + (i - 0.5) * w, d[col], w * 0.95, color=c, label=dt)
    axes[j].set_xticks(range(len(PERIODS))); axes[j].set_xticklabels(PERIODS, rotation=20, ha="right")
    axes[j].set_ylabel(lab); axes[j].legend(); axes[j].grid(axis="x", visible=False)
axes[0].set_title("MAE theo khung giờ"); axes[1].set_title("MAPE theo khung giờ")
savefig(fig, "loi/loi_theo_khung_gio.png")

# 3c. Theo bước dự báo, theo từng seed
hz_rows = []
for s in SEEDS:
    for h in range(12):
        hz_rows.append(dict(seed=s, buoc=h + 1, phut=5 * (h + 1), **masked_metrics(preds[s][..., h], y_test[..., h])))
by_hz = pd.DataFrame(hz_rows)
hz_sum = by_hz.groupby(["buoc", "phut"])[["MAE", "RMSE", "MAPE"]].agg(["mean", "std"])
hz_sum.columns = [f"{a}_{b}" for a, b in hz_sum.columns]
hz_sum = hz_sum.reset_index()
savecsv(by_hz.round(4), "loi/loi_theo_buoc_du_bao_tung_seed.csv")
savecsv(hz_sum.round(4), "loi/loi_theo_buoc_du_bao.csv")
by_hz_period = group_table({"khung_gio": bcast(np.where(weekend_t, "Cuối tuần", period_t)),
                            "buoc": bcast(np.tile(np.arange(1, 13), (S, 1)))})
piv = by_hz_period.pivot(index="khung_gio", columns="buoc", values="MAE").reindex(PERIODS + ["Cuối tuần"])
savecsv(piv.round(4), "loi/mae_khung_gio_x_buoc.csv", index=True)
fig, axes = plt.subplots(1, 3, figsize=(15, 4), gridspec_kw={"width_ratios": [1, 1, 1.5]})
for a, k, lab in [(axes[0], "MAE", "MAE"), (axes[1], "RMSE", "RMSE")]:
    a.plot(hz_sum.phut, hz_sum[f"{k}_mean"], color=C_FLOW, lw=2, marker="o", ms=5)
    a.fill_between(hz_sum.phut, hz_sum[f"{k}_mean"] - hz_sum[f"{k}_std"], hz_sum[f"{k}_mean"] + hz_sum[f"{k}_std"],
                   color=C_FLOW, alpha=0.15)
    a.set_xlabel("Tầm dự báo (phút)"); a.set_ylabel(lab); a.set_title(f"{lab} theo bước dự báo (TB 3 seed)")
im = axes[2].imshow(piv.values, aspect="auto", cmap="Blues")
axes[2].set_yticks(range(len(piv))); axes[2].set_yticklabels(piv.index)
axes[2].set_xticks(range(12)); axes[2].set_xticklabels([5 * (i + 1) for i in range(12)])
axes[2].set_xlabel("Tầm dự báo (phút)"); axes[2].set_title("MAE theo khung giờ x tầm dự báo"); axes[2].grid(False)
fig.colorbar(im, ax=axes[2], label="MAE")
savefig(fig, "loi/loi_theo_buoc_du_bao.png")

# 3d. Theo cảm biến
by_node = group_table({"cam_bien": np.broadcast_to(np.arange(NUM_NODES)[None, :, None], y_test.shape)})
by_node = by_node.sort_values("MAE", ascending=False)
savecsv(by_node.round(4), "loi/loi_theo_cam_bien.csv")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
top = by_node.head(20)
axes[0].bar(range(20), top.MAE, color=C_FLOW, yerr=top.MAE_std_seed, ecolor="#555555", capsize=2)
axes[0].axhline(by_node.MAE.median(), color=C_GREY, ls="--", lw=1.5, label=f"Trung vị mọi cảm biến ({by_node.MAE.median():.2f})")
axes[0].set_xticks(range(20)); axes[0].set_xticklabels(top.cam_bien, rotation=90)
axes[0].set_xlabel("Cảm biến"); axes[0].set_ylabel("MAE"); axes[0].set_title("20 cảm biến có MAE cao nhất")
axes[0].legend(); axes[0].grid(axis="x", visible=False)
axes[1].scatter(by_node.luu_luong_tb, by_node.MAE, s=18, color=C_FLOW, alpha=0.8, edgecolor="white", lw=0.5)
for _, r in by_node.head(5).iterrows():
    axes[1].annotate(int(r.cam_bien), (r.luu_luong_tb, r.MAE), fontsize=8, xytext=(3, 3), textcoords="offset points")
rho = by_node[["luu_luong_tb", "MAE"]].corr(method="spearman").iloc[0, 1]
axes[1].set_xlabel("Lưu lượng thực TB"); axes[1].set_ylabel("MAE")
axes[1].set_title(f"MAE và lưu lượng từng cảm biến (Spearman ρ = {rho:.2f})")
savefig(fig, "loi/loi_theo_cam_bien.png")
print(by_period[["loai_ngay", "khung_gio", "MAE", "RMSE", "MAPE_%"]].round(2).to_string(index=False))

# =====================================================================================
# đồ thị vật lý (adj_mx.pkl hoặc distance.csv) - dùng để so sánh
# =====================================================================================
step("Bước 3/6: đồ thị vật lý")
from scipy.sparse.csgraph import shortest_path

def load_physical_graph():
    if ADJ_PKL and os.path.exists(ADJ_PKL):
        with open(ADJ_PKL, "rb") as f:
            try:
                obj = pickle.load(f)
            except UnicodeDecodeError:
                f.seek(0); obj = pickle.load(f, encoding="latin1")
        A = np.asarray(obj[-1] if isinstance(obj, (list, tuple)) else obj, dtype=float)
        if A.shape == (NUM_NODES, NUM_NODES):
            print("Đồ thị vật lý: dùng", ADJ_PKL)
            return A, "adj_mx.pkl"
        print(f"!! {ADJ_PKL} có kích thước {A.shape}, không phải {NUM_NODES}x{NUM_NODES} của PEMS08 -> bỏ qua.")
    path = DISTANCE_CSV
    if not os.path.exists(path):
        try:
            print("Tải distance.csv của PEMS08 từ", DISTANCE_URL)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            urllib.request.urlretrieve(DISTANCE_URL, path)
        except Exception as e:
            print("!! Không tải được distance.csv (bỏ qua phần so sánh với đồ thị vật lý):", e)
            return None, None
    d = pd.read_csv(path)
    d.columns = ["from", "to", "cost"][:len(d.columns)]
    sigma = d["cost"].std()
    A = np.zeros((NUM_NODES, NUM_NODES))
    for a, b, c in d[["from", "to", "cost"]].itertuples(index=False):
        A[int(a), int(b)] = np.exp(-(c / sigma) ** 2)       # nhân Gauss theo khoảng cách (như DCRNN)
    print(f"Đồ thị vật lý: dựng từ {path} ({len(d)} cạnh, nhân Gauss sigma = {sigma:.1f})")
    return A, "distance.csv"

A_phys, A_src = load_physical_graph()
if A_phys is not None:
    A_bin = ((A_phys + A_phys.T) > 0).astype(float)
    np.fill_diagonal(A_bin, 0)
    HOP = shortest_path(A_bin, unweighted=True, directed=False)  # số bước nhảy trên đồ thị vật lý (inf nếu không nối)
    DEG = A_bin.sum(1)
    print(f"  {int(A_bin.sum() // 2)} cạnh vô hướng, bậc TB {DEG.mean():.2f}, "
          f"{np.isinf(HOP).any(1).sum()} nút có cặp không liên thông")
else:
    HOP = DEG = None

def hop_bucket(h):
    return np.where(np.isinf(h), "không nối", np.where(h >= 5, "5+", np.minimum(h, 5).astype(int).astype(str)))
HOP_ORDER = ["0", "1", "2", "3", "4", "5+", "không nối"]

# =====================================================================================
# Integrated Gradients và GradientSHAP (Captum)
# =====================================================================================
step("Bước 4/6: Integrated Gradients và GradientSHAP")
# Giờ trong ngày / thứ trong tuần đi vào mô hình theo 2 đường:
#   (a) giá trị thô qua start_conv (khả vi), (b) tra bảng nhúng TemporalEmbedding (chỉ số nguyên, KHÔNG khả vi).
# Vì vậy ta giải thích theo 3 đầu vào: x (B,3,N,T) và 2 vector nhúng e_day, e_week (B,T,N,F).
# Đóng góp của "giờ" = đóng góp kênh giờ thô + tổng đóng góp của e_day; tương tự cho "thứ".
# Baseline IG = 0 ở mọi đầu vào: lưu lượng bằng trung bình train (z = 0), không có thông tin thời gian.
class ExplainWrapper(nn.Module):
    def __init__(self, m, horizon, node=None):
        super().__init__()
        self.m, self.h, self.node = m, horizon, node

    def forward(self, x, e_day, e_week):
        m = self.m
        time_emb = (e_day + e_week).permute(0, 3, 2, 1)            # (B, F, N, T)
        z = torch.cat([m.start_conv(x), time_emb], dim=1)
        if getattr(m, "use_node_emb", False):
            z = z + m.node_emb.t().unsqueeze(0).unsqueeze(-1)
        z = m.tree(z)
        z = m.glu(z) + z
        out = m.regression_layer(F.relu(z))[:, self.h - 1, :, 0] * STD + MEAN   # (B, N) xe/5 phút
        return out.mean(1) if self.node is None else out[:, self.node]

def embed_inputs(m, xb):
    x = to_input(xb)                                    # (B, 3, N, T)
    xt = x.permute(0, 3, 2, 1)                          # (B, T, N, 3)
    te = m.Temb
    tod = torch.round(xt[..., 1] * te.time).long().clamp(0, te.time - 1)
    dow = torch.round(xt[..., 2]).long().clamp(0, 6)
    return x, te.time_day[tod].detach(), te.time_week[dow].detach()

m_main = models[MAIN_SEED]
for p_ in m_main.parameters():
    p_.requires_grad_(False)

# Kiểm tra wrapper cho kết quả giống hệt mô hình gốc
with torch.no_grad():
    xb = x_test[:4]
    ref = (m_main(to_input(xb))[:, 0, :, 0] * STD + MEAN).mean(1)
    got = ExplainWrapper(m_main, 1)(*embed_inputs(m_main, xb))
    print("Sai khác wrapper vs mô hình:", float((ref - got).abs().max()))

# Chọn mẫu: một nửa có thời điểm dự báo trong giờ cao điểm ngày thường, một nửa ngoài cao điểm
rng = np.random.default_rng(0)
is_peak = (~weekend_t[:, 0]) & np.isin(hour_t[:, 0], PEAK_HOURS)
idx_peak = rng.choice(np.where(is_peak)[0], N_XAI // 2, replace=False)
idx_off = rng.choice(np.where(~is_peak)[0], N_XAI - N_XAI // 2, replace=False)
xai_idx = np.concatenate([idx_peak, idx_off])
xai_group = np.array(["Cao điểm"] * len(idx_peak) + ["Ngoài cao điểm"] * len(idx_off))

# Phân phối baseline cho GradientSHAP: mẫu ngẫu nhiên của tập train (đã z-score)
x_tr_all = np.load(os.path.join(DATA_DIR_XAI, "train.npz"))["x"]
base_idx = rng.choice(len(x_tr_all), N_SHAP_BASE, replace=False)
x_base = x_tr_all[base_idx].astype(np.float32)
x_base[..., 0] = (x_base[..., 0] - MEAN) / STD
del x_tr_all
shap_base = embed_inputs(m_main, x_base)

def combine(attrs):
    """(attr_x, attr_day, attr_week) -> mảng (B, 3 đặc trưng, N, T) có dấu."""
    ax, ad, aw = [a.detach().cpu().numpy() for a in attrs]
    flow = ax[:, 0]
    tod = ax[:, 1] + ad.sum(-1).transpose(0, 2, 1)
    dow = ax[:, 2] + aw.sum(-1).transpose(0, 2, 1)
    return np.stack([flow, tod, dow], 1)

def run_attr(method, horizon, node=None, idx=xai_idx):
    f = ExplainWrapper(m_main, horizon, node)
    out, deltas = [], []
    for i in range(0, len(idx), 16):
        inp = embed_inputs(m_main, x_test[idx[i:i + 16]])
        if method == "IG":
            ig = IntegratedGradients(f)
            base = tuple(torch.zeros_like(t) for t in inp)
            a, d = ig.attribute(inp, baselines=base, n_steps=IG_STEPS, internal_batch_size=64,
                                return_convergence_delta=True)
            with torch.no_grad():
                gap = (f(*inp) - f(*base)).abs()
            deltas.append((d.abs() / gap.clamp_min(1e-6)).cpu().numpy())
        else:
            gs = GradientShap(f)
            a = gs.attribute(inp, baselines=shap_base, n_samples=GS_SAMPLES, stdevs=0.01)
        out.append(combine(a))
    A = np.concatenate(out)
    if deltas:
        print(f"    IG h={horizon} node={node}: sai số hội tụ tương đối TB = {np.concatenate(deltas).mean():.3%}")
    return A

t0 = time.time()
ATTR = {}
for method in ["IG", "GradientSHAP"]:
    for h in HORIZONS:
        ATTR[(method, h)] = run_attr(method, h)
print(f"Tính attribution xong trong {time.time() - t0:.1f}s")

# 5a. Đóng góp theo đặc trưng và theo nhóm thời điểm
rows = []
for (method, h), A in ATTR.items():
    absA = np.abs(A).sum(axis=(2, 3))                     # (B, 3): tổng |đóng góp| mỗi đặc trưng
    for grp in ["Tất cả", "Cao điểm", "Ngoài cao điểm"]:
        sel = slice(None) if grp == "Tất cả" else (xai_group == grp)
        tot = absA[sel].sum()
        for k, name in enumerate(FEAT_NAMES):
            rows.append(dict(phuong_phap=method, buoc=h, nhom=grp, dac_trung=name,
                             ty_le_phan_tram=100 * absA[sel, k].sum() / tot,
                             dong_gop_tuyet_doi_tb=absA[sel, k].mean(),
                             dong_gop_co_dau_tb=A[sel][:, k].sum(axis=(1, 2)).mean()))
feat_df = pd.DataFrame(rows)
savecsv(feat_df.round(4), "ig_shap/dong_gop_theo_dac_trung.csv")

fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for a, method in zip(axes, ["IG", "GradientSHAP"]):
    d = feat_df[(feat_df.phuong_phap == method)]
    labels, bottoms = [], None
    combos = [(h, g) for h in HORIZONS for g in ["Cao điểm", "Ngoài cao điểm"]]
    xs = np.arange(len(combos))
    bottom = np.zeros(len(combos))
    for k, name in enumerate(FEAT_NAMES):
        vals = np.array([d[(d.buoc == h) & (d.nhom == g) & (d.dac_trung == name)].ty_le_phan_tram.iloc[0] for h, g in combos])
        a.bar(xs, vals, 0.7, bottom=bottom, color=FEAT_COLORS[k], label=name, edgecolor="white", lw=1.5)
        for xi, v, b in zip(xs, vals, bottom):
            if v > 6:
                a.text(xi, b + v / 2, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=8)
        bottom += vals
    a.set_xticks(xs); a.set_xticklabels([f"{5*h} phút\n{g}" for h, g in combos], fontsize=8)
    a.set_title(f"{method}: tỷ lệ |đóng góp| theo đặc trưng"); a.grid(axis="x", visible=False)
axes[0].set_ylabel("% tổng |đóng góp|"); axes[0].legend(loc="lower left", fontsize=8)
savefig(fig, "ig_shap/dong_gop_theo_dac_trung.png")

# 5b. Đóng góp theo bước thời gian đầu vào (t-11 ... t)
rows = []
for (method, h), A in ATTR.items():
    absA = np.abs(A).sum(axis=2).mean(0)                    # (3, T)
    for k, name in enumerate(FEAT_NAMES):
        for t in range(12):
            rows.append(dict(phuong_phap=method, buoc=h, dac_trung=name, buoc_vao=t - 11,
                             dong_gop_tuyet_doi_tb=absA[k, t]))
time_df = pd.DataFrame(rows)
savecsv(time_df.round(5), "ig_shap/dong_gop_theo_buoc_thoi_gian.csv")
lagl = [f"t{t - 11}" if t < 11 else "t" for t in range(12)]
fig, axes = plt.subplots(2, len(HORIZONS), figsize=(4.2 * len(HORIZONS), 7), sharex=True)
for r, method in enumerate(["IG", "GradientSHAP"]):
    for c, h in enumerate(HORIZONS):
        a = axes[r, c]
        d = time_df[(time_df.phuong_phap == method) & (time_df.buoc == h)]
        bottom = np.zeros(12)
        for k, name in enumerate(FEAT_NAMES):
            v = d[d.dac_trung == name].sort_values("buoc_vao").dong_gop_tuyet_doi_tb.values
            a.bar(range(12), v, 0.75, bottom=bottom, color=FEAT_COLORS[k], label=name, edgecolor="white", lw=1)
            bottom += v
        a.set_title(f"{method} - dự báo {5 * h} phút"); a.grid(axis="x", visible=False)
        a.set_xticks(range(12)); a.set_xticklabels(lagl, rotation=90, fontsize=8)
    axes[r, 0].set_ylabel("|đóng góp| TB (xe/5 phút)")
axes[0, 0].legend(fontsize=8)
for a in axes[-1]:
    a.set_xlabel("Bước thời gian đầu vào (mỗi bước 5 phút)")
savefig(fig, "ig_shap/dong_gop_theo_buoc_thoi_gian.png")

# 5c. Đóng góp theo cảm biến nguồn (đích = lưu lượng TB toàn mạng)
rows = []
for (method, h), A in ATTR.items():
    v = np.abs(A).sum(axis=(1, 3)).mean(0)                   # (N,)
    for n in range(NUM_NODES):
        rows.append(dict(phuong_phap=method, buoc=h, cam_bien=n, dong_gop_tuyet_doi_tb=v[n],
                         bac_do_thi=DEG[n] if DEG is not None else np.nan))
node_attr_df = pd.DataFrame(rows)
savecsv(node_attr_df.round(5), "ig_shap/dong_gop_theo_cam_bien.csv")
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
d = node_attr_df[(node_attr_df.phuong_phap == "IG") & (node_attr_df.buoc == HORIZONS[0])].sort_values("dong_gop_tuyet_doi_tb", ascending=False)
axes[0].bar(range(20), d.head(20).dong_gop_tuyet_doi_tb, color=C_FLOW)
axes[0].set_xticks(range(20)); axes[0].set_xticklabels(d.head(20).cam_bien, rotation=90)
axes[0].set_xlabel("Cảm biến"); axes[0].set_ylabel("|đóng góp| TB"); axes[0].grid(axis="x", visible=False)
axes[0].set_title(f"IG: 20 cảm biến ảnh hưởng nhất tới dự báo TB toàn mạng ({5*HORIZONS[0]} phút)")
heat = np.stack([node_attr_df[(node_attr_df.phuong_phap == "IG") & (node_attr_df.buoc == h)]
                 .sort_values("cam_bien").dong_gop_tuyet_doi_tb.values for h in HORIZONS])
heat = heat / heat.sum(1, keepdims=True) * 100
im = axes[1].imshow(heat, aspect="auto", cmap="Blues")
axes[1].set_yticks(range(len(HORIZONS))); axes[1].set_yticklabels([f"{5*h} phút" for h in HORIZONS])
axes[1].set_xlabel("Cảm biến"); axes[1].set_title("IG: % đóng góp của từng cảm biến theo tầm dự báo"); axes[1].grid(False)
fig.colorbar(im, ax=axes[1], label="% tổng |đóng góp|")
savefig(fig, "ig_shap/dong_gop_theo_cam_bien.png")

# 5d. Giải thích riêng cho từng cảm biến đích: cảm biến nguồn nào ảnh hưởng, có phải láng giềng gần không?
node_mae = by_node.set_index("cam_bien").MAE
TARGET_NODES = [int(node_mae.idxmax()), int((node_mae - node_mae.median()).abs().idxmin()), int(node_mae.idxmin())]
TARGET_DESC = ["MAE cao nhất", "MAE trung vị", "MAE thấp nhất"]
rows, hop_rows = [], []
for tn, desc in zip(TARGET_NODES, TARGET_DESC):
    A = run_attr("IG", NODE_HORIZON, node=tn)
    v = np.abs(A).sum(axis=(1, 3)).mean(0)                   # (N,)
    share = v / v.sum() * 100
    feat_share = np.abs(A).sum(axis=(0, 2, 3)); feat_share = feat_share / feat_share.sum() * 100
    order = np.argsort(-v)
    for rank, n in enumerate(order[:10]):
        rows.append(dict(cam_bien_dich=tn, mo_ta=desc, hang=rank + 1, cam_bien_nguon=int(n), ty_le_phan_tram=share[n],
                         so_buoc_nhay=HOP[tn, n] if HOP is not None else np.nan,
                         **{f"ty_le_{nm}": fs for nm, fs in zip(["luu_luong", "gio", "thu"], feat_share)}))
    if HOP is not None:
        hb = hop_bucket(HOP[tn])
        for b in HOP_ORDER:
            m_ = hb == b
            if m_.any():
                hop_rows.append(dict(cam_bien_dich=tn, mo_ta=desc, so_buoc_nhay=b, so_cam_bien=int(m_.sum()),
                                     ty_le_tong_phan_tram=share[m_].sum(), ty_le_tb_moi_cam_bien=share[m_].mean()))
tn_df = pd.DataFrame(rows)
savecsv(tn_df.round(4), "ig_shap/cam_bien_dich_top10_nguon.csv")
print(tn_df[["cam_bien_dich", "mo_ta", "hang", "cam_bien_nguon", "ty_le_phan_tram", "so_buoc_nhay"]].round(2).to_string(index=False))
if hop_rows:
    hop_df = pd.DataFrame(hop_rows)
    savecsv(hop_df.round(4), "ig_shap/cam_bien_dich_theo_khoang_cach.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.27
    for i, (tn, desc) in enumerate(zip(TARGET_NODES, TARGET_DESC)):
        d = hop_df[hop_df.cam_bien_dich == tn].set_index("so_buoc_nhay").reindex(HOP_ORDER)
        ax.bar(np.arange(len(HOP_ORDER)) + (i - 1) * w, d.ty_le_tb_moi_cam_bien, w * 0.95,
               color=FEAT_COLORS[i], label=f"Cảm biến {tn} ({desc})")
    ax.set_xticks(range(len(HOP_ORDER))); ax.set_xticklabels(HOP_ORDER)
    ax.set_xlabel("Số bước nhảy từ cảm biến đích trên đồ thị vật lý (0 = chính nó)")
    ax.set_ylabel("% đóng góp TB của MỘT cảm biến")
    ax.set_title(f"IG: ảnh hưởng theo khoảng cách đồ thị (dự báo {5*NODE_HORIZON} phút)")
    ax.legend(fontsize=8); ax.grid(axis="x", visible=False)
    savefig(fig, "ig_shap/cam_bien_dich_theo_khoang_cach.png")

# 5e. Mức đồng thuận giữa IG và GradientSHAP (xếp hạng cảm biến)
agree = []
for h in HORIZONS:
    a = node_attr_df[(node_attr_df.phuong_phap == "IG") & (node_attr_df.buoc == h)].sort_values("cam_bien").dong_gop_tuyet_doi_tb
    b = node_attr_df[(node_attr_df.phuong_phap == "GradientSHAP") & (node_attr_df.buoc == h)].sort_values("cam_bien").dong_gop_tuyet_doi_tb
    top_a, top_b = set(np.argsort(-a.values)[:20]), set(np.argsort(-b.values)[:20])
    agree.append(dict(buoc=h, spearman_cam_bien=pd.Series(a.values).corr(pd.Series(b.values), method="spearman"),
                      trung_top20=len(top_a & top_b)))
savecsv(pd.DataFrame(agree).round(4), "ig_shap/dong_thuan_IG_GradientSHAP.csv")
print(pd.DataFrame(agree).round(3).to_string(index=False))

# =====================================================================================
# ma trận kề động của Graph_Generator
# =====================================================================================
step("Bước 5/6: ma trận kề động")
# Mỗi khối IDGCN (3 khối) có 1 Graph_Generator, được gọi 4 lần mỗi lượt forward. Ta móc (hook) đầu ra
# (B, N, N) và lấy trung bình theo mẫu, theo lần gọi; đồng thời theo dõi theo giờ trong ngày.
gens = {f"IDGCN{k}": getattr(m_main.tree, f"IDGCN{k}").dgcn.generator for k in [1, 2, 3]}
acc = {k: np.zeros((NUM_NODES, NUM_NODES)) for k in gens}
cnt = {k: 0 for k in gens}
hour_acc = np.zeros((24, NUM_NODES, NUM_NODES)); hour_cnt = np.zeros(24)
hour_entropy = np.zeros(24)
cur = {}

def make_hook(name):
    def hook(mod, inp, out):
        a = out.detach().double()                                 # (B, N, N)
        acc[name] += a.sum(0).cpu().numpy(); cnt[name] += a.shape[0]
        hrs = cur["hour"]
        hs = torch.zeros(24, NUM_NODES, NUM_NODES, dtype=torch.float64, device=a.device)
        hs.index_add_(0, hrs, a)
        hour_acc[:] += hs.cpu().numpy()
        ent = a.max(-1).values.mean(-1) * NUM_NODES             # trọng số lớn nhất mỗi hàng, so với mức đều 1/N
        hour_entropy[:] += torch.zeros(24, dtype=torch.float64, device=a.device).index_add_(0, hrs, ent).cpu().numpy()
        hour_cnt[:] += np.bincount(hrs.cpu().numpy(), minlength=24)
    return hook

handles = [g.register_forward_hook(make_hook(n)) for n, g in gens.items()]
adj_idx = np.arange(S) if N_ADJ >= S else np.sort(np.random.default_rng(1).choice(S, N_ADJ, replace=False))
hour_in = (np.round(x_test_raw[:, -1, 0, 1] * GRANULARITY).astype(int) % GRANULARITY) * 24 // GRANULARITY  # giờ của bước vào cuối
t0 = time.time()
with torch.no_grad():
    for i in range(0, len(adj_idx), BATCH):
        b = adj_idx[i:i + BATCH]
        cur["hour"] = torch.from_numpy(hour_in[b]).long().to(DEVICE)
        m_main(to_input(x_test[b]))
for h_ in handles:
    h_.remove()
print(f"Thu thập ma trận kề động trên {len(adj_idx)} mẫu trong {time.time() - t0:.1f}s")

mean_layer = {k: acc[k] / cnt[k] for k in gens}
A_dyn = np.mean([mean_layer[k] for k in gens], axis=0)
hour_mean = hour_acc / np.maximum(hour_cnt, 1)[:, None, None]
hour_ent = hour_entropy / np.maximum(hour_cnt, 1)
np.savez_compressed(os.path.join(XAI_OUT, "do_thi/ma_tran_ke_dong_trung_binh.npz"),
                    tat_ca=A_dyn, **mean_layer, theo_gio=hour_mean.astype(np.float32))

# 6a. Heatmap: trung bình 3 khối, từng khối, đồ thị vật lý
panels = [("Động - TB 3 khối", A_dyn)] + [(f"Động - {k}", mean_layer[k]) for k in gens]
if A_phys is not None:
    panels.append((f"Vật lý ({A_src})", ((A_phys + A_phys.T) > 0).astype(float)))
fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.2))
for a, (t, M) in zip(axes, panels):
    vmax = np.percentile(M, 99.5) if M.max() > 0 else 1
    im = a.imshow(M, cmap="Blues", vmin=0, vmax=vmax, interpolation="nearest")
    a.set_title(t); a.set_xlabel("Nút đích (cột)"); a.set_ylabel("Nút nguồn (hàng)"); a.grid(False)
    fig.colorbar(im, ax=a, fraction=0.046)
savefig(fig, "do_thi/heatmap_ma_tran_ke.png")

# 6b. Top-k láng giềng mỗi nút (bỏ chính nó)
rows = []
for name, M in [("TB 3 khối", A_dyn)] + list(mean_layer.items()):
    M2 = M.copy(); np.fill_diagonal(M2, -np.inf)
    top = np.argsort(-M2, axis=1)[:, :TOPK]
    for n in range(NUM_NODES):
        for r, j in enumerate(top[n]):
            rows.append(dict(khoi=name, nut=n, hang=r + 1, lang_gieng=int(j), trong_so=M[n, j],
                             la_canh_vat_ly=bool(A_bin[n, j]) if A_phys is not None else np.nan,
                             so_buoc_nhay=HOP[n, j] if HOP is not None else np.nan))
topk_df = pd.DataFrame(rows)
savecsv(topk_df.round(6), "do_thi/top_k_lang_gieng.csv")

# 6c. So sánh với đồ thị vật lý
if A_phys is not None:
    from scipy.stats import spearmanr
    off = ~np.eye(NUM_NODES, dtype=bool)
    finite = off & ~np.isinf(HOP)
    rand_hop = HOP[finite].mean()
    summ = []
    for name, M in [("TB 3 khối", A_dyn)] + list(mean_layer.items()):
        d = topk_df[topk_df.khoi == name]
        Wg = np.maximum(A_phys, A_phys.T)
        summ.append(dict(
            khoi=name,
            precision_at_k_canh_vat_ly=d.la_canh_vat_ly.mean(),
            precision_ngau_nhien=A_bin[off].mean(),
            so_buoc_nhay_tb_topk=d.so_buoc_nhay.replace(np.inf, np.nan).mean(),
            so_buoc_nhay_tb_ngau_nhien=rand_hop,
            ty_le_trong_so_tren_canh_vat_ly=(M * A_bin).sum() / (M * off).sum(),
            ty_le_cap_la_canh_vat_ly=A_bin[off].mean(),
            spearman_voi_nhan_gauss=spearmanr(M[off], Wg[off]).correlation,
            spearman_voi_so_buoc_nhay=spearmanr(M[finite], -HOP[finite]).correlation,
            trong_so_tu_lien_ket_tb=np.diag(M).mean(),
            trong_so_tb_moi_cap=M[off].mean()))
    summ_df = pd.DataFrame(summ)
    savecsv(summ_df.round(5), "do_thi/so_sanh_voi_do_thi_vat_ly.csv")
    print(summ_df.round(4).T.to_string())

    # Trọng số TB theo số bước nhảy
    hb = hop_bucket(HOP)
    hop_w = pd.DataFrame([dict(khoi=name, so_buoc_nhay=b, trong_so_tb=M[hb == b].mean(), so_cap=int((hb == b).sum()))
                          for name, M in [("TB 3 khối", A_dyn)] + list(mean_layer.items())
                          for b in HOP_ORDER if (hb == b).any()])
    savecsv(hop_w.round(6), "do_thi/trong_so_theo_so_buoc_nhay.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    names = ["TB 3 khối"] + list(gens)
    cols = [C_GREY, C_FLOW, C_TOD, C_DOW]
    w = 0.2
    for i, (name, c) in enumerate(zip(names, cols)):
        d = hop_w[hop_w.khoi == name].set_index("so_buoc_nhay").reindex(HOP_ORDER)
        axes[0].bar(np.arange(len(HOP_ORDER)) + (i - 1.5) * w, d.trong_so_tb, w * 0.95, color=c, label=name)
    axes[0].axhline(1 / NUM_NODES, color="#333333", ls="--", lw=1, label="Đều (1/N)")
    axes[0].set_xticks(range(len(HOP_ORDER))); axes[0].set_xticklabels(HOP_ORDER)
    axes[0].set_xlabel("Số bước nhảy trên đồ thị vật lý"); axes[0].set_ylabel("Trọng số kề động TB")
    axes[0].set_title("Trọng số kề động theo khoảng cách đồ thị"); axes[0].legend(fontsize=8); axes[0].grid(axis="x", visible=False)
    x_ = np.arange(len(summ_df))
    axes[1].bar(x_ - 0.2, summ_df.precision_at_k_canh_vat_ly * 100, 0.38, color=C_FLOW, label=f"Top-{TOPK} động là cạnh vật lý")
    axes[1].bar(x_ + 0.2, summ_df.precision_ngau_nhien * 100, 0.38, color=C_GREY, label="Chọn ngẫu nhiên")
    axes[1].set_xticks(x_); axes[1].set_xticklabels(summ_df.khoi); axes[1].set_ylabel("%")
    axes[1].set_title(f"Precision@{TOPK}: láng giềng động trùng cạnh vật lý"); axes[1].legend(fontsize=8)
    axes[1].grid(axis="x", visible=False)
    savefig(fig, "do_thi/so_sanh_voi_do_thi_vat_ly.png")

# 6d. Ma trận kề động thay đổi theo giờ trong ngày
valid_h = hour_cnt > 0
dist = np.array([np.linalg.norm(hour_mean[h] - A_dyn) / np.linalg.norm(A_dyn) if valid_h[h] else np.nan for h in range(24)])
hub = pd.DataFrame({"nut": np.arange(NUM_NODES), "tong_trong_so_vao": A_dyn.sum(0),
                    "bac_vat_ly": DEG if DEG is not None else np.nan}).sort_values("tong_trong_so_vao", ascending=False)
savecsv(hub.round(5), "do_thi/nut_trung_tam_theo_trong_so_vao.csv")
savecsv(pd.DataFrame({"gio": range(24), "so_mau_x_lan_goi": hour_cnt, "khac_biet_tuong_doi_so_voi_TB": dist,
                      "trong_so_max_hang_x_N": hour_ent}).round(5), "do_thi/thay_doi_theo_gio.csv")
peak_h = [h for h in PEAK_HOURS if valid_h[h]]; night_h = [h for h in NIGHT_HOURS if valid_h[h]]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
axes[0].plot(np.arange(24)[valid_h], dist[valid_h] * 100, color=C_FLOW, lw=2, marker="o", ms=4)
axes[0].set_xlabel("Giờ (bước đầu vào cuối)"); axes[0].set_ylabel("% khác biệt (chuẩn Frobenius)")
axes[0].set_title("Ma trận kề theo giờ khác TB cả ngày bao nhiêu"); axes[0].set_xticks(range(0, 24, 2))
axes[1].plot(np.arange(24)[valid_h], hour_ent[valid_h], color=C_TOD, lw=2, marker="o", ms=4)
axes[1].axhline(1, color="#333333", ls="--", lw=1, label="Đều tuyệt đối (1/N)")
axes[1].set_xlabel("Giờ (bước đầu vào cuối)"); axes[1].set_ylabel("Trọng số lớn nhất mỗi hàng (x N)")
axes[1].set_title("Độ tập trung của ma trận kề (cao = tập trung hơn)"); axes[1].legend(fontsize=8); axes[1].set_xticks(range(0, 24, 2))
if peak_h and night_h:
    Dp = (hour_mean[peak_h] * hour_cnt[peak_h, None, None]).sum(0) / hour_cnt[peak_h].sum()
    Dn = (hour_mean[night_h] * hour_cnt[night_h, None, None]).sum(0) / hour_cnt[night_h].sum()
    D = Dp - Dn
    lim = np.percentile(np.abs(D), 99.5)
    im = axes[2].imshow(D, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    axes[2].set_title("Cao điểm trừ ban đêm (đỏ: mạnh hơn lúc cao điểm)"); axes[2].grid(False)
    axes[2].set_xlabel("Nút đích"); axes[2].set_ylabel("Nút nguồn")
    fig.colorbar(im, ax=axes[2], fraction=0.046)
else:
    axes[2].set_visible(False)
savefig(fig, "do_thi/thay_doi_theo_gio.png")

# =====================================================================================
# đóng gói kết quả
# =====================================================================================
step("Bước 6/6: đóng gói kết quả")
zpath = XAI_OUT.rstrip("/\\") + "_results.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for dp, _, fs in os.walk(XAI_OUT):
        for f in fs:
            p = os.path.join(dp, f)
            z.write(p, os.path.relpath(p, os.path.dirname(XAI_OUT)))
n_png = len(glob.glob(f"{XAI_OUT}/**/*.png", recursive=True)); n_csv = len(glob.glob(f"{XAI_OUT}/**/*.csv", recursive=True))
print(f"Xong: {n_png} hình PNG, {n_csv} bảng CSV trong {XAI_OUT}")
print(f"Gói tải về: {zpath} ({os.path.getsize(zpath) / 1e6:.1f} MB)")

print(f"Tổng thời gian: {(time.time() - T_START) / 60:.1f} phút")
