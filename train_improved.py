import argparse
import copy
import gc
import json
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import util
from ranger21 import Ranger

# Cấu hình theo đúng train.py gốc của tác giả
DATASETS = {
    "PEMS03": dict(num_nodes=358, granularity=288, channels=32),
    "PEMS04": dict(num_nodes=307, granularity=288, channels=48),
    "PEMS07": dict(num_nodes=883, granularity=288, channels=128),
    "PEMS08": dict(num_nodes=170, granularity=288, channels=48),
    "bike_drop": dict(num_nodes=250, granularity=48, channels=32),
    "bike_pick": dict(num_nodes=250, granularity=48, channels=32),
    "taxi_drop": dict(num_nodes=266, granularity=48, channels=96),
    "taxi_pick": dict(num_nodes=266, granularity=48, channels=96),
}

PRESETS = {
    "baseline": dict(model="original", node_emb=0, fix_memory3=0, shuffle=0,
                     sched="none", ema=0, loss="mae"),
    "improved": dict(model="improved", node_emb=1, fix_memory3=1, shuffle=1,
                     sched="flatcos", ema=1, loss="mae"),
    # Cấu hình cuối cùng, chọn theo val MAE sau 3 đợt thí nghiệm trên PEMS08:
    # bỏ node embedding (gây overfitting) và flatcos (không có ích khi đã có EMA).
    "final": dict(model="improved", node_emb=0, fix_memory3=1, shuffle=1,
                  sched="none", ema=1, loss="mae"),
}
TOGGLES = list(PRESETS["baseline"].keys())


def get_args():
    p = argparse.ArgumentParser(description="STIDGCN training (improved)")
    p.add_argument("--data", type=str, default="PEMS08", choices=sorted(DATASETS))
    p.add_argument("--data_dir", type=str, default="data",
                   help="thư mục chứa các thư mục dataset (vd: data/PEMS08/train.npz)")
    p.add_argument("--preset", type=str, default="improved", choices=sorted(PRESETS))

    # Các cờ cải tiến (None = lấy theo preset)
    p.add_argument("--model", type=str, default=None, choices=["original", "improved"])
    p.add_argument("--node_emb", type=int, default=None, choices=[0, 1],
                   help="nhúng định danh nút ở đầu vào")
    p.add_argument("--fix_memory3", type=int, default=None, choices=[0, 1],
                   help="IDGCN3 dùng memory3 thay vì dùng nhầm memory2")
    p.add_argument("--shuffle", type=int, default=None, choices=[0, 1],
                   help="xáo trộn lại tập train ở mỗi epoch")
    p.add_argument("--sched", type=str, default=None, choices=["none", "flatcos", "cosine"],
                   help="lịch learning rate")
    p.add_argument("--ema", type=int, default=None, choices=[0, 1],
                   help="dùng trung bình động (EMA) của trọng số để đánh giá")
    p.add_argument("--loss", type=str, default=None, choices=["mae", "huber"])

    # Siêu tham số
    p.add_argument("--channels", type=int, default=None, help="mặc định theo tác giả")
    p.add_argument("--input_dim", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--learning_rate", type=float, default=0.001)
    p.add_argument("--weight_decay", type=float, default=0.0001)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=5.0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--es_patience", type=int, default=100,
                   help="dừng sớm nếu val MAE không giảm sau ngần này epoch")
    p.add_argument("--flat_frac", type=float, default=0.5,
                   help="flatcos: tỉ lệ số epoch giữ LR cố định trước khi giảm theo cosine")
    p.add_argument("--min_lr_ratio", type=float, default=0.01,
                   help="LR cuối cùng = learning_rate * min_lr_ratio")
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--huber_delta", type=float, default=1.0)

    # Hệ thống
    p.add_argument("--seed", type=int, default=6666)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--deterministic", type=int, default=1, choices=[0, 1])
    p.add_argument("--out_dir", type=str, default="runs")
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--resume", type=str, default=None,
                   help="'auto' = tiếp tục từ <run_dir>/last.pt nếu có, hoặc đường dẫn tới last.pt")
    p.add_argument("--print_every", type=int, default=50)
    p.add_argument("--max_batches", type=int, default=0,
                   help="chỉ dùng để chạy thử nhanh: giới hạn số batch mỗi epoch (0 = không giới hạn)")
    p.add_argument("--micro_batch", type=int, default=0,
                   help="chia mỗi batch thành các micro-batch rồi tích luỹ gradient (0 = không chia). "
                        "Batch hiệu dụng vẫn = --batch_size, gradient tương đương. Tự giảm khi hết bộ nhớ GPU.")
    p.add_argument("--estimate", type=int, default=0,
                   help="chỉ đo tốc độ trên N batch rồi in ước lượng thời gian cho --epochs, không huấn luyện thật")
    p.add_argument("--time_budget_h", type=float, default=0,
                   help="tự tạm dừng (lưu last.pt) trước khi vượt quá số giờ này; chạy tiếp bằng --resume")
    args = p.parse_args()

    for k, v in PRESETS[args.preset].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.model == "original" and (args.node_emb or args.fix_memory3):
        p.error("--node_emb/--fix_memory3 chỉ dùng được với --model improved")

    cfg = DATASETS[args.data]
    args.num_nodes = cfg["num_nodes"]
    args.granularity = cfg["granularity"]
    if args.channels is None:
        args.channels = cfg["channels"]

    if args.run_name is None:
        diffs = [f"{k}{getattr(args, k)}" for k in TOGGLES
                 if getattr(args, k) != PRESETS[args.preset][k]]
        args.run_name = "_".join([args.data, args.preset] + diffs + [f"e{args.epochs}", f"s{args.seed}"])
    return args


def seed_it(seed, deterministic=True):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.enabled = True


def build_model(args, device):
    if args.model == "original":
        try:
            from model import STIDGCN
        except ImportError:
            sys.exit("Không tìm thấy model.py gốc của tác giả - hãy đặt train_improved.py "
                     "cùng thư mục với code gốc.")
        model = STIDGCN(device, args.input_dim, args.num_nodes, args.channels,
                        args.granularity, args.dropout)
    else:
        from model_improved import STIDGCN
        model = STIDGCN(device, args.input_dim, args.num_nodes, args.channels,
                        args.granularity, args.dropout,
                        use_node_emb=bool(args.node_emb), fix_memory3=bool(args.fix_memory3))
    return model.to(device)


class ModelEMA:
    """Trung bình động luỹ thừa của trọng số (dùng cho đánh giá/lưu checkpoint)."""

    def __init__(self, model, decay):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))  # khởi động nhanh
        for e, m in zip(self.module.parameters(), model.parameters()):
            e.mul_(d).add_(m.detach(), alpha=1 - d)
        for e, m in zip(self.module.buffers(), model.buffers()):
            e.copy_(m)

    def state_dict(self):
        return {"module": self.module.state_dict(), "updates": self.updates}

    def load_state_dict(self, sd):
        self.module.load_state_dict(sd["module"])
        self.updates = sd["updates"]


def lr_factor(epoch, args):
    """Hệ số nhân LR cho epoch (0-based)."""
    E, r = args.epochs, args.min_lr_ratio
    if args.sched == "none":
        return 1.0
    if args.sched == "cosine":
        t = (epoch + 1) / E
    else:  # flatcos: giữ phẳng rồi giảm cosine (lịch khuyến nghị đi kèm Ranger)
        flat = int(round(args.flat_frac * E))
        if epoch < flat:
            return 1.0
        t = (epoch - flat + 1) / max(1, E - flat)
    return r + (1 - r) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


OOM_ERRORS = tuple(e for e in (getattr(torch, "OutOfMemoryError", None),
                                getattr(torch.cuda, "OutOfMemoryError", None)) if e is not None)


def load_dataset_f32(dataset_dir, batch_size):
    """Giống hệt util.load_dataset của tác giả (cùng scaler, cùng thứ tự xáo trộn, cùng padding),
    nhưng lưu dữ liệu ở float32 và không giữ bản sao thừa -> tốn khoảng 1/4 RAM (cần cho PEMS07).
    Kết quả số học không đổi vì code gốc vốn ép mỗi batch sang float32 trước khi đưa vào mô hình."""
    arrays, scaler = {}, None
    for cat in ["train", "val", "test"]:
        with np.load(os.path.join(dataset_dir, cat + ".npz")) as d:
            x, y = d["x"], d["y"]
        if scaler is None:  # tính trên tập train, ở độ chính xác gốc (float64) như util.load_dataset
            scaler = util.StandardScaler(mean=x[..., 0].mean(), std=x[..., 0].std())
        x[..., 0] = scaler.transform(x[..., 0])
        arrays["x_" + cat] = x.astype(np.float32)
        arrays["y_" + cat] = y.astype(np.float32)
        del x, y
    print("Perform shuffle on the dataset")  # cùng 2 lần gọi torch.randperm như util.load_dataset
    for cat in ["train", "val"]:
        perm = torch.randperm(arrays["x_" + cat].shape[0]).numpy()
        arrays["x_" + cat] = arrays["x_" + cat][perm]
        arrays["y_" + cat] = arrays["y_" + cat][perm]
    out = {"scaler": scaler}
    for cat in ["train", "val", "test"]:
        out["n_" + cat] = arrays["x_" + cat].shape[0]
        out[cat + "_loader"] = util.DataLoader(arrays.pop("x_" + cat), arrays.pop("y_" + cat), batch_size)
    return out


def _micro_step(model, scaler, xb, yb, count, args):
    out = model(xb).transpose(1, 3)  # (b, 1, N, T)
    pred = scaler.inverse_transform(out)
    real = yb.unsqueeze(1)
    mask = real > 0.0
    if args.loss == "mae":
        loss = (pred[mask] - real[mask]).abs().sum() / count
    else:
        loss = F.huber_loss(pred[mask], real[mask], delta=args.huber_delta, reduction="sum") / count
    loss.backward()
    return loss.item()


def train_step(model, optimizer, scaler, x, y, args, state):
    """Tính gradient cho cả batch. Nếu state['micro'] < batch thì chia thành các micro-batch và
    cộng dồn gradient. Loss = tổng sai số tuyệt đối / tổng số điểm hợp lệ của CẢ batch, nên
    gradient tương đương chính xác với masked MAE trên cả batch như code gốc."""
    count = (y > 0).sum().clamp_min(1)
    while True:
        try:
            optimizer.zero_grad(set_to_none=True)
            total, m = 0.0, state["micro"]
            for i in range(0, x.shape[0], m):
                total += _micro_step(model, scaler, x[i:i + m], y[i:i + m], count, args)
            return total
        except OOM_ERRORS:
            if state["micro"] <= 1:
                raise
        optimizer.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        state["micro"] = max(1, state["micro"] // 2)
        print(f"!! Hết bộ nhớ GPU -> micro-batch = {state['micro']} "
              f"(batch hiệu dụng vẫn = {x.shape[0]}, gradient không đổi)", flush=True)


def to_device(x, y, device):
    x = torch.from_numpy(x).float().to(device, non_blocking=True).transpose(1, 3)  # (B, D, N, T)
    y = torch.from_numpy(y).float().to(device, non_blocking=True).transpose(1, 3)[:, 0]  # (B, N, T)
    return x, y


@torch.no_grad()
def predict(model, loader, scaler, device, state, max_batches=0):
    """Trả về (pred, real) ở thang đo gốc, shape (S, N, T), trên CPU."""
    model.eval()
    preds, reals = [], []
    for it, (x, y) in enumerate(loader.get_iterator()):
        if max_batches and it >= max_batches:
            break
        x, y = to_device(x, y, device)
        while True:
            try:
                c = state["eval_chunk"]
                out = torch.cat([model(x[i:i + c]) for i in range(0, x.shape[0], c)])
                break
            except OOM_ERRORS:
                if state["eval_chunk"] <= 1:
                    raise
            gc.collect()
            torch.cuda.empty_cache()
            state["eval_chunk"] = max(1, state["eval_chunk"] // 2)
            print(f"!! Hết bộ nhớ GPU khi đánh giá -> chia batch đánh giá = {state['eval_chunk']}", flush=True)
        out = out.transpose(1, 3)[:, 0]  # (B, N, T)
        preds.append(scaler.inverse_transform(out).cpu())
        reals.append(y.cpu())
    return torch.cat(preds), torch.cat(reals)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def gpu_peak_gb(device):
    return torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0


def horizon_metrics(pred, real):
    """Giống train.py gốc: tính metric cho từng bước dự báo rồi lấy trung bình."""
    rows = []
    for h in range(pred.shape[-1]):
        mae, mape, rmse, wmape = util.metric(pred[..., h], real[..., h])
        rows.append(dict(horizon=h + 1, mae=mae, rmse=rmse, mape=mape, wmape=wmape))
    avg = {k: float(np.mean([r[k] for r in rows])) for k in ["mae", "rmse", "mape", "wmape"]}
    return rows, avg


def torch_load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # PyTorch cũ không có weights_only
        return torch.load(path, map_location=device)


def run_estimate(model, optimizer, ema, scaler, data, device, args, state, run_dir):
    """Đo thời gian thật trên vài batch rồi ước lượng tổng thời gian cho args.epochs epoch."""
    n, warm = args.estimate, 2
    model.train()
    times = []
    for k, (x, y) in enumerate(data["train_loader"].get_iterator()):
        if k >= warm + n:
            break
        sync(device)
        t = time.time()
        x, y = to_device(x, y, device)
        train_step(model, optimizer, scaler, x, y, args, state)
        if args.clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()
        if ema is not None:
            ema.update(model)
        sync(device)
        if k >= warm:
            times.append(time.time() - t)
    t_tr = float(np.mean(times))
    em = ema.module if ema is not None else model
    predict(em, data["val_loader"], scaler, device, state, max_batches=1)  # khởi động
    sync(device)
    t = time.time()
    predict(em, data["val_loader"], scaler, device, state, max_batches=n)
    sync(device)
    t_va = (time.time() - t) / min(n, data["val_loader"].num_batch)
    it_tr, it_va, it_te = (data[c + "_loader"].num_batch for c in ["train", "val", "test"])
    epoch_s = it_tr * t_tr + it_va * t_va
    total_h = (args.epochs * epoch_s + it_te * t_va) / 3600
    est = dict(run_name=args.run_name, data=args.data, preset=args.preset, epochs=args.epochs,
               sec_per_iter_train=round(t_tr, 3), sec_per_iter_val=round(t_va, 3),
               iters_train=it_tr, iters_val=it_va, epoch_min=round(epoch_s / 60, 2),
               total_hours=round(total_h, 2), micro_batch=state["micro"],
               gpu_peak_gb=round(gpu_peak_gb(device), 2))
    print(f"ƯỚC LƯỢNG {args.data}/{args.preset}: {t_tr:.2f} s/batch train, {t_va:.2f} s/batch val, "
          f"{epoch_s / 60:.1f} phút/epoch -> {args.epochs} epoch ≈ {total_h:.1f} giờ "
          f"(micro-batch {state['micro']}, GPU peak {est['gpu_peak_gb']} GB)")
    print("ESTIMATE_JSON " + json.dumps(est))
    with open(os.path.join(run_dir, "estimate.json"), "w", encoding="utf-8") as f:
        json.dump(est, f, indent=2)


def main():
    t_start = time.time()
    args = get_args()
    seed_it(args.seed, args.deterministic)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("!! Không có GPU, chuyển sang CPU (sẽ rất chậm).")
        args.device = "cpu"
    device = torch.device(args.device)

    run_dir = os.path.join(args.out_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    print("Run dir:", run_dir)
    print(json.dumps(vars(args), indent=2, ensure_ascii=False))

    data_path = os.path.join(args.data_dir, args.data)
    if not os.path.exists(os.path.join(data_path, "train.npz")):
        sys.exit(f"Không thấy {data_path}/train.npz - kiểm tra lại --data_dir")
    dataloader = load_dataset_f32(data_path, args.batch_size)
    scaler = dataloader["scaler"]
    train_loader = dataloader["train_loader"]
    n_test = dataloader["n_test"]
    print(f"Dữ liệu: train {dataloader['n_train']} | val {dataloader['n_val']} | test {n_test} mẫu "
          f"({train_loader.num_batch} batch/epoch)")

    model = build_model(args, device)
    n_params = sum(p.nelement() for p in model.parameters())
    print(f"Model: {args.model} | số tham số: {n_params:,}")

    optimizer = Ranger(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    ema = ModelEMA(model, args.ema_decay) if args.ema else None
    eval_model = lambda: ema.module if ema is not None else model
    micro = args.micro_batch if 0 < args.micro_batch < args.batch_size else args.batch_size
    state = {"micro": micro, "eval_chunk": args.batch_size}

    if args.estimate:
        run_estimate(model, optimizer, ema, scaler, dataloader, device, args, state, run_dir)
        return

    start_epoch, best_val, best_epoch, wait = 0, float("inf"), 0, 0
    history = []

    # ---- tiếp tục huấn luyện (resume) ----
    resume_path = None
    if args.resume == "auto":
        cand = os.path.join(run_dir, "last.pt")
        resume_path = cand if os.path.exists(cand) else None
    elif args.resume:
        resume_path = args.resume
    if resume_path:
        ck = torch_load(resume_path, device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if ema is not None and ck.get("ema") is not None:
            ema.load_state_dict(ck["ema"])
        start_epoch, best_val, best_epoch, wait = ck["epoch"], ck["best_val"], ck["best_epoch"], ck["wait"]
        history = ck["history"]
        np.random.set_state(ck["np_rng"])
        torch.set_rng_state(ck["torch_rng"].cpu())
        best_src = os.path.join(os.path.dirname(resume_path), "best.pt")
        if os.path.abspath(best_src) != os.path.abspath(os.path.join(run_dir, "best.pt")) and os.path.exists(best_src):
            torch.save(torch_load(best_src, device), os.path.join(run_dir, "best.pt"))
        print(f"Resume từ {resume_path}: đã xong {start_epoch} epoch, best val MAE {best_val:.4f}")

    print("start training...", flush=True)
    session_epoch_times = []
    for epoch in range(start_epoch, args.epochs):
        # Tự tạm dừng nếu epoch kế tiếp (+ đánh giá test) có thể vượt quá thời gian cho phép
        if args.time_budget_h and session_epoch_times:
            avg_ep = float(np.mean(session_epoch_times[-3:]))
            remaining = args.time_budget_h * 3600 - (time.time() - t_start)
            if remaining < 1.15 * avg_ep + history[-1]["val_time"] * 1.5:
                with open(os.path.join(run_dir, "PARTIAL.json"), "w", encoding="utf-8") as f:
                    json.dump(dict(run_name=args.run_name, epochs_done=epoch, epochs=args.epochs,
                                   best_val=best_val, best_epoch=best_epoch), f, indent=2)
                print(f"TẠM DỪNG: đã xong {epoch}/{args.epochs} epoch, sắp hết thời gian cho phép "
                      f"({args.time_budget_h} giờ). Chạy tiếp ở phiên sau bằng --resume <đường dẫn last.pt>.",
                      flush=True)
                return
        lr = args.learning_rate * lr_factor(epoch, args)
        for g in optimizer.param_groups:
            g["lr"] = lr
        if args.shuffle:
            train_loader.shuffle()

        model.train()
        t1 = time.time()
        losses = []
        for it, (x, y) in enumerate(train_loader.get_iterator()):
            if args.max_batches and it >= args.max_batches:
                break
            x, y = to_device(x, y, device)
            loss = train_step(model, optimizer, scaler, x, y, args, state)
            if args.clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()
            if ema is not None:
                ema.update(model)
            losses.append(loss)
            if it % args.print_every == 0:
                print(f"  iter {it:03d} | train loss {losses[-1]:.4f}", flush=True)
        train_time = time.time() - t1

        t2 = time.time()
        vp, vr = predict(eval_model(), dataloader["val_loader"], scaler, device, state, args.max_batches)
        v_mae, v_mape, v_rmse, v_wmape = util.metric(vp, vr)
        val_time = time.time() - t2

        improved = v_mae < best_val
        if improved:
            best_val, best_epoch, wait = v_mae, epoch + 1, 0
            torch.save(eval_model().state_dict(), os.path.join(run_dir, "best.pt"))
        else:
            wait += 1

        history.append(dict(epoch=epoch + 1, lr=lr, train_loss=float(np.mean(losses)),
                            val_mae=v_mae, val_rmse=v_rmse, val_mape=v_mape,
                            train_time=train_time, val_time=val_time))
        print(f"Epoch {epoch + 1:03d} | lr {lr:.2e} | train {np.mean(losses):.4f} | "
              f"val MAE {v_mae:.4f} RMSE {v_rmse:.4f} MAPE {v_mape * 100:.2f}% | "
              f"{train_time:.1f}s + {val_time:.1f}s" + ("  *best*" if improved else ""), flush=True)
        if not session_epoch_times and device.type == "cuda":
            print(f"  GPU peak memory: {gpu_peak_gb(device):.1f} GB | micro-batch {state['micro']}", flush=True)
        session_epoch_times.append(train_time + val_time)

        pd.DataFrame(history).to_csv(os.path.join(run_dir, "history.csv"), index=False)
        torch.save(dict(epoch=epoch + 1, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        ema=ema.state_dict() if ema is not None else None,
                        best_val=best_val, best_epoch=best_epoch, wait=wait, history=history,
                        np_rng=np.random.get_state(), torch_rng=torch.get_rng_state()),
                   os.path.join(run_dir, "last.pt"))

        if wait >= args.es_patience:
            print(f"Early stopping: val MAE không giảm trong {args.es_patience} epoch.")
            break

    # ---- đánh giá trên tập test với checkpoint tốt nhất (theo validation) ----
    final_model = eval_model()
    final_model.load_state_dict(torch_load(os.path.join(run_dir, "best.pt"), device))
    tp, tr = predict(final_model, dataloader["test_loader"], scaler, device, state, args.max_batches)
    tp, tr = tp[:n_test], tr[:n_test]
    rows, avg = horizon_metrics(tp, tr)

    print(f"\nBest epoch (theo val): {best_epoch} | best val MAE: {best_val:.4f}")
    for r in rows:
        print(f"Horizon {r['horizon']:2d}: MAE {r['mae']:.4f} | RMSE {r['rmse']:.4f} | "
              f"MAPE {r['mape'] * 100:.2f}% | WMAPE {r['wmape'] * 100:.2f}%")
    print(f"TEST trung bình 12 bước: MAE {avg['mae']:.4f} | RMSE {avg['rmse']:.4f} | "
          f"MAPE {avg['mape'] * 100:.2f}% | WMAPE {avg['wmape'] * 100:.2f}%")

    times = [h["train_time"] for h in history]
    result = dict(run_name=args.run_name, data=args.data, preset=args.preset,
                  **{k: getattr(args, k) for k in TOGGLES},
                  seed=args.seed, epochs_run=len(history), epochs=args.epochs,
                  best_epoch=best_epoch, best_val_mae=best_val, params=n_params,
                  sec_per_epoch=float(np.mean(times)) if times else None,
                  test_mae=avg["mae"], test_rmse=avg["rmse"], test_mape=avg["mape"],
                  test_wmape=avg["wmape"], micro_batch=state["micro"], test_horizons=rows,
                  args=vars(args))
    with open(os.path.join(run_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    pd.DataFrame(rows).to_csv(os.path.join(run_dir, "test_horizons.csv"), index=False)
    print("Đã lưu kết quả vào", run_dir)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"Tổng thời gian: {time.time() - t0:.1f}s")
