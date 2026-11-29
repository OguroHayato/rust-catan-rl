"""Xdim と GT（base・large）の計算の速さと GPU のメモリを比べる（CLAUDE.md 段階6の下見）。

使い方（サーバーではコンテナの中で。make in のあと）:
    python script/bench_models.py --device cuda
    python script/bench_models.py --device cuda --precisions fp32,fp16   # 精度ごとに比べる
    python script/bench_models.py --device cpu --reps 2      # Mac での確認

学習の仕組みには入れず、モデルだけを動かす:
- 推論：勾配なしで --inference_batch 局面（既定 2048。推論サーバーの 16 actor × 128 環境に相当）
- 学習の1回：--train_batch 局面（既定 1024。learner の --batch_size の既定）の順伝播＋逆伝播＋Adam の1歩
入力は実際の対局の開始直後の観測を並べたもの（値の中身は速さにほとんど影響しない）。
精度は train.py と同じ Precision（autocast は CUDA のときだけ。fp16 では GradScaler も使う）。
"""

import argparse
import time

import numpy as np
import torch

import pycatan
from pycatan.train import CatanXDimModel, get_board_logits_mask
from pycatan.train.gt_model import CatanGTModel
from pycatan.train.precision import Precision


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def bench(name, model, inputs, device, inference_batch, train_batch, reps, precision="fp32"):
    model = model.to(device)
    prec = Precision(precision, device)
    result = {"model": name, "precision": precision, "params": sum(p.numel() for p in model.parameters())}

    model.eval()
    x = [i[:inference_batch].to(device) for i in inputs]
    with torch.no_grad(), prec.autocast():
        out = model(*x)
        result["finite"] = all(torch.isfinite(o.float()).all().item() for o in out[:2])
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for _ in range(reps):
            model(*x)
        sync(device)
    result["inference_ms"] = (time.perf_counter() - start) / reps * 1000
    if device.type == "cuda":
        result["inference_peak_mb"] = torch.cuda.max_memory_allocated(device) / 2**20

    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    scaler = prec.grad_scaler()
    x = [i[:train_batch].to(device) for i in inputs]

    def step():  # train.py の learner と同じ順：autocast の中で順伝播、scaler で逆伝播と更新
        with prec.autocast():
            logits, value, _ = model(*x)
            loss = logits.float().mean() + value.float().mean()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

    step()
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(reps):
        step()
    sync(device)
    result["train_step_ms"] = (time.perf_counter() - start) / reps * 1000
    if device.type == "cuda":
        result["train_peak_mb"] = torch.cuda.max_memory_allocated(device) / 2**20
    model.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--inference_batch", type=int, default=2048)
    ap.add_argument("--train_batch", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--players", type=int, default=4)
    ap.add_argument("--precisions", default="fp32",
                    help="カンマ区切り（fp32,fp16,bf16）。autocast は CUDA のときだけ効く。2080 Ti は bf16 非対応")
    args = ap.parse_args()
    device = torch.device(args.device)
    n = args.inference_batch
    torch.manual_seed(0)

    # Xdim：盤面は (N, W, H, C) の int8 を float にして (N, C, H, W) に並べ替える（train.py と同じ）
    env = pycatan.MultiVecEnvState(1, players=args.players)
    board = torch.from_numpy(env.current_boards.astype(np.float32)).permute(0, 3, 2, 1).repeat(n, 1, 1, 1)
    flat = torch.from_numpy(env.current_flats.astype(np.float32)).repeat(n, 1)
    # train.py の既定と同じ：CatanXDimModel、ブロック 8（--num_xdim_blocks）
    xdim_config = {"num_players": args.players, "action_dim": env.current_normal_legal_masks.shape[1],
                   "trade_action_dim": env.current_trade_legal_masks.shape[1],
                   "input_board_shape": env.current_boards.shape[1:], "input_scalar_dim": env.current_flats.shape[1],
                   "num_xdim_blocks": 8, "board_logits_mask": get_board_logits_mask(args.players)}
    env.close()
    genv = pycatan.MultiVecEnvState(1, players=args.players, obs_format="graph")
    tokens = torch.from_numpy(genv.current_boards.astype(np.float32)).repeat(n, 1, 1)
    genv.close()

    rows = []
    for precision in args.precisions.split(","):
        common = (device, args.inference_batch, args.train_batch, args.reps, precision)
        torch.manual_seed(0)
        rows.append(bench("Xdim", CatanXDimModel(xdim_config), [board, flat], *common))
        rows.append(bench("GT-base", CatanGTModel({"num_players": args.players}), [tokens], *common))
        rows.append(bench("GT-large", CatanGTModel({"num_players": args.players, "gt_size": "large"}), [tokens], *common))
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(f"device={name}  推論 {args.inference_batch}局面、学習の1回 {args.train_batch}局面、{args.reps}回の平均。倍率は最初の精度の Xdim に対して")
    base = rows[0]
    for r in rows:
        line = (f"{r['model']:9s} {r['precision']:4s} params {r['params']:>9,}  推論 {r['inference_ms']:8.1f} ms（{r['inference_ms'] / base['inference_ms']:4.1f}倍）"
                f"  学習 {r['train_step_ms']:8.1f} ms（{r['train_step_ms'] / base['train_step_ms']:4.1f}倍）")
        if "train_peak_mb" in r:
            line += f"  メモリ 推論 {r['inference_peak_mb']:6.0f} MB・学習 {r['train_peak_mb']:6.0f} MB"
        if not r["finite"]:
            line += "  ※出力に NaN/inf"
        print(line)


if __name__ == "__main__":
    main()
