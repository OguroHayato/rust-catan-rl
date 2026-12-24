"""学習した実験（experiments/<名前>）のチェックポイントを ONNX にする。

    python script/export_onnx.py experiments/gt_notrade_main
    python script/export_onnx.py experiments/xdim_notrade_fp16 --checkpoint latest_checkpoint.pth --out exports/xdim

出力（既定は exports/<実験名>/）：
- Xdim：main_model.onnx（入力 board・flat、出力 move・value・aux）と trade_model.onnx。論文の公開モデルと同じ形
- Xdim-B（--simple_ppo --trade_head two_stage）：main_model.onnx だけ（aux が2段目の交易のロジット 360。
  交易のモデルは学習していないので書き出さない。docs/trade_two_stage.md）
- GT：main_model.onnx（入力 tokens、出力 logits と win_probs か value。pycatan.train.gt_model.export_onnx）。
  GT-B（交易あり）は3つ目の出力 trade_logits も出す。GT＋Flat は交易も logits に並ぶ（733）
- export_info.json：元の実験、チェックポイント、学習の回数、git のコミット

モデルの設定は実験の args.json から読む（--model_type、--gt_size、--gt_value など）。書き出したあと、
同じ入力で PyTorch と onnxruntime の出力が一致するかを確かめる。

使い道：JSettlers の評価（script/run_parallel_experiment.py --model ... [--model_type gt]）と、
自己対戦の記録（script/record_selfplay.py --main_model ...）。
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import torch

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(exp_dir):
    with open(os.path.join(exp_dir, "args.json")) as f:
        config = json.load(f)
    config.setdefault("model_type", "xdim")
    return config


def build_models(config):
    """(方策のモデル, 交易のモデルか None)。学習のときと同じクラスを、args.json の設定で作る。
    --simple_ppo の学習では交易のモデル（TradeExpectorNet）を学習しないので None。"""
    if config["model_type"] == "gt":
        from pycatan.train.gt_model import CatanGTPolicy
        return CatanGTPolicy(config), None
    from pycatan.train import (CatanXDimModel, CatanXDimModel_OmitRPV, CatanXDimModel_SimplePPO,
                               CatanXDimModel_TwoStage, TradeExpectorNet, get_board_logits_mask)
    config["board_logits_mask"] = get_board_logits_mask(config["num_players"])
    config["trade_info_dim"] = 5 + (config["num_players"] - 1)  # train.py が実行時に足す値と同じ
    cls = {"CatanXDimModel_SimplePPO": CatanXDimModel_SimplePPO,
           "CatanXDimModel_TwoStage": CatanXDimModel_TwoStage,
           "CatanXDimModel_OmitRPV": CatanXDimModel_OmitRPV}.get(config.get("policy_model_class"), CatanXDimModel)
    return cls(config), (None if config.get("simple_ppo") else TradeExpectorNet(config))


def trades_in_play(config):
    """プレイヤー間の交易ありで学習したか"""
    return not config.get("trade_deactivated", False)


def sample_positions(config, n=64, seed=0):
    """実際の対局の途中の局面を n 個（ランダムな合法手で進める）。エンジンの行動の一覧の準備も兼ねる
    （Xdim の get_board_logits_mask は、先に環境を作っておかないと使えない）。
    交易ありで学習したモデルでは、交易ありの対局で交易の手も選び、申し込まれた局面も含める。"""
    import pycatan

    trades = trades_in_play(config)
    env = pycatan.MultiVecEnvState(16, players=config["num_players"], seed=seed, trade_activated=trades,
                                   obs_format="graph" if config["model_type"] == "gt" else "xdim")
    rng = np.random.default_rng(seed)
    boards, flats = [], []
    while sum(len(b) for b in boards) < n:
        for _ in range(7):
            masks = env.current_normal_legal_masks
            if trades:  # 平らな行動（通常の手 ＋ 交易）。番号は --simple_ppo と同じ
                masks = np.concatenate([masks[:, :-1], env.current_trade_legal_masks], axis=1)
            actions = np.array([rng.choice(np.flatnonzero(m)) for m in masks], dtype=np.uint16)
            env.step(actions)
            for i in range(16):
                if env.dones[i]:
                    env.start(i)
        boards.append(env.current_boards.copy())
        flats.append(env.current_flats.copy())
    for i in range(16):
        env.reset(i)
        env.get_history(i)
    env.close()
    return np.concatenate(boards)[:n], np.concatenate(flats)[:n]


def check_onnx(path, model, config, boards, flats):
    """実際の局面で、PyTorch と onnxruntime の出力が一致するか。最大の差を返す。
    方策のロジットと価値に加えて、2段の交易（Xdim-B・GT-B）では2段目の交易のロジットも比べる。"""
    import onnxruntime as ort

    two_stage = config.get("trade_head", "flat") == "two_stage"
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        if config["model_type"] == "gt":
            tokens = torch.from_numpy(boards.astype(np.float32))
            ref = [r for r in model.gt(tokens) if r is not None]
            out = sess.run(None, {"tokens": tokens.numpy()})
        else:
            board = torch.from_numpy(np.transpose(boards, (0, 3, 2, 1)).astype(np.float32))
            flat = torch.from_numpy(flats.astype(np.float32))
            ref = list(model(board, flat)[:3 if two_stage else 2])
            out = sess.run(None, {"board": board.numpy(), "flat": flat.numpy()})
    if two_stage:
        assert len(out) >= 3 and len(ref) == 3, "2段の交易のモデルなのに、交易のロジットが書き出されていない"
    return max(float(np.abs(np.asarray(o).reshape(r.shape) - r.numpy()).max()) for o, r in zip(out, ref))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exp_dir", help="実験のフォルダ（args.json と checkpoints/ があるところ）")
    ap.add_argument("--checkpoint", default="latest_checkpoint.pth", help="checkpoints/ の中のファイル名")
    ap.add_argument("--out", default=None, help="出力のフォルダ（既定は exports/<実験名>）")
    args = ap.parse_args()

    exp_dir = os.path.abspath(args.exp_dir)
    config = load_config(exp_dir)
    ckpt_path = os.path.join(exp_dir, "checkpoints", args.checkpoint)
    out_dir = args.out or os.path.join(REPO_DIR, "exports", os.path.basename(exp_dir.rstrip("/")))
    os.makedirs(out_dir, exist_ok=True)

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # 自分の学習で保存したファイル
    boards, flats = sample_positions(config)
    model, trade_model = build_models(config)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    main_path = os.path.join(out_dir, "main_model.onnx")
    if config["model_type"] == "gt":
        from pycatan.train.gt_model import export_onnx as export_gt
        export_gt(model.gt, main_path)
    else:
        from pycatan.train import export_onnx, export_onnx_trade
        export_onnx(model, config, "cpu", main_path, remove_aux_head=False)
        if trade_model is not None:
            trade_model.load_state_dict(checkpoint["trade_model_state"])
            trade_model.eval()
            export_onnx_trade(trade_model, config, "cpu", os.path.join(out_dir, "trade_model.onnx"))

    diff = check_onnx(main_path, model, config, boards, flats)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_DIR, capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = None
    info = {
        "exp_dir": exp_dir, "checkpoint": ckpt_path, "learner_steps": checkpoint.get("steps"),
        "model_type": config["model_type"], "gt_value": config.get("gt_value"), "precision": config.get("precision"),
        "trade_deactivated": config.get("trade_deactivated"), "simple_ppo": config.get("simple_ppo"),
        "trade_head": config.get("trade_head", "flat"), "onnx_max_abs_diff": diff, "git_commit": commit,
    }
    with open(os.path.join(out_dir, "export_info.json"), "w") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"{config['model_type']}（学習 {checkpoint.get('steps')} 回）→ {out_dir}  PyTorch との差 {diff:.2e}")
    if diff > 1e-3:
        sys.exit("ONNX の出力が PyTorch と一致しない")


if __name__ == "__main__":
    main()
