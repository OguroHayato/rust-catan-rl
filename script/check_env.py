"""環境の確認スクリプト（CLAUDE.md 2.6 の 3〜5）。

使い方:
    .venv/bin/python script/check_env.py all            # 3〜5 をすべて
    .venv/bin/python script/check_env.py games --games 100
    .venv/bin/python script/check_env.py vecenv
    .venv/bin/python script/check_env.py model

注意: Rust 側の行動の一覧（init_global_possible_actions）はプロセスごとに一度だけ、
最初に作った環境の人数で初期化される。そのため人数ごとに別のプロセスで確認する。
"""

import argparse
import json
import subprocess
import sys
import time

import numpy as np

PLAYER_COUNTS = (2, 3, 4)


def expected_shapes(p):
    """観測の形（py_catan_observation.rs の定義から）。"""
    action_dim = 19 * p + 72 + 54 * 2 + 2 + 20 + 3 + 15 + 5 + 70 + 2 + 1  # +1 は交易の提案
    return {
        "board": (21, 11, 13 + 2 * p),
        "flat": (29 + 10 * p,),
        "normal_mask": (action_dim,),
    }


# ---------------------------------------------------------------- 3. ランダム対局
def run_games(p, games, cap, seed):
    import pycatan

    rng = np.random.default_rng(seed)
    fmt = pycatan.PyObservationFormat()
    env = pycatan.MultiEnvironment.new(fmt, players=p, trade_activated=False)
    lengths, winners, truncated = [], [], 0
    over_1000 = 0
    t0 = time.time()
    obs = env.start()
    for _ in range(games):
        steps = 0
        while True:
            pid, board, flat, normal, trade, pos, done = obs
            if done:
                break
            if steps >= cap:
                break
            legal = np.flatnonzero(normal)
            assert len(legal) > 0, f"合法手がない (players={p}, step={steps})"
            a = int(rng.choice(legal))
            obs = env.play(pid, a)
            steps += 1
        if done:
            vps, winner = env.result()
            winners.append(int(winner))
            lengths.append(steps)
            if steps > 1000:
                over_1000 += 1
            env.export_history()  # 履歴のチャネルを空にする
            # 終局後は start で次の局の最初の観測を受け取る（train.py の Actor と同じ）。
            # ここで reset を送ると、送った信号が次の局に残り、Python と Rust の手がずれる
            obs = env.start()
        else:
            truncated += 1
            lengths.append(steps)
            obs = env.reset(pid)  # 打ち切り：手番のプレイヤーに reset を送る（Actor と同じ）
            env.export_history()
    env.close()
    return {
        "players": p,
        "games": games,
        "finished": games - truncated,
        "truncated_at_cap": truncated,
        "cap": cap,
        "over_1000_steps": over_1000,
        "steps_mean": float(np.mean(lengths)),
        "steps_max": int(np.max(lengths)),
        "winner_counts": np.bincount(winners, minlength=p).tolist(),
        "sec": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------- 4. MultiVecEnvironment
def run_vecenv(p, num_envs=4, steps=50, seed=0):
    from pycatan import MultiVecEnvState

    rng = np.random.default_rng(seed)
    envs = MultiVecEnvState(num_envs, players=p, trade_activated=False)
    exp = expected_shapes(p)
    shapes = {
        "board": envs.current_boards.shape[1:],
        "flat": envs.current_flats.shape[1:],
        "normal_mask": envs.current_normal_legal_masks.shape[1:],
    }
    for k in exp:
        assert tuple(shapes[k]) == exp[k], f"players={p} {k}: {shapes[k]} != {exp[k]}"
    dones = 0
    for _ in range(steps):
        actions = [int(rng.choice(np.flatnonzero(m))) for m in envs.current_normal_legal_masks]
        envs.step(actions)
        assert envs.player_ids.max() < p
        for i in range(num_envs):
            if envs.dones[i]:
                dones += 1
                envs.get_history(i)
                envs.result(i)
                envs.start(i)  # 終局後は start（Actor と同じ）
    envs.close()
    return {"players": p, "shapes": {k: list(v) for k, v in shapes.items()}, "steps": steps, "dones": dones}


# ---------------------------------------------------------------- 5. Xdim のモデル
def run_model(p):
    import torch
    import pycatan
    from pycatan.train.model import CatanXDimModel, CatanXDimModel_SimplePPO
    from pycatan.train.utils import get_board_logits_mask

    fmt = pycatan.PyObservationFormat()
    env = pycatan.SingleEnvironment.new(format=fmt, opponents=p - 1, trade_activated=True)
    _, board, flat, normal, trade, _, _ = env.start()
    env.close()
    config = {
        "num_players": p,
        "input_board_shape": board.shape,
        "input_scalar_dim": flat.shape[0],
        "action_dim": normal.shape[0],
        "trade_action_dim": trade.shape[0],
        "num_xdim_blocks": 8,  # train.py の既定
        "board_logits_mask": get_board_logits_mask(p),
    }
    out = {"players": p}
    for cls in (CatanXDimModel, CatanXDimModel_SimplePPO):
        model = cls(config).eval()
        b = torch.from_numpy(board[None]).float().permute(0, 3, 2, 1)  # (N,W,H,C)->(N,C,H,W)
        f = torch.from_numpy(flat[None]).float()
        with torch.no_grad():
            logits, value, trade_logits = model(b, f)
        assert logits.shape == (1, config["action_dim"]), logits.shape
        assert value.shape == (1,), value.shape
        assert torch.isfinite(logits).all() and torch.isfinite(value).all()
        out[cls.__name__] = {
            "logits": list(logits.shape),
            "value": list(value.shape),
            "trade_logits": None if trade_logits is None else list(trade_logits.shape),
            "params": sum(x.numel() for x in model.parameters()),
        }
    return out


# ---------------------------------------------------------------- 実行
def _child(kind, p, args):
    if kind == "games":
        return run_games(p, args.games, args.cap, args.seed)
    if kind == "vecenv":
        return run_vecenv(p)
    if kind == "model":
        return run_model(p)
    raise ValueError(kind)


def _spawn(kind, p, args):
    cmd = [sys.executable, __file__, "_child", "--kind", kind, "--players", str(p),
           "--games", str(args.games), "--cap", str(args.cap), "--seed", str(args.seed)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return {"players": p, "error": r.stderr.strip().splitlines()[-1] if r.stderr else "unknown", "stderr": r.stderr}
    lines = r.stdout.strip().splitlines()
    res = json.loads(lines[-1])
    # Rust 側は不正な手を受け取ると標準出力にエラーを書く（PythonPlayer::bad_action）。
    # 合法手のマスクから選んでいるので、1行でもあれば Python と Rust の同期がずれている
    res["bad_action_lines"] = len(lines) - 1
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["all", "games", "vecenv", "model", "_child"])
    ap.add_argument("--kind", default=None)
    ap.add_argument("--players", type=int, default=None)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--cap", type=int, default=5000, help="1局の打ち切りの手数（判断の回数）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.cmd == "_child":
        print(json.dumps(_child(args.kind, args.players, args)))
        return

    kinds = ["games", "vecenv", "model"] if args.cmd == "all" else [args.cmd]
    ok = True
    for kind in kinds:
        print(f"== {kind}")
        for p in PLAYER_COUNTS:
            res = _spawn(kind, p, args)
            if "error" not in res and res["bad_action_lines"] > 0:
                res["error"] = f"不正な手が {res['bad_action_lines']} 回（同期のずれ）"
                res["stderr"] = ""
            if "error" in res:
                ok = False
                print(f"  NG players={p}: {res['error']}")
                print(res["stderr"])
            else:
                print("  ok", json.dumps(res, ensure_ascii=False))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
