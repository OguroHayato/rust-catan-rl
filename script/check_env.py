"""環境の確認スクリプト（CLAUDE.md 2.6 の 3〜5）。

使い方:
    .venv/bin/python script/check_env.py all            # 3〜5 をすべて
    .venv/bin/python script/check_env.py games --games 100
    .venv/bin/python script/check_env.py vecenv
    .venv/bin/python script/check_env.py model
    .venv/bin/python script/check_env.py seed           # 種の再現性（2.5 のシード）
    .venv/bin/python script/check_env.py graph          # GT 用の観測（docs/graph_obs_design.md）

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
def run_vecenv(p, num_envs=4, min_games_per_env=2, truncate_at=300, max_steps=20000, seed=0):
    """各環境で終局→次の局（start）を min_games_per_env 回以上通し、
    途中の打ち切り（reset）も環境0で1回通す。Actor と同じ手順で呼ぶ。"""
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
    games = np.zeros(num_envs, dtype=int)
    truncations = 0
    winners = []
    steps = 0
    while games.min() < min_games_per_env:
        assert steps < max_steps, f"players={p}: {max_steps} ステップで終わらない（games={games.tolist()}）"
        actions = [int(rng.choice(np.flatnonzero(m))) for m in envs.current_normal_legal_masks]
        envs.step(actions)
        steps += 1
        assert envs.player_ids.max() < p
        for i in range(num_envs):
            if envs.dones[i]:
                envs.get_history(i)
                vps, winner = envs.result(i)
                assert len(vps) == p and 0 <= winner < p
                winners.append(int(winner))
                envs.start(i)  # 終局後は start（Actor と同じ）
                assert not envs.dones[i]
                games[i] += 1
            elif i == 0 and truncations == 0 and envs.current_step_counts[0] >= truncate_at:
                envs.reset(0)  # 打ち切り（Actor と同じ：手番のプレイヤーに reset）
                envs.get_history(0)
                assert not envs.dones[0]
                truncations += 1
    envs.close()
    return {"players": p, "shapes": {k: list(v) for k, v in shapes.items()}, "steps": steps,
            "games_per_env": games.tolist(), "truncations": truncations,
            "winner_counts": np.bincount(winners, minlength=p).tolist()}


# ---------------------------------------------------------------- GT 用の観測（graph）
def run_graph(p, num_envs=4, min_games_per_env=2, truncate_at=300, max_steps=20000, seed=0):
    """同じ種の xdim と graph の環境に同じ手を送り、終局→start・打ち切り→reset を通しても
    2つの環境がずれないこと（合法手・ベクトル・手番が一致）と、トークンの行列の形と中身を確かめる。
    値の1つ1つが Xdim の観測と一致することは Rust のテスト（graph_observation.rs）で確かめている。"""
    import pycatan
    from pycatan import MultiVecEnvState

    topo = pycatan.graph_topology()
    n_tok, n_feat = topo["n_tokens"], topo["n_features"]
    v0, e0, s0, g0 = topo["vertex_offset"], topo["edge_offset"], topo["seat_offset"], topo["global_offset"]
    sizes = {k: topo[k].shape[0] for k in ("tile_vertex", "vertex_edge", "vertex_vertex", "edge_edge")}
    assert sizes == {"tile_vertex": 114, "vertex_edge": 144, "vertex_vertex": 72, "edge_edge": 126}, sizes

    rng = np.random.default_rng(seed)
    gx = MultiVecEnvState(num_envs, players=p, trade_activated=False, seed=seed + 1)
    gg = MultiVecEnvState(num_envs, players=p, trade_activated=False, seed=seed + 1, obs_format="graph")
    assert gg.current_boards.shape[1:] == (n_tok, n_feat) and gg.current_boards.dtype == np.int8

    def same():
        assert (gx.current_normal_legal_masks == gg.current_normal_legal_masks).all(), "合法手がずれた"
        assert (gx.current_flats == gg.current_flats).all(), "ベクトルがずれた"
        assert (gx.player_ids == gg.player_ids).all() and (gx.dones == gg.dones).all()

    def check_tokens(i):
        t = gg.current_boards[i]
        seats = t[s0:s0 + 4]
        assert seats[:, 0].sum() == p and (seats[p:] == 0).all(), "席の有効の印"
        assert t[g0, 4] == p, "全体の行の人数"
        owners = np.concatenate([t[v0:e0, 0], t[e0:s0, 0]])
        assert owners.min() >= -1 and owners.max() < p, "持ち主の相対の席"

    same()
    games = np.zeros(num_envs, dtype=int)
    truncations = 0
    steps = 0
    max_owned = 0
    while games.min() < min_games_per_env:
        assert steps < max_steps, f"players={p}: {max_steps} ステップで終わらない"
        actions = [int(rng.choice(np.flatnonzero(m))) for m in gx.current_normal_legal_masks]
        gx.step(actions)
        gg.step(actions)
        steps += 1
        same()
        for i in range(num_envs):
            if gg.dones[i]:
                assert (gg.current_boards[i] == 0).all(), "終局した環境の行は0"
                gx.result(i), gg.result(i)
                gx.start(i)
                gg.start(i)
                games[i] += 1
            elif i == 0 and truncations == 0 and gg.current_step_counts[0] >= truncate_at:
                gx.reset(0)
                gg.reset(0)
                truncations += 1
            check_tokens(i)
            max_owned = max(max_owned, int((gg.current_boards[i, v0:e0, 0] >= 0).sum()))
        same()
    gx.close()
    gg.close()
    return {"players": p, "tokens": [n_tok, n_feat], "steps": steps, "games_per_env": games.tolist(),
            "truncations": truncations, "max_owned_vertices": max_owned}


# ---------------------------------------------------------------- 種の再現性
def run_seed(p, num_envs=3, steps=400):
    """同じ種なら盤面と対局の進み方が一致し、種が違う・指定なしなら別になる。"""
    from pycatan import MultiVecEnvState

    def play(seed):
        rng = np.random.default_rng(0)  # 行動の選び方は固定
        envs = MultiVecEnvState(num_envs, players=p, trade_activated=False, seed=seed)
        first = envs.current_boards.copy()
        flats = []
        for _ in range(steps):
            envs.step([int(rng.choice(np.flatnonzero(m))) for m in envs.current_normal_legal_masks])
            flats.append(envs.current_flats.copy())
            for i in range(num_envs):
                if envs.dones[i]:
                    envs.get_history(i); envs.result(i); envs.start(i)
        envs.close()
        return first, np.stack(flats)

    a, b, c, d = play(7), play(7), play(8), play(None)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]), "同じ種で一致しない"
    assert not np.array_equal(a[0][0], a[0][1]), "同じ VecEnv の環境どうしで盤面が同じ"
    assert not np.array_equal(a[0], c[0]), "種が違うのに盤面が同じ"
    assert not np.array_equal(a[0], d[0]), "種なしなのに盤面が同じ"
    return {"players": p, "same_seed_equal": True, "different_seed_differs": True, "steps": steps}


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

    # 開始直後だけでなく、対局の途中の観測もまとめて通す（初期配置・ダイス前・建設後など）
    rng = np.random.default_rng(0)
    menv = pycatan.MultiEnvironment.new(fmt, players=p, trade_activated=False)
    obs = menv.start()
    boards, flats, masks, step = [], [], [], 0
    while not obs[6]:
        if step % 50 == 0:
            boards.append(obs[1]); flats.append(obs[2]); masks.append(obs[3])
        obs = menv.play(obs[0], int(rng.choice(np.flatnonzero(obs[3]))))
        step += 1
    menv.result(); menv.export_history(); menv.close()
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
        # 対局の途中の観測（バッチ）
        bb = torch.from_numpy(np.stack(boards)).float().permute(0, 3, 2, 1)
        ff = torch.from_numpy(np.stack(flats)).float()
        mm = torch.from_numpy(np.stack(masks))
        with torch.no_grad():
            lg, vv, _ = model(bb, ff)
        n = len(boards)
        assert lg.shape == (n, config["action_dim"]) and vv.shape == (n,), (lg.shape, vv.shape)
        assert torch.isfinite(lg).all() and torch.isfinite(vv).all()
        assert (vv.abs() <= 1).all()  # tanh の範囲
        assert mm.shape == lg.shape and mm.any(dim=1).all()  # マスクと並びが同じ長さで、合法手が1つ以上
        probs = torch.softmax(lg.masked_fill(~mm, -float("inf")), dim=1)
        assert torch.isfinite(probs).all() and (probs[~mm] == 0).all()
        out[cls.__name__ + "_midgame"] = {"observations": n, "game_steps": step}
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
    if kind == "seed":
        return run_seed(p)
    if kind == "graph":
        return run_graph(p)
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
    ap.add_argument("cmd", choices=["all", "games", "vecenv", "model", "seed", "graph", "_child"])
    ap.add_argument("--kind", default=None)
    ap.add_argument("--players", type=int, default=None)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--cap", type=int, default=5000, help="1局の打ち切りの手数（判断の回数）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.cmd == "_child":
        print(json.dumps(_child(args.kind, args.players, args)))
        return

    kinds = ["games", "vecenv", "seed", "model", "graph"] if args.cmd == "all" else [args.cmd]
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
