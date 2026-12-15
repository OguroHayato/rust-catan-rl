"""自己対戦（Rust のエンジン）を回して、振る舞いの分析用に記録する。

使い方は script/record_selfplay.py。記録の形は docs/selfplay_records.md。

記録するもの（1局ごと）：
- 棋譜：エンジンが出す GameHistory（msgpack のバイト列）。盤面・サイコロ・全員の手が入っていて、
  pycatan.get_turn_observation(history, t) で t 手目の局面を作り直せる。局面の特徴（順位、点差、手札など）は
  保存せず、分析のときにここから計算する
- 結果：各席の勝利点、勝者の席（打ち切りは -1）
- 1手ごとのモデルの出力：手番の席、選んだ手、その確率、方策のエントロピー、上位5手とその確率、価値

席の番号は手番の順（0 が先手）で、get_turn_observation が返す手番のプレイヤーの番号と同じ。
環境（MultiVecEnvState）のプレイヤーの番号は手番の順と違うので、記録では手番の順に直して保存する。

モデルは ONNX（CPU の onnxruntime）で動かす。Xdim（論文の公開モデル、入力 board・flat）と
GT（入力 tokens、pycatan.train.gt_model.export_onnx）の両方を読める。手の選び方の既定は、論文の
JSettlers の評価（pycatan/jsettlers/agents.py）と同じく、確率が一番高い手（argmax）。
交易ありのときは、HTA と同じ一手読み（TradeDecisionHandler_onnx）で交易の中身を決める。
"""

import hashlib
import json
import os
import time

import msgpack
import numpy as np
import zstandard as zstd

from . import _pycatan
from .inference import OnnxInfer_TradeExpector
from .utils import MultiVecEnvState, TradeDecisionHandler_onnx

TOP_K = 5
RECORD_VERSION = 1


# ---------------------------------------------------------------- モデル
class OnnxPolicy:
    """ONNX の方策のモデル。入力の名前で Xdim（board・flat）か GT（tokens）かを見分ける。

    __call__(boards, flats) -> (logits [N, A], value [N], trade_logits [N, R] または None)
    boards は環境が返すままの形（Xdim は (N, 幅, 高さ, チャンネル)、GT は (N, 150, 33)）。
    """

    def __init__(self, path, threads=None):
        import onnxruntime as ort

        self.path = path
        opts = ort.SessionOptions()
        if threads:  # プロセスを並べるときは、1プロセスのスレッド数を絞る（CPU の取り合いを避ける）
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
        names = [i.name for i in self.session.get_inputs()]
        self.graph = names == ["tokens"]
        if not self.graph and names != ["board", "flat"]:
            raise ValueError(f"{path}: 入力が tokens でも board・flat でもない: {names}")

    def __call__(self, boards, flats):
        if self.graph:
            out = self.session.run(None, {"tokens": boards.astype(np.float32)})
            logits, value = out[:2]
            # GT の価値は、各席の勝率 [N, n]（席0 が自分）か、Xdim と同じ形の値 [N, 1]。
            # 交易あり（GT-B）なら3つ目が2段目の交易のロジット
            return logits, value[:, 0], (out[2] if len(out) > 2 else None)
        out = self.infer_naive(np.transpose(boards, (0, 3, 2, 1)), flats)
        return out[0], out[1].reshape(-1), (out[2] if len(out) > 2 else None)

    def infer_naive(self, board, flat):
        """TradeDecisionHandler_onnx が呼ぶ形（board は (N, チャンネル, 高さ, 幅)）。"""
        return self.session.run(None, {"board": board.astype(np.float32), "flat": flat.astype(np.float32)})


class Agent:
    """バッチで手を選ぶ。act は (手 [N], 記録する出力の dict) を返す。

    - trade=False：交易の提案はせず、提案を受けても必ず断る（jsettlers/agents.py の NoTradeAgent と同じ）
    - trade=True：HTA と同じ一手読みで交易する（Xdim のモデルと交易のモデルが要る）
    - two_stage=True（trade=True と一緒に）：交易を PPO の手として2段で選ぶモデル（Xdim-B・GT-B）。
      学習と同じ合成（two_stage.py）で平らな行動（373 ＋ 360）の確率を作り、そこから選ぶ。交易のモデルは要らない
    - sample=False：確率が一番高い手（論文の評価と同じ）。True なら確率どおりに選ぶ
    """

    def __init__(self, main_model, trade_model=None, trade=False, sample=False, num_players=4, seed=None, threads=None,
                 two_stage=False):
        self.policy = OnnxPolicy(main_model, threads=threads)
        self.trade = trade
        self.two_stage = two_stage
        self.sample = sample
        self.rng = np.random.default_rng(seed)
        self.num_players = num_players
        self.action_dim = None  # 最初の act で、合法手のマスクの長さから決める
        if two_stage:
            if not trade:
                raise ValueError("two_stage=True は trade=True と一緒に使う（交易ありの卓）")
            if len(self.policy.session.get_outputs()) < 3:
                raise ValueError(f"{main_model} に2段目の交易の出力がない（交易なしのモデル？）")
            trade_model = None
        elif trade:
            if self.policy.graph:
                raise ValueError("GT のモデルは交易の頭を持たないので、trade=True にはできない")
            if trade_model is None:
                raise ValueError("trade=True には交易のモデル（trade_model）が要る")
            self.trade_model = OnnxInfer_TradeExpector(trade_model, "cpu")
        self.trade_model_path = trade_model if trade else None

    @property
    def graph(self):
        return self.policy.graph

    def describe(self):
        return {
            "main_model": os.path.abspath(self.policy.path),
            "main_model_sha256": file_sha256(self.policy.path),
            "main_model_export": read_export_info(self.policy.path),
            "trade_model": os.path.abspath(self.trade_model_path) if self.trade_model_path else None,
            "trade_model_sha256": file_sha256(self.trade_model_path) if self.trade_model_path else None,
            "graph": self.graph,
            "trade": self.trade,
            "two_stage": self.two_stage,
            "sample": self.sample,
        }

    def act(self, boards, flats, normal_masks, trade_masks):
        if self.action_dim is None:
            self.action_dim = normal_masks.shape[1]
            propose, accept = self.action_dim - 1, self.action_dim - 3  # 提案は最後、承諾はその2つ前
            self.propose, self.accept = propose, accept
            if self.trade:
                self.handler = TradeDecisionHandler_onnx({
                    "action_dim": self.action_dim,
                    "num_players": self.num_players,
                    "trade_info_dim": 5 + (self.num_players - 1),
                    "trade_pruning_k": 50,  # jsettlers/agents.py の対戦時と同じ
                })
        logits, value, trade_logits = self.policy(boards, flats)
        if self.two_stage:
            # 平らな行動（0〜372 通常の手、373 以上が交易）の確率。手の番号は環境に渡すものと同じ
            from pycatan.train.two_stage import two_stage_log_probs_np
            legal = np.concatenate([normal_masks[:, :-1], trade_masks], axis=1).astype(bool)
            probs = np.where(legal, np.exp(two_stage_log_probs_np(logits, trade_logits, legal).astype(np.float64)), 0.0)
            probs /= probs.sum(axis=1, keepdims=True)
        else:
            logits = logits.astype(np.float64)
            legal = normal_masks.astype(bool).copy()
            if not self.trade:
                legal[:, self.propose] = False
                legal[:, self.accept] = False
            masked = np.where(legal, logits, -np.inf)
            masked -= masked.max(axis=1, keepdims=True)
            probs = np.exp(masked)
            probs /= probs.sum(axis=1, keepdims=True)

        if self.sample:
            cum = probs.cumsum(axis=1)
            u = self.rng.random((probs.shape[0], 1)) * cum[:, -1:]
            actions = (cum < u).sum(axis=1)
        else:
            actions = probs.argmax(axis=1)
        chosen = actions.copy()  # 方策が選んだ手（一手読みの交易なら「提案する」）
        if self.trade and not self.two_stage:
            board_t = np.transpose(boards, (0, 3, 2, 1))
            actions, _ = self.handler.execute_lookahead(
                policy_model=self.policy, trade_model=self.trade_model,
                board_batch=board_t, flat_batch=flats, original_actions=actions,
                v_curr=value, trade_masks=trade_masks, trade_logits=trade_logits,
            )

        n = probs.shape[0]
        k = min(TOP_K, probs.shape[1])
        top = np.argsort(-probs, axis=1)[:, :k]
        with np.errstate(divide="ignore", invalid="ignore"):
            entropy = -np.where(probs > 0, probs * np.log(probs), 0.0).sum(axis=1)
        info = {
            "chosen_prob": probs[np.arange(n), chosen],
            "entropy": entropy,
            "value": value.astype(np.float64),
            "top_actions": top,
            "top_probs": np.take_along_axis(probs, top, axis=1),
            "num_legal": legal.sum(axis=1),
        }
        return actions.astype(np.int64), info


# ---------------------------------------------------------------- 記録の保存・読み込み
def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_export_info(model_path):
    """ONNX の隣の export_info.json（script/export_onnx.py が書く：元の実験、チェックポイント、学習の回数、
    書き出したときの git のコミットなど）。論文の公開モデルのように無いときは None。"""
    path = os.path.join(os.path.dirname(os.path.abspath(model_path)), "export_info.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _pack_array(a):
    a = np.ascontiguousarray(a)
    return {"dtype": a.dtype.str, "shape": list(a.shape), "data": a.tobytes()}


def _unpack_array(d):
    return np.frombuffer(d["data"], dtype=np.dtype(d["dtype"])).reshape(d["shape"])


# 1手ごとの記録の列と型
STEP_COLUMNS = {
    "seat": np.uint8,          # 手番の席（手番の順、0 が先手。get_turn_observation の手番のプレイヤーと同じ）
    "action": np.uint16,       # 環境に渡した手（交易の提案は action_dim-1 + 交易の番号）
    "chosen_prob": np.float16,  # 方策が選んだ手の確率（交易は「提案する」の確率）
    "entropy": np.float16,     # 合法手の上での方策のエントロピー
    "value": np.float16,       # 価値（Xdim は tanh の値、GT は自分の席の勝率か tanh の値）
    "num_legal": np.uint16,    # 合法手の数（交易なしのモデルは、提案と承諾を除いた数）
    "top_actions": np.uint16,  # 確率の上位5手 [T, 5]
    "top_probs": np.float16,   # その確率 [T, 5]
}


def save_shard(path, games):
    packed = msgpack.packb(games, use_bin_type=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(zstd.ZstdCompressor(level=3).compress(packed))
    os.replace(tmp, path)


def load_records(path):
    """1つの記録ファイル（records_*.msgpack.zst）を読み、局の dict のリストを返す。
    各局の steps は {列名: np.ndarray}。history は get_turn_observation に渡せるバイト列。"""
    with open(path, "rb") as f:
        raw = zstd.ZstdDecompressor().decompress(f.read())
    games = msgpack.unpackb(raw, raw=False)
    for g in games:
        g["steps"] = {k: _unpack_array(v) for k, v in g["steps"].items()}
    return games


# ---------------------------------------------------------------- 対局を回す
def run_selfplay(agent, out_dir, games, num_envs=32, num_players=4, trade=False, seed=0,
                 max_steps=3000, shard_size=1000, meta=None, log=print):
    """同じモデルで全席を打たせる自己対戦を games 局回し、out_dir に shard_size 局ずつ保存する。

    打ち切り（max_steps 手。学習中の評価と同じ 3000）になった局も、winner=-1 として残す。

    記録するのは「始めた順で最初の games 局」。games 局を始めたら新しい局は記録の対象にせず、
    始めた局がすべて終わるまで回す。「終わった順で最初の games 局」で止めると、その時点で途中の局
    （長い局が多い）が抜けて、短い局に偏るため（2026-12-15 に修正）。
    """
    os.makedirs(out_dir, exist_ok=True)
    obs_format = "graph" if agent.graph else "xdim"
    envs = MultiVecEnvState(num_envs=num_envs, players=num_players, trade_activated=trade,
                            trade_limit=1, seed=seed, obs_format=obs_format)
    meta = dict(meta or {})
    meta.update({
        "record_version": RECORD_VERSION, "agent": agent.describe(), "num_players": num_players,
        "trade_activated": trade, "seed": seed, "num_envs": num_envs, "max_steps": max_steps,
        "games_requested": games, "step_columns": list(STEP_COLUMNS),
        "selection": "first_started",  # 始めた順で最初の games 局（短い局に偏らない）
    })
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    columns = ["player"] + [k for k in STEP_COLUMNS if k != "seat"]
    buffers = [{k: [] for k in columns} for _ in range(num_envs)]
    shard, shard_index, finished = [], 0, 0
    # recording[i]：環境 i で今打っている局を記録するか。始めた局の数が games に達したら、
    # それ以降に始まる局は記録しない（その環境は他の環境が終わるまで空回りする）
    recording = [i < games for i in range(num_envs)]
    started = sum(recording)
    counts = {"games": 0, "truncated": 0, "steps": 0}
    next_log = max(1, games // 20)
    start = time.time()

    def flush():
        nonlocal shard, shard_index
        if shard:
            save_shard(os.path.join(out_dir, f"records_{shard_index:05d}.msgpack.zst"), shard)
            shard, shard_index = [], shard_index + 1

    def finish(i, history, vps, winner, truncated):
        nonlocal finished
        buf = buffers[i]
        # 環境のプレイヤーの番号 → 席（手番の順）。最初の配置は手番の順に打つので、初めて打った順が席の順
        players = np.asarray(buf.pop("player"), dtype=np.int64)
        order = list(dict.fromkeys(players.tolist()))
        seat_of = np.full(num_players, -1, dtype=np.int64)
        seat_of[order] = np.arange(len(order))
        buf["seat"] = seat_of[players]
        steps = {k: _pack_array(np.asarray(buf[k], dtype=STEP_COLUMNS[k])) for k in STEP_COLUMNS}
        vps_by_seat = [0] * num_players
        for player, seat in enumerate(seat_of):
            if seat >= 0:
                vps_by_seat[seat] = int(vps[player])
        (history_bytes, summary) = history
        shard.append({
            "game_id": finished, "env": i, "history": bytes(history_bytes), "summary": dict(summary),
            "vps": vps_by_seat, "winner": int(seat_of[winner]) if winner >= 0 else -1,
            "agent_of_seat": [0] * num_players,  # 自己対戦なので全席が同じモデル（meta.json の agent）
            "truncated": bool(truncated), "steps": steps,
        })
        finished += 1
        counts["games"] += 1
        counts["truncated"] += int(truncated)
        counts["steps"] += len(buf["action"])
        if len(shard) >= shard_size:
            flush()

    def next_game(i):
        """環境 i の局が終わったあと、次に始まる局を記録するか決める。"""
        nonlocal started
        buffers[i] = {k: [] for k in columns}
        recording[i] = started < games
        started += int(recording[i])

    try:
        while any(recording):
            actions, info = agent.act(envs.current_boards, envs.current_flats,
                                      envs.current_normal_legal_masks, envs.current_trade_legal_masks)
            for i in range(num_envs):
                if not recording[i]:
                    continue
                buf = buffers[i]
                buf["player"].append(envs.player_ids[i])
                buf["action"].append(actions[i])
                for k in ("chosen_prob", "entropy", "value", "num_legal"):
                    buf[k].append(info[k][i])
                buf["top_actions"].append(info["top_actions"][i])
                buf["top_probs"].append(info["top_probs"][i])
            envs.step(actions.astype(np.uint16))
            for i in range(num_envs):
                if envs.dones[i]:
                    history, _ = envs.get_history(i)
                    vps, winner = envs.result(i)
                    if recording[i]:
                        finish(i, history, vps, winner, truncated=False)
                    next_game(i)
                    envs.start(i)
                elif envs.current_step_counts[i] >= max_steps:
                    envs.reset(i)
                    history, _ = envs.get_history(i)
                    if recording[i]:
                        finish(i, history, [0] * num_players, -1, truncated=True)
                    next_game(i)
            if log and counts["games"] >= next_log:
                next_log += max(1, games // 20)
                el = time.time() - start
                log(f"[selfplay] {counts['games']}/{games} 局（打ち切り {counts['truncated']}）、"
                    f"{counts['steps'] / el:.0f} 手/秒、{counts['games'] / el * 3600:.0f} 局/時")
        flush()
    finally:
        # 途中の局はエンジンのスレッドを止めてから捨てる（学習中の評価と同じ手順）
        for i in range(num_envs):
            try:
                envs.reset(i)
                envs.get_history(i)
            except Exception:
                pass
        envs.close()

    elapsed = time.time() - start
    summary = {**counts, "elapsed_sec": elapsed, "shards": shard_index}
    meta["result"] = summary
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return summary


def replay_step(history_bytes, t):
    """記録の t 手目の局面を作り直す（Xdim の観測の形）。
    (board, flat, legal_mask, acting_player, selected_action, winner, turn_index, action_type, action_detail)"""
    return _pycatan.get_turn_observation(history_bytes, t)
