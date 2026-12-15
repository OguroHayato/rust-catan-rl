"""自己対戦の記録（pycatan/selfplay.py、script/record_selfplay.py）のテスト。

記録の1手ごとの手と席が、棋譜（GameHistory）から作り直した局面の手と手番のプレイヤーに一致することを確かめる。
これが崩れると、記録から局面を作り直して分析できなくなる。
"""

import glob
from importlib import resources

import numpy as np
import pytest

pytest.importorskip("pycatan")
pytest.importorskip("onnxruntime")
from pycatan import selfplay  # noqa: E402

ROOT = resources.files("pycatan")


def run(tmp_path, trade, games=4, num_envs=2):
    agent = selfplay.Agent(str(ROOT / "main_model.onnx"), str(ROOT / "trade_model.onnx"), trade=trade)
    summary = selfplay.run_selfplay(agent, str(tmp_path), games=games, num_envs=num_envs, trade=trade,
                                    seed=5, shard_size=3, log=None)
    files = sorted(glob.glob(str(tmp_path / "records_*.msgpack.zst")))
    return summary, [g for f in files for g in selfplay.load_records(f)]


@pytest.mark.parametrize("trade", [False, True])
def test_records_match_replay(tmp_path, trade):
    summary, games = run(tmp_path, trade, games=2 if trade else 4)
    assert summary["games"] == len(games) and summary["shards"] == (1 if trade else 2)
    for g in games:
        steps = g["steps"]
        T = len(steps["action"])
        assert all(len(v) == T for v in steps.values())
        assert steps["top_actions"].shape == (T, selfplay.TOP_K)
        assert set(np.unique(steps["seat"]).tolist()) == {0, 1, 2, 3}
        for t in range(T):
            obs = selfplay.replay_step(g["history"], t)
            assert obs[3] == steps["seat"][t] and obs[4] == steps["action"][t], t
        with pytest.raises(BaseException):  # 棋譜の長さは記録の手数と同じ
            selfplay.replay_step(g["history"], T)
        if not g["truncated"]:
            assert g["winner"] == g["summary"]["winner"] == selfplay.replay_step(g["history"], 0)[5]
            assert g["vps"][g["winner"]] >= 10
        # 確率・エントロピーの値の範囲
        assert np.all(steps["chosen_prob"] > 0) and np.all(steps["chosen_prob"] <= 1.001)
        assert np.all(steps["entropy"] >= -1e-3)
        assert np.all(np.diff(steps["top_probs"].astype(np.float32), axis=1) <= 1e-3)  # 上位の順
    proposes = sum(int((g["steps"]["action"] >= 373).sum()) for g in games)
    if trade:
        assert proposes > 0  # 交易ありでは提案が出る
    else:
        assert proposes == 0


def test_meta_records_export_info(tmp_path):
    """meta.json に、ONNX の隣の export_info.json（どのチェックポイントから書き出したか）が入る。"""
    import json
    import shutil

    public = selfplay.Agent(str(ROOT / "main_model.onnx")).describe()
    assert public["main_model_export"] is None  # 公開モデルには export_info.json が無い

    model_dir = tmp_path / "exports" / "exp"
    model_dir.mkdir(parents=True)
    shutil.copy(str(ROOT / "main_model.onnx"), model_dir / "main_model.onnx")
    info = {"checkpoint": "/work/experiments/exp/checkpoints/latest_checkpoint.pth", "learner_steps": 160000,
            "git_commit": "abc"}
    (model_dir / "export_info.json").write_text(json.dumps(info))
    agent = selfplay.Agent(str(model_dir / "main_model.onnx"))
    selfplay.run_selfplay(agent, str(tmp_path / "out"), games=1, num_envs=1, seed=1, log=None)
    meta = json.loads((tmp_path / "out" / "meta.json").read_text())
    assert meta["agent"]["main_model_export"] == info


def test_records_first_started_games(tmp_path):
    """記録するのは始めた順で最初の games 局。games が環境の数より少なければ、最初の環境の局だけ。"""
    agent = selfplay.Agent(str(ROOT / "main_model.onnx"))
    summary = selfplay.run_selfplay(agent, str(tmp_path / "a"), games=2, num_envs=4, seed=3, log=None)
    games = [g for f in sorted(glob.glob(str(tmp_path / "a" / "records_*.msgpack.zst"))) for g in selfplay.load_records(f)]
    assert summary["games"] == len(games) == 2
    assert sorted(g["env"] for g in games) == [0, 1]

    # 環境より多いとき：ちょうど games 局。各環境で記録した局は、その環境で最初から続けて打った局
    summary = selfplay.run_selfplay(agent, str(tmp_path / "b"), games=7, num_envs=3, seed=3, log=None)
    games = [g for f in sorted(glob.glob(str(tmp_path / "b" / "records_*.msgpack.zst"))) for g in selfplay.load_records(f)]
    assert summary["games"] == len(games) == 7
    assert set(g["env"] for g in games) == {0, 1, 2}


def test_two_stage_records_trades_and_replies(tmp_path):
    """交易を2段で選ぶモデル（GT-B）の記録：交易の手が出て、提案の次の手は申し込まれた人の返事で、
    記録の手は棋譜と一致する"""
    import torch
    from pycatan.train import gt_model

    torch.manual_seed(0)
    model = gt_model.CatanGTModel({"num_players": 4, "gt_trade": True, "gt_value": "tanh"}).eval()
    path = str(tmp_path / "gt_b.onnx")
    gt_model.export_onnx(model, path)
    agent = selfplay.Agent(path, trade=True, two_stage=True, sample=True, seed=0)
    assert agent.describe()["two_stage"] is True
    selfplay.run_selfplay(agent, str(tmp_path / "out"), games=2, num_envs=2, trade=True, seed=4, log=None)
    games = selfplay.load_records(sorted(glob.glob(str(tmp_path / "out" / "records_*.msgpack.zst")))[0])
    actions = np.concatenate([g["steps"]["action"] for g in games])
    assert (actions >= 373).sum() > 0 and np.isin(actions, [371, 372]).sum() > 0
    for g in games:
        a = g["steps"]["action"]
        for t in np.flatnonzero(a[:-1] >= 373):
            assert a[t + 1] in (371, 372)
        for t in range(0, len(a), 97):
            assert selfplay.replay_step(g["history"], t)[4] == a[t]
    with pytest.raises(ValueError, match="trade=True"):
        selfplay.Agent(path, two_stage=True)
