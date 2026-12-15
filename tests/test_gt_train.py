"""GT を学習の仕組み（script/train.py）につなぐ部分のテスト（CLAUDE.md 段階5）。

    .venv/bin/python -m pytest tests/test_gt_train.py -v

学習全体が回るかは、試運転で確かめる：
    .venv/bin/python script/train.py --smoke --trade_deactivated --model_type gt
"""

import importlib.util
import os

import numpy as np
import pytest
import torch

pytest.importorskip("pycatan")
pytest.importorskip("ray")
gt_model = pytest.importorskip("pycatan.train.gt_model")

TRAIN_PY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "script", "train.py")


@pytest.fixture(scope="module")
def train():
    spec = importlib.util.spec_from_file_location("train_under_test", TRAIN_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # main は __name__ == "__main__" のときだけ動く
    return module


def test_policy_wrapper_matches_train_interface():
    """train.py は model(boards, flats) -> (logits, value [B,1], trade_logits) で呼ぶ。
    GT の包みは、価値として自分の席（席0）の勝率を返し、交易のロジットは None。"""
    torch.manual_seed(0)
    model = gt_model.CatanGTPolicy({"num_players": 4}).eval()
    tokens = torch.zeros(3, gt_model.N_TOKENS, gt_model.N_FEATURES)
    tokens[:, gt_model.S0:gt_model.S0 + 4, 0] = 1  # 有効な席
    with torch.no_grad():
        logits, value, trade = model(tokens, torch.zeros(3, 69))
        _, win_probs, _ = model.gt(tokens)
    assert logits.shape == (3, 374)
    assert value.shape == (3, 1)
    assert trade is None
    assert torch.allclose(value[:, 0], win_probs[:, 0])
    assert torch.allclose(value, torch.full_like(value, 0.25), atol=1e-5)  # 初期値 1/n


def test_resolve_policy_model(train):
    assert train.resolve_policy_model("CatanGTPolicy") is gt_model.CatanGTPolicy
    assert train.resolve_policy_model("CatanXDimModel") is train.CatanXDimModel
    assert train.resolve_policy_model("unknown") is train.CatanXDimModel  # 従来どおりの既定


def test_boards_to_model_input(train):
    xdim = np.zeros((2, 21, 11, 17), dtype=np.int8)  # (N, 幅, 高さ, チャンネル)
    graph = np.zeros((2, 150, 33), dtype=np.int8)
    assert train.boards_to_model_input(xdim, "cpu", {}).shape == (2, 17, 11, 21)  # (N, チャンネル, 高さ, 幅)
    assert train.boards_to_model_input(xdim, "cpu", {"obs_format": "xdim"}).dtype == torch.float32
    out = train.boards_to_model_input(graph, "cpu", {"obs_format": "graph"})
    assert out.shape == (2, 150, 33) and out.dtype == torch.float32
    assert train.boards_to_model_input(graph, "cpu", {"obs_format": "graph"}, dtype=None).dtype == torch.int8


BASE = {"num_players": 4, "vp_reward": 0.02, "draw_reward": -1 / 3}
VP_DIFF = np.array([2.0, -1.0, 0.5, -1.5])


def test_xdim_reward_unchanged(train):
    """Xdim の経路の報酬は今までと同じ（勝者 +0.75、他 -0.25、＋0.02×勝利点の差。打ち切り -1/3）。"""
    r = train.episode_reward(BASE, winner=0, vp_diff=VP_DIFF)
    expected = np.array([0.75, -0.25, -0.25, -0.25]) + 0.02 * VP_DIFF
    assert np.allclose(r, expected) and r.dtype == np.float32
    assert np.allclose(train.episode_reward(BASE), [-1 / 3] * 4)
    # model_type を明示しても同じ
    assert np.allclose(train.episode_reward({**BASE, "model_type": "xdim", "gt_reward": "win"}, winner=0, vp_diff=VP_DIFF), expected)


def test_gt_reward_xdim_mode(train):
    """GT の既定（gt_reward=xdim）：4人戦で勝者 1、他 0（＋勝利点の差）、打ち切り -1/12（docs/graph_obs_design.md 5-3）。"""
    cfg = {**BASE, "model_type": "gt"}
    r = train.episode_reward(cfg, winner=2, vp_diff=VP_DIFF)
    assert np.allclose(r, np.array([0, 0, 1, 0]) + 0.02 * VP_DIFF)
    assert np.allclose(train.episode_reward(cfg), [-1 / 12] * 4)
    # 勝者と他の差（アドバンテージに効く部分）は Xdim と同じ
    rx = train.episode_reward(BASE, winner=2, vp_diff=VP_DIFF)
    assert np.allclose(r - rx, 0.25)


def test_gt_reward_win_mode(train):
    cfg = {**BASE, "model_type": "gt", "gt_reward": "win"}
    assert np.allclose(train.episode_reward(cfg, winner=1, vp_diff=VP_DIFF), [0, 1, 0, 0])
    assert np.allclose(train.episode_reward(cfg), [0, 0, 0, 0])


def test_gt_reward_with_tanh_value(train):
    """--gt_value tanh（価値を Xdim と同じ形にする）では、報酬も Xdim とまったく同じ（ずらさない）。"""
    cfg = {**BASE, "model_type": "gt", "gt_value": "tanh"}
    assert np.allclose(train.episode_reward(cfg, winner=2, vp_diff=VP_DIFF), train.episode_reward(BASE, winner=2, vp_diff=VP_DIFF))
    assert np.allclose(train.episode_reward(cfg), [-1 / 3] * 4)


def test_value_target_clipped_only_for_winprob(train):
    """価値の目標を 0〜1 に収めるのは、GT の価値が勝率（シグモイド）のときだけ。Xdim と tanh は従来どおり。"""
    assert train.value_target_clipped({"model_type": "gt"})  # 既定は winprob
    assert train.value_target_clipped({"model_type": "gt", "gt_value": "winprob"})
    assert not train.value_target_clipped({"model_type": "gt", "gt_value": "tanh"})
    assert not train.value_target_clipped({"model_type": "xdim"})
    assert not train.value_target_clipped({})
    # 既定の報酬では、勝者の目標は 1 を、平均より点の低い敗者は 0 を、はみ出しうる（だから収める）
    cfg = {"model_type": "gt", "num_players": 4, "vp_reward": 0.02, "draw_reward": -1 / 3}
    r = train.episode_reward(cfg, winner=0, vp_diff=np.array([3.0, -1.0, -1.0, -1.0]))
    assert r[0] > 1 and r[1] < 0


def test_existing_checkpoints(train, tmp_path):
    assert train.existing_checkpoints(str(tmp_path / "none")) == []
    (tmp_path / "exp" / "checkpoints").mkdir(parents=True)
    assert train.existing_checkpoints(str(tmp_path / "exp")) == []
    (tmp_path / "exp" / "checkpoints" / "latest_checkpoint.pth").write_bytes(b"x")
    (tmp_path / "exp" / "checkpoints" / "notes.txt").write_text("x")
    assert train.existing_checkpoints(str(tmp_path / "exp")) == ["latest_checkpoint.pth"]


def test_new_run_refuses_existing_checkpoints(tmp_path):
    """--resume_dir なしで、学習済みの実験と同じ名前で始めようとすると、何も書き換えずに止まる"""
    import subprocess
    import sys

    exp = tmp_path / "done_run"
    (exp / "checkpoints").mkdir(parents=True)
    (exp / "checkpoints" / "latest_checkpoint.pth").write_bytes(b"keep")
    (exp / "args.json").write_text("{}")
    r = subprocess.run([sys.executable, TRAIN_PY, "--smoke", "--trade_deactivated",
                        "--experiment_root", str(tmp_path), "--experiment_name", "done_run"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 2, r.stderr[-2000:]
    assert "--resume_dir" in r.stderr and "latest_checkpoint.pth" in r.stderr
    assert (exp / "args.json").read_text() == "{}"
    assert (exp / "checkpoints" / "latest_checkpoint.pth").read_bytes() == b"keep"
