"""学習中の評価（Evaluator）の対戦相手を、再開時に戻す部分のテスト。

    .venv/bin/python -m pytest tests/test_evaluator_resume.py -v

以前は保存ファイルから相手を戻したときに版の番号が設定されず、再開後の最初の記録で
AttributeError になって評価が止まっていた（学習は続く）。
"""

import importlib.util
import os

import pytest
import torch

pytest.importorskip("pycatan")
pytest.importorskip("ray")

TRAIN_PY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "script", "train.py")


@pytest.fixture(scope="module")
def train():
    spec = importlib.util.spec_from_file_location("train_under_test", TRAIN_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # main は __name__ == "__main__" のときだけ動く
    return module


def _models():
    torch.manual_seed(0)
    return torch.nn.Linear(3, 2), torch.nn.Linear(2, 1)


def _weights(value):
    policy, trade = _models()
    for p in list(policy.parameters()) + list(trade.parameters()):
        torch.nn.init.constant_(p, value)
    return {"policy": policy.state_dict(), "trade": trade.state_dict()}


def _all_equal(model, value):
    return all(torch.all(p == value) for p in model.parameters())


def test_no_saved_opponent_uses_current_weights(train, tmp_path):
    policy, trade = _models()
    version = train.restore_eval_opponent(str(tmp_path / "evaluator_opponent.pth"), policy, trade,
                                          _weights(1.0), 7, "cpu")
    assert version == 7
    assert _all_equal(policy, 1.0) and _all_equal(trade, 1.0)


def test_saved_opponent_is_restored_with_a_version(train, tmp_path):
    path = tmp_path / "evaluator_opponent.pth"
    torch.save(_weights(2.0), path)  # Evaluator が保存するのと同じ形（policy と trade）
    policy, trade = _models()
    version = train.restore_eval_opponent(str(path), policy, trade, _weights(1.0), 7, "cpu")
    assert version == train.RESTORED_OPPONENT_VERSION
    assert isinstance(version, int)
    assert _all_equal(policy, 2.0) and _all_equal(trade, 2.0)


def test_unreadable_opponent_falls_back_to_current_weights(train, tmp_path):
    path = tmp_path / "evaluator_opponent.pth"
    path.write_bytes(b"broken")
    policy, trade = _models()
    version = train.restore_eval_opponent(str(path), policy, trade, _weights(1.0), 7, "cpu")
    assert version == 7
    assert _all_equal(policy, 1.0) and _all_equal(trade, 1.0)
