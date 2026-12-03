"""GT を JSettlers の評価で動かす部分のテスト（pycatan/jsettlers/agents.py の GTNoTradeAgent、
PyTricellState.to_observation(graph=True)）。実際の SmartBot との対局は、試運転で確かめる：

    python script/run_parallel_experiment.py --workers 1 --games 1 --cpu --model exports/<実験名>/main_model.onnx --model_type gt --id gtcheck
"""

import numpy as np
import pytest
import torch

pycatan = pytest.importorskip("pycatan")
pytest.importorskip("onnxruntime")
gt_model = pytest.importorskip("pycatan.train.gt_model")
from pycatan.jsettlers.agents import GTNoTradeAgent  # noqa: E402


def test_jsettlers_state_gives_tokens():
    state = pycatan.PyTricellState.new(players=4)
    state.set_player_id(0)
    board, flat, normal, trade = state.to_observation()
    assert board.shape == (21, 11, 21)  # 今までどおり（Xdim）
    tokens, flat_g, normal_g, trade_g = state.to_observation(graph=True)
    assert tokens.shape == (gt_model.N_TOKENS, gt_model.N_FEATURES) and tokens.dtype == np.int8
    np.testing.assert_array_equal(normal, normal_g)
    np.testing.assert_array_equal(flat, flat_g)
    assert (tokens[gt_model.S0:gt_model.S0 + 4, 0] == 1).all()  # 4席とも有効
    assert normal.shape == (374,)


@pytest.mark.parametrize("value", ["winprob", "tanh"])
def test_gt_agent_picks_legal_non_trade_action(tmp_path, value):
    torch.manual_seed(0)
    model = gt_model.CatanGTModel({"num_players": 4, "gt_value": value})
    with torch.no_grad():  # 交易の承諾・提案のロジットを一番大きくしても、選ばないことを確かめる
        model.other_head[-1].bias[-3] = 100.0
        model.other_head[-1].bias[-1] = 100.0
    path = str(tmp_path / "gt.onnx")
    gt_model.export_onnx(model, path)
    agent = GTNoTradeAgent({"main_model": path, "action_dim": 374}, "cpu")
    assert agent.graph

    env = pycatan.MultiVecEnvState(4, players=4, obs_format="graph", seed=1)
    rng = np.random.default_rng(0)
    for _ in range(60):
        for i in range(4):
            mask = env.current_normal_legal_masks[i].copy()
            mask[371] = mask[373] = True  # 承諾・提案が合法でも選ばない
            a = agent.act(env.current_boards[i], env.current_flats[i], mask)
            assert mask[a] and a not in (371, 373)
        env.step(np.array([rng.choice(np.flatnonzero(m)) for m in env.current_normal_legal_masks], dtype=np.uint16))
        for i in range(4):
            if env.dones[i]:
                env.start(i)
    for i in range(4):
        env.reset(i)
        env.get_history(i)
    env.close()


def test_gt_agent_rejects_xdim_model():
    from importlib import resources
    with pytest.raises(ValueError):
        GTNoTradeAgent({"main_model": str(resources.files("pycatan") / "main_model.onnx"), "action_dim": 374}, "cpu")
