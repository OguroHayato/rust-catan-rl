"""交易を2段で選ぶモデル（Xdim-B・GT-B）を JSettlers の評価で動かす部分のテスト
（pycatan/jsettlers/agents.py の TwoStageTradeAgent、PyTricellState の申し込まれた局面）。

実際の SmartBot との対局は、試運転で確かめる：
    python script/run_parallel_experiment.py --workers 1 --games 1 --cpu --trade --two_stage \\
        --model exports/<実験名>/main_model.onnx [--model_type gt] --id tradecheck
"""

import numpy as np
import pytest
import torch

pycatan = pytest.importorskip("pycatan")
pytest.importorskip("onnxruntime")
gt_model = pytest.importorskip("pycatan.train.gt_model")
from pycatan.jsettlers.agents import FlatTradeAgent, TwoStageTradeAgent  # noqa: E402
from pycatan.train.two_stage import two_stage_log_probs  # noqa: E402

G0 = gt_model.G0


def test_offer_from_smartbot_reaches_observation():
    """JSettlers で申し込まれたとき（jsettlers_bot の 1041）、GT のトークンと Xdim のベクトルの両方に申し込みが入り、
    返事（受ける・断る）だけが合法になる"""
    s = pycatan.PyTricellState.new(players=4)
    s.set_player_id(1)
    s.update_phase(20)
    # 席3の人が、鉱石1を渡すので土1がほしいと、席1（自分）に申し込む（資源の並びは JSettlers の 土・鉱石・羊・麦・木）
    s.set_trade_offer(3, [0, 1, 0, 0, 0], [1, 0, 0, 0, 0])
    tokens, flat, normal, trade = s.to_observation(graph=True)
    _, flat_x, normal_x, _ = s.to_observation()
    np.testing.assert_array_equal(normal, normal_x)
    np.testing.assert_array_equal(flat, flat_x)
    # Rust の資源の並び（煉瓦＝土、木、鉱石、麦、羊）で、土 −1・鉱石 +1
    np.testing.assert_array_equal(tokens[G0, 5:10], [-1, 0, 1, 0, 0])
    np.testing.assert_array_equal(tokens[G0, 10:13], [0, 1, 0])  # 申し込んだ人は自分の2人後（相対の席2）
    assert set(np.flatnonzero(normal)) <= {371, 372} and normal[372]
    assert not trade.any()


def xdim_b_onnx(tmp_path):
    from test_two_stage import xdim_b_config
    from pycatan.train.model import CatanXDimModel_TwoStage
    from pycatan.train.inference import export_onnx

    config, _, _ = xdim_b_config()
    torch.manual_seed(0)
    model = CatanXDimModel_TwoStage(config).eval()
    path = str(tmp_path / "xdim_b.onnx")
    export_onnx(model, config, "cpu", path)
    return model, path


def gt_b_onnx(tmp_path):
    torch.manual_seed(0)
    model = gt_model.CatanGTModel({"num_players": 4, "gt_trade": True, "gt_value": "tanh"}).eval()
    path = str(tmp_path / "gt_b.onnx")
    gt_model.export_onnx(model, path)
    return model, path


@pytest.mark.parametrize("model_type", ["xdim", "gt"])
def test_agent_matches_training_policy_and_picks_legal(tmp_path, model_type):
    """エージェントの平らな行動の確率が、学習（PyTorch ＋ two_stage_log_probs）と一致し、選ぶ手は合法"""
    model, path = (gt_b_onnx if model_type == "gt" else xdim_b_onnx)(tmp_path)
    agent = TwoStageTradeAgent({"main_model": path}, "cpu", model_type=model_type)
    assert agent.graph == (model_type == "gt") and (agent.num_main, agent.num_trade) == (374, 360)

    env = pycatan.MultiVecEnvState(4, players=4, trade_activated=True, obs_format="graph" if agent.graph else "xdim", seed=3)
    rng = np.random.default_rng(0)
    chosen = set()
    for _ in range(80):
        for i in range(4):
            board, flat = env.current_boards[i], env.current_flats[i]
            normal, trade = env.current_normal_legal_masks[i], env.current_trade_legal_masks[i]
            lp = agent.flat_log_probs(board, flat, normal, trade)
            with torch.no_grad():
                if agent.graph:
                    main, _, tr = model(torch.from_numpy(board[None].astype(np.float32)))
                else:
                    b = torch.from_numpy(np.transpose(board[None], (0, 3, 2, 1)).astype(np.float32))
                    main, _, tr = model(b, torch.from_numpy(flat[None].astype(np.float32)))
            mask = torch.from_numpy(np.concatenate([normal[:-1], trade]).astype(bool))[None]
            ref = two_stage_log_probs(main, tr, mask).numpy()
            legal = mask.numpy()
            np.testing.assert_allclose(lp[legal], ref[legal], atol=1e-4)
            a = agent.act(board, flat, normal, trade)
            assert legal[0, a]
            chosen.add(a)
        masks = np.concatenate([env.current_normal_legal_masks[:, :-1], env.current_trade_legal_masks], axis=1)
        env.step(np.array([rng.choice(np.flatnonzero(m)) for m in masks], dtype=np.uint16))
        for i in range(4):
            if env.dones[i]:
                env.start(i)
    for i in range(4):
        env.reset(i)
        env.get_history(i)
    env.close()
    assert len(chosen) > 3


def test_agent_rejects_model_without_trade_head(tmp_path):
    torch.manual_seed(0)
    model = gt_model.CatanGTModel({"num_players": 4}).eval()  # 交易なしの GT
    path = str(tmp_path / "gt.onnx")
    gt_model.export_onnx(model, path)
    with pytest.raises(ValueError, match="交易の出力がない"):
        TwoStageTradeAgent({"main_model": path}, "cpu", model_type="gt")
    with pytest.raises(ValueError, match="合わない"):
        TwoStageTradeAgent({"main_model": path}, "cpu", model_type="xdim")


def test_flat_agent_matches_training_policy(tmp_path):
    """GT＋Flat のエージェントの確率が、学習の方策（733 通りの1つの softmax）と一致し、選ぶ手は合法"""
    torch.manual_seed(0)
    model = gt_model.CatanGTModel({"num_players": 4, "gt_trade": True, "gt_value": "tanh", "trade_head": "flat"}).eval()
    path = str(tmp_path / "gt_flat.onnx")
    gt_model.export_onnx(model, path)
    config = {"main_model": path, "action_dim": 374, "trade_action_dim": 360}
    agent = FlatTradeAgent(config, "cpu", model_type="gt")
    assert [o.name for o in agent.session.get_outputs()] == ["logits", "value"]

    env = pycatan.MultiVecEnvState(4, players=4, trade_activated=True, obs_format="graph", seed=3)
    rng = np.random.default_rng(0)
    chosen, trades = set(), 0
    for _ in range(80):
        for i in range(4):
            board, flat = env.current_boards[i], env.current_flats[i]
            normal, trade = env.current_normal_legal_masks[i], env.current_trade_legal_masks[i]
            lp = agent.flat_log_probs(board, flat, normal, trade)
            legal = np.concatenate([normal[:-1], trade]).astype(bool)[None]
            with torch.no_grad():
                logits = model(torch.from_numpy(board[None].astype(np.float32)))[0]
            ref = torch.log_softmax(logits.masked_fill(~torch.from_numpy(legal), -1e9), dim=-1).numpy()
            np.testing.assert_allclose(lp[legal], ref[legal], atol=1e-4)
            a = agent.act(board, flat, normal, trade)
            assert legal[0, a] and a == int(np.where(legal, ref, -np.inf).argmax())
            chosen.add(a)
            trades += bool(trade.any())
        masks = np.concatenate([env.current_normal_legal_masks[:, :-1], env.current_trade_legal_masks], axis=1)
        env.step(np.array([rng.choice(np.flatnonzero(m)) for m in masks], dtype=np.uint16))
        for i in range(4):
            if env.dones[i]:
                env.start(i)
    for i in range(4):
        env.reset(i)
        env.get_history(i)
    env.close()
    assert len(chosen) > 3 and trades > 5

    # 取り違えたら止まる：Flat のモデルを2段用に、GT-B のモデルを Flat 用に読ませる
    with pytest.raises(ValueError, match="2段目の交易の出力がない"):
        TwoStageTradeAgent(config, "cpu", model_type="gt")
    _, path_b = gt_b_onnx(tmp_path)
    with pytest.raises(ValueError, match="平らに並べたモデルではない"):
        FlatTradeAgent({**config, "main_model": path_b}, "cpu", model_type="gt")


@pytest.mark.parametrize("me", [0, 1, 2, 3])
def test_trade_action_targets_relative_seat_in_jsettlers(me):
    """平らな番号 373+j の交易は、JSettlers で「交換 j//3 を、自分の (j%3+1) 人後の席」への申し込みになる。
    資源は Rust の並び（煉瓦、木、鉱石、麦、羊）から JSettlers の並び（土、鉱石、羊、麦、木）に直る"""
    rust_to_js = [0, 4, 1, 3, 2]  # Rust の資源 r → JSettlers の列
    table = pycatan.get_trade_table(4)
    s = pycatan.PyTricellState.new(players=4)
    s.set_player_id(me)
    s.update_phase(20)
    s.to_observation()  # 行動の一覧を作る
    for j in range(360):
        action_type, target, _, give, want = s.decode_action(373 + j)
        assert action_type == 14  # offer_trade
        assert target == (me + j % 3 + 1) % 4
        diff = np.zeros(5, dtype=int)
        for r in range(5):
            diff[rust_to_js[r]] = table[j][r]
        np.testing.assert_array_equal(np.asarray(want) - np.asarray(give), diff)
