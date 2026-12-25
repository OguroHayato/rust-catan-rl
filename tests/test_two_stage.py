"""交易を2段で選ぶ方策の合成（pycatan/train/two_stage.py）のテスト。

    .venv/bin/python -m pytest tests/test_two_stage.py -v
"""

import numpy as np
import pytest
import torch

two_stage = pytest.importorskip("pycatan.train.two_stage")

M, T = 373, 360  # 4人戦：提案を除く通常の手、交易


def random_case(B=6, seed=0, trade_legal_rows=(0, 1, 2)):
    g = torch.Generator().manual_seed(seed)
    main = torch.randn(B, M + 1, generator=g) * 3
    trade = torch.randn(B, T, generator=g) * 3
    mask = torch.zeros(B, M + T, dtype=torch.bool)
    mask[:, :M] = torch.rand(B, M, generator=g) < 0.1
    mask[:, 256] = True  # どの行にも合法な通常の手を1つは置く
    for b in trade_legal_rows:
        mask[b, M:] = torch.rand(T, generator=g) < 0.2
    return main, trade, mask


def test_probabilities_sum_to_one_and_masked_are_zero():
    main, trade, mask = random_case()
    lp = two_stage.two_stage_log_probs(main, trade, mask)
    p = lp.exp()
    assert torch.allclose(p.sum(dim=1), torch.ones(p.shape[0]), atol=1e-5)
    assert (p[~mask] == 0).all()


def test_trade_mass_equals_propose_probability():
    main, trade, mask = random_case()
    lp = two_stage.two_stage_log_probs(main, trade, mask)
    stage1_mask = torch.cat([mask[:, :M], mask[:, M:].any(dim=1, keepdim=True)], dim=1)
    p1 = torch.softmax(main.masked_fill(~stage1_mask, -1e9), dim=-1)
    assert torch.allclose(lp[:, M:].exp().sum(dim=1), p1[:, M], atol=1e-5)
    # 通常の手の確率は1段目のまま
    assert torch.allclose(lp[:, :M].exp(), p1[:, :M] * mask[:, :M], atol=1e-6)


def test_trade_ratio_follows_stage2():
    main, trade, mask = random_case()
    lp = two_stage.two_stage_log_probs(main, trade, mask)
    b = 0
    legal = mask[b, M:].nonzero().reshape(-1)
    p2 = torch.softmax(trade[b, legal], dim=-1)
    got = lp[b, M + legal].exp()
    assert torch.allclose(got / got.sum(), p2, atol=1e-5)


def test_no_legal_trade_means_no_propose():
    main, trade, mask = random_case(trade_legal_rows=())
    main[:, M] = 50.0  # 提案のロジットが大きくても、合法な交易がなければ選ばれない
    lp = two_stage.two_stage_log_probs(main, trade, mask)
    assert torch.allclose(lp.exp().sum(dim=1), torch.ones(main.shape[0]), atol=1e-5)
    assert (lp[:, M:] <= -1e8).all()


def test_existing_masking_leaves_log_probs_unchanged():
    """推論サーバー・learner は合成した値にさらにマスクと log_softmax をかける。それで値が変わらない"""
    main, trade, mask = random_case()
    lp = two_stage.two_stage_log_probs(main, trade, mask)
    again = torch.log_softmax(lp.masked_fill(~mask, -float("inf")), dim=-1)
    assert torch.allclose(again[mask], lp[mask], atol=1e-5)


def test_gradient_reaches_both_stages():
    main, trade, mask = random_case()
    main.requires_grad_(True)
    trade.requires_grad_(True)
    lp = two_stage.two_stage_log_probs(main, trade, mask)
    j = M + mask[0, M:].nonzero()[0, 0]
    lp[0, j].backward()
    assert main.grad[0, M] != 0 and trade.grad[0].abs().sum() > 0


def test_numpy_matches_torch():
    main, trade, mask = random_case()
    lp = two_stage.two_stage_log_probs(main, trade, mask)
    lp_np = two_stage.two_stage_log_probs_np(main.numpy(), trade.numpy(), mask.numpy())
    assert np.allclose(lp_np[mask.numpy()], lp[mask].numpy(), atol=1e-4)
    assert (lp_np[~mask.numpy()] <= -1e8).all()


def test_flat_policy_logits_passes_through_unless_two_stage():
    main, trade, mask = random_case()
    flat = torch.randn(main.shape[0], M + T)
    assert two_stage.flat_policy_logits({"trade_head": "flat"}, flat, None, mask) is flat
    assert two_stage.flat_policy_logits({}, flat, None, mask) is flat
    out = two_stage.flat_policy_logits({"trade_head": "two_stage"}, main, trade, mask)
    assert out.shape == (main.shape[0], M + T)


def xdim_b_config(p=4):
    pycatan = pytest.importorskip("pycatan")
    from pycatan.train.utils import get_board_logits_mask

    env = pycatan.SingleEnvironment.new(format=pycatan.PyObservationFormat(), opponents=p - 1, trade_activated=True)
    _, board, flat, normal, trade, _, _ = env.start()
    env.close()
    config = {
        "num_players": p,
        "input_board_shape": board.shape,
        "input_scalar_dim": flat.shape[0],
        "action_dim": (normal.shape[0] - 1) + trade.shape[0],  # train.py の --simple_ppo と同じ
        "num_trade_actions": trade.shape[0],
        "trade_action_dim": 0,
        "num_xdim_blocks": 2,
        "board_logits_mask": get_board_logits_mask(p),
    }
    return config, board, flat


def test_xdim_b_output_shapes_and_composition():
    from pycatan.train.model import CatanXDimModel_TwoStage

    config, board, flat = xdim_b_config()
    assert config["action_dim"] == M + T
    model = CatanXDimModel_TwoStage(config).eval()
    b = torch.from_numpy(board[None]).float().permute(0, 3, 2, 1).repeat(2, 1, 1, 1)
    f = torch.from_numpy(flat[None]).float().repeat(2, 1)
    with torch.no_grad():
        main, value, trade = model(b, f)
    assert main.shape == (2, M + 1) and trade.shape == (2, T) and value.shape == (2,)
    # 2段目は相手を区別できる：同じ交換でも相手ごとにロジットが違う（表の相手の one-hot 列が効いている）
    per_recipe = trade.reshape(2, T // 3, 3)
    assert (per_recipe.std(dim=-1) > 0).any()
    mask = torch.zeros(2, M + T, dtype=torch.bool)
    mask[:, 256] = True
    mask[:, M:M + 10] = True
    lp = two_stage.flat_policy_logits({"trade_head": "two_stage"}, main, trade, mask)
    assert torch.allclose(lp.exp().sum(dim=1), torch.ones(2), atol=1e-5)


def test_logits_l2_leaves_trade_out_by_default():
    main, trade, _ = random_case()
    normal, extra = two_stage.logits_l2({"trade_head": "two_stage", "simple_ppo": True, "trade_L2_coef": 0.0}, main, trade)
    assert torch.allclose(normal, (main ** 2).sum(-1).mean()) and torch.allclose(extra, (trade ** 2).sum(-1).mean())
    # 係数を同じにすれば、2026-12-26 より前の GT-B・Xdim-B（734 個にまとめてかける）と同じ値になる
    assert torch.allclose(normal + extra, (torch.cat([main, trade], dim=1) ** 2).sum(-1).mean())


def test_logits_l2_flat_and_hta_unchanged_unless_asked():
    flat = torch.randn(6, M + T)
    whole = (flat ** 2).sum(-1).mean()
    for config in ({"trade_head": "flat", "simple_ppo": True, "trade_L2_coef": None}, {"simple_ppo": False}, {}):
        normal, extra = two_stage.logits_l2(config, flat, None)
        assert torch.equal(normal, whole) and extra.item() == 0
    normal, extra = two_stage.logits_l2({"trade_head": "flat", "simple_ppo": True, "trade_L2_coef": 0.0, "num_trade_actions": T}, flat, None)
    assert torch.allclose(normal, (flat[:, :M] ** 2).sum(-1).mean()) and torch.allclose(extra, (flat[:, M:] ** 2).sum(-1).mean())


def test_logits_l2_without_setting_matches_runs_before_20261226():
    main, trade, _ = random_case()
    whole, extra = two_stage.logits_l2({"trade_head": "two_stage", "simple_ppo": True}, main, trade)
    assert torch.allclose(whole, (torch.cat([main, trade], dim=1) ** 2).sum(-1).mean()) and extra.item() == 0


def stage1_entropy(main, mask):
    """HTA と同じ範囲（通常の手 373 ＋「提案する」）のエントロピーを、1段目のロジットから直接計算したもの"""
    stage1 = torch.cat([mask[:, :M], mask[:, M:].any(dim=1, keepdim=True)], dim=1)
    lp = torch.log_softmax(main.masked_fill(~stage1, -1e9), dim=-1)
    return -(lp.exp() * lp * stage1).sum(-1).mean()


def test_policy_entropy_two_stage_covers_only_stage1():
    config = {"trade_head": "two_stage", "simple_ppo": True, "trade_entropy_coef": 0.0, "num_trade_actions": T}
    main, trade, mask = random_case()  # 交易が合法な行と、1つもない行の両方を含む
    main.requires_grad_(), trade.requires_grad_()
    lp = two_stage.two_stage_log_probs(main, trade, mask)
    choose, content = two_stage.policy_entropy(config, lp.exp(), lp, mask)
    direct = stage1_entropy(main, mask)
    assert torch.allclose(choose, direct, atol=1e-5) and content.item() > 0
    # 勾配も同じ：提案の中身（2段目）は押されず、「提案する」への余分な後押しもない
    g_main, g_trade = torch.autograd.grad(choose, (main, trade))
    g_direct, = torch.autograd.grad(direct, main)
    assert torch.allclose(g_main, g_direct, atol=1e-5) and torch.isfinite(g_main).all()
    assert g_trade.abs().max() < 1e-6


def test_policy_entropy_default_is_unchanged():
    main, trade, mask = random_case()
    lp = two_stage.two_stage_log_probs(main, trade, mask)
    probs = torch.softmax(lp, dim=-1)
    before = (-(probs * lp) * mask.float()).sum(dim=-1).mean()  # 2026-12-26 より前の train.py の式
    for config in ({}, {"simple_ppo": False}, {"trade_head": "flat", "simple_ppo": True, "trade_entropy_coef": None}):
        whole, extra = two_stage.policy_entropy(config, probs, lp, mask)
        assert torch.equal(whole, before) and extra.item() == 0
    # 係数を同じにすれば、前の GT-B・Xdim-B と同じ値になる
    config = {"trade_head": "two_stage", "simple_ppo": True, "trade_entropy_coef": 0.01, "num_trade_actions": T}
    assert torch.allclose(sum(two_stage.policy_entropy(config, probs, lp, mask)), before)


def test_trade_spread():
    main, trade, mask = random_case()
    even = two_stage.trade_spread(two_stage.two_stage_log_probs(main, trade * 0, mask), mask, T)
    assert even[0] == pytest.approx(1.0, abs=1e-5) and even[1] == pytest.approx(even[2], abs=1e-6)
    peaked = trade.clone()
    for b in range(3):
        peaked[b, mask[b, M:].nonzero()[0, 0]] = 100.0
    sharp = two_stage.trade_spread(two_stage.two_stage_log_probs(main, peaked, mask), mask, T)
    assert sharp[0] < 1e-3 and sharp[1] == pytest.approx(1.0, abs=1e-5)
    _, _, none = random_case(trade_legal_rows=())
    assert two_stage.trade_spread(two_stage.two_stage_log_probs(main, trade, none), none, T) is None
