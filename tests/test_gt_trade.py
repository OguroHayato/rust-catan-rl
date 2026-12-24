"""GT-B（交易ありの GT、gt_trade）のテスト。docs/trade_two_stage.md。

    .venv/bin/python -m pytest tests/test_gt_trade.py -v
"""

import numpy as np
import pytest
import torch

pytest.importorskip("pycatan")
gt_model = pytest.importorskip("pycatan.train.gt_model")
two_stage = pytest.importorskip("pycatan.train.two_stage")

from test_gt_model import S0, G0, permute_opponents  # noqa: E402

N = 4
M, T = 373, 360
G_OFFER, G_PROPOSER, G_ALLOWED = 5, 10, 13

# 交易ありの対局を種付きのランダムな手で進め、観測を集める。申し込まれた局面を必ず含める
_CHILD = """
import sys, numpy as np, pycatan
seed, path = int(sys.argv[1]), sys.argv[2]
rng = np.random.default_rng(seed)
env = pycatan.MultiVecEnvState(8, players=4, trade_activated=True, trade_limit=1, seed=seed + 1, obs_format="graph")
tokens, masks = [], []
for step in range(400):
    mask = np.concatenate([env.current_normal_legal_masks[:, :-1], env.current_trade_legal_masks], axis=1)
    if step % 20 == 0 or mask[:, 371:373].any():
        keep = np.flatnonzero(mask[:, 371:373].any(axis=1)) if step % 20 else np.arange(8)
        tokens.append(env.current_boards[keep].copy()); masks.append(mask[keep])
    acts = []
    for m in mask:
        legal = np.flatnonzero(m); trades = legal[legal >= 373]
        acts.append(int(rng.choice(trades)) if len(trades) and rng.random() < 0.5 else int(rng.choice(legal)))
    env.step(np.array(acts, dtype=np.uint16))
    for i in np.flatnonzero(env.dones):
        env.start(int(i))
np.savez(path, tokens=np.concatenate(tokens), masks=np.concatenate(masks))
env.close()
"""
_CACHE = {}


def trade_samples(seed=0):
    import subprocess
    import sys
    import tempfile

    if seed not in _CACHE:
        with tempfile.TemporaryDirectory() as d:
            path = f"{d}/obs.npz"
            subprocess.run([sys.executable, "-c", _CHILD, str(seed), path], check=True, capture_output=True)
            data = np.load(path)
            _CACHE[seed] = (torch.from_numpy(data["tokens"].astype(np.float32)), torch.from_numpy(data["masks"].copy()))
    tokens, masks = _CACHE[seed]
    return tokens.clone(), masks.clone()


def make_model(trade=True, **extra):
    torch.manual_seed(0)
    return gt_model.CatanGTModel({"num_players": N, "gt_trade": trade, **extra}).eval()


def test_samples_include_offers_and_allowed_flag():
    tokens, masks = trade_samples()
    offered = tokens[:, G0, G_PROPOSER:G_PROPOSER + 3].sum(dim=1) > 0
    responding = masks[:, 371:373].any(dim=1)
    assert responding.sum() >= 5
    # 受ける・断るを選ぶ局面と、申し込んだ人の列が立っている局面は一致する
    assert torch.equal(offered, responding)
    assert (tokens[offered, G0, G_OFFER:G_OFFER + 5].abs().sum(dim=1) > 0).all()
    assert (tokens[:, G0, G_ALLOWED] > 0).any()


def test_output_shapes_and_two_stage():
    tokens, masks = trade_samples()
    with torch.no_grad():
        logits, values, trade = make_model()(tokens)
    assert logits.shape == (tokens.shape[0], M + 1) and trade.shape == (tokens.shape[0], T)
    lp = two_stage.two_stage_log_probs(logits, trade, masks)
    assert torch.allclose(lp.exp().sum(dim=1), torch.ones(tokens.shape[0]), atol=1e-5)
    assert (lp.exp()[~masks] == 0).all()


def test_flat_uses_the_same_network_as_two_stage():
    """GT＋Flat（--trade_head flat）は GT-B と同じ部品・同じ値で、並べ方（正規化の仕方）だけが違う"""
    tokens, masks = trade_samples()
    b, flat = make_model(trade_head="two_stage"), make_model(trade_head="flat")
    assert {k: v.shape for k, v in b.state_dict().items()} == {k: v.shape for k, v in flat.state_dict().items()}
    flat.load_state_dict(b.state_dict())
    with torch.no_grad():
        main, value_b, trade = b(tokens)
        logits, value, none = flat(tokens)
    assert none is None and logits.shape == masks.shape == (tokens.shape[0], M + T)
    torch.testing.assert_close(logits, torch.cat([main[:, :M], trade], dim=1))  # 「提案する」の1枠だけ使わない
    torch.testing.assert_close(value, value_b)
    # 学習の各所では、モデルの出力をそのまま使う（従来の --simple_ppo と同じ）
    assert two_stage.flat_policy_logits({"trade_head": "flat"}, logits, none, masks) is logits
    # 提案できる局面では、2段とは違う方策になる
    can_trade = masks[:, M:].any(dim=1)
    lp_flat = torch.log_softmax(logits.masked_fill(~masks, -1e9), dim=-1)
    lp_b = two_stage.two_stage_log_probs(main, trade, masks)
    assert not torch.allclose(lp_flat[can_trade].exp(), lp_b[can_trade].exp(), atol=1e-3)
    # 提案できない局面では、方策は同じ
    torch.testing.assert_close(lp_flat[~can_trade].exp(), lp_b[~can_trade].exp(), atol=1e-5, rtol=1e-4)


def test_flat_trains_trade_and_respond_heads():
    """平らな方策の損失から、交易の頭と受ける・断るの頭に勾配が流れる"""
    tokens, masks = trade_samples()
    model = make_model(trade_head="flat").train()
    logits, _, _ = model(tokens)
    lp = torch.log_softmax(logits.masked_fill(~masks, -1e9), dim=-1)
    (lp * masks).sum().backward()
    for name in ("trade_out.weight", "trade_opp.weight", "recipe_embed.0.weight", "respond_head.0.weight", "proposer_embed"):
        assert model.get_parameter(name).grad.abs().sum() > 0, name


def permute_with_proposer(tokens, perm):
    out = permute_opponents(tokens, perm, N)
    for old, new in enumerate(perm):
        if old > 0:
            out[:, G0, G_PROPOSER + new - 1] = tokens[:, G0, G_PROPOSER + old - 1]
    return out


def test_opponent_permutation_permutes_trade_targets():
    """相手の席を並べ替えると、2段目のロジットの「相手」も同じように並べ替わり、受ける・断るは変わらない
    （初期化直後。申し込まれた局面も含む：申し込んだ人は、その人の席のトークンに印として入る）"""
    tokens, _ = trade_samples()
    assert (tokens[:, G0, G_PROPOSER:G_PROPOSER + 3].sum(dim=1) > 0).any()
    model = make_model()
    perm = [0, 2, 3, 1]
    with torch.no_grad():
        logits, _, trade = model(tokens)
        logits_p, _, trade_p = model(permute_with_proposer(tokens, perm))
    trade = trade.reshape(-1, 120, 3)
    trade_p = trade_p.reshape(-1, 120, 3)
    for old, new in enumerate(perm):
        if old > 0:
            torch.testing.assert_close(trade_p[:, :, new - 1], trade[:, :, old - 1], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(logits_p[:, 19 * N:], logits[:, 19 * N:], atol=1e-5, rtol=1e-4)


def test_respond_logits_read_offer_and_proposer():
    """受ける・断るのロジットは、申し込みの中身と、申し込んだのが誰かで変わる"""
    tokens, masks = trade_samples()
    idx = masks[:, 371:373].any(dim=1).nonzero()[0, 0]
    t = tokens[idx:idx + 1]
    model = make_model()
    with torch.no_grad():
        base = model(t)[0][:, 371:373]
        t2 = t.clone()
        t2[:, G0, G_OFFER:G_OFFER + 5] = -t2[:, G0, G_OFFER:G_OFFER + 5]  # 申し込みの中身を逆にする
        changed = model(t2)[0][:, 371:373]
        t3 = t.clone()
        t3[:, G0, G_PROPOSER:G_PROPOSER + 3] = t3[:, G0, G_PROPOSER:G_PROPOSER + 3].roll(1, dims=-1)  # 別の相手
        other_proposer = model(t3)[0][:, 371:373]
    assert not torch.allclose(base, changed)
    assert not torch.allclose(base, other_proposer)


def test_no_trade_model_ignores_trade_columns():
    """交易なしの GT（今までの本番のモデル）は、全体の行の交易の列を読まない。JSettlers では
    交易を許す設定で動かすことがあり、その列が 0 でなくても出力が変わらないこと"""
    tokens, _ = trade_samples()
    model = make_model(trade=False)
    noisy = tokens.clone()
    noisy[:, G0, G_OFFER:G_ALLOWED + 1] = torch.randint(-2, 3, (tokens.shape[0], G_ALLOWED + 1 - G_OFFER)).float()
    with torch.no_grad():
        a = model(tokens)
        b = model(noisy)
    assert a[2] is None and b[2] is None
    torch.testing.assert_close(a[0], b[0])
    torch.testing.assert_close(a[1], b[1])


def test_no_trade_state_dict_unchanged():
    """交易なしのモデルのパラメータの名前と形は今までと同じ（学習済みのチェックポイントを読める）"""
    model = make_model(trade=False)
    names = set(model.state_dict())
    assert not any(k.startswith(("recipe_embed", "trade_", "respond_head", "proposer_embed")) for k in names)
    assert model.global_embed.weight.shape[1] == 5


def test_policy_wrapper_returns_trade_logits():
    tokens, _ = trade_samples()
    policy = gt_model.CatanGTPolicy({"num_players": N, "gt_trade": True, "gt_value": "tanh"}).eval()
    with torch.no_grad():
        logits, value, trade = policy(tokens)
    assert logits.shape[1] == M + 1 and value.shape == (tokens.shape[0], 1) and trade.shape[1] == T


def test_onnx_exports_trade_logits(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    model = make_model(gt_value="tanh")
    tokens, _ = trade_samples()
    path = tmp_path / "gt_b.onnx"
    gt_model.export_onnx(model, str(path))
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    assert [o.name for o in sess.get_outputs()] == ["logits", "value", "trade_logits"]
    out = sess.run(None, {"tokens": tokens.numpy()})
    with torch.no_grad():
        ref = model(tokens)
    for a, b in zip(out, ref):
        np.testing.assert_allclose(a, b.numpy(), atol=1e-4, rtol=1e-4)
