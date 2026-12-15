"""GT モデルの仕様のテスト（docs/gt_model_spec.md、CLAUDE.md 段階4）。

    .venv/bin/python -m pytest tests/test_gt_model.py -v

pycatan/python/pycatan/train/gt_model.py がまだ無いうちは、すべて skip になる。
R・D の正解は、このファイルの中で pycatan.graph_topology() から別に作って比べる。
"""

from collections import deque
import itertools

import numpy as np
import pytest
import torch

pycatan = pytest.importorskip("pycatan")
gt_model = pytest.importorskip("pycatan.train.gt_model")

TOPO = pycatan.graph_topology()
N_TOK, N_FEAT = TOPO["n_tokens"], TOPO["n_features"]
T0, V0, E0, S0, G0 = (TOPO[k] for k in ("tile_offset", "vertex_offset", "edge_offset", "seat_offset", "global_offset"))
NT, NV, NE = TOPO["n_tiles"], TOPO["n_vertices"], TOPO["n_edges"]


def action_dim(n):
    return 19 * n + 298


def make_model(n, **extra):
    torch.manual_seed(0)
    model = gt_model.CatanGTModel({"num_players": n, **extra})
    model.eval()
    return model


_OBS_CACHE = {}

# Rust 側の行動の一覧はプロセスごとに1回だけ、最初に作った環境の人数で作られる。
# 人数の違う環境を同じプロセスで作ると、対局の記録で行動が見つからず止まることがあるので、
# 観測は人数ごとに別のプロセスで集める（script/check_env.py と同じ理由）
_CHILD = """
import sys, numpy as np, pycatan
n, steps, num_envs, seed, path = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
rng = np.random.default_rng(seed)
env = pycatan.MultiVecEnvState(num_envs, players=n, trade_activated=False, seed=seed + 1, obs_format="graph")
for _ in range(steps):
    env.step([int(rng.choice(np.flatnonzero(m))) for m in env.current_normal_legal_masks])
    for i in np.flatnonzero(env.dones):
        env.start(int(i))
np.savez(path, tokens=env.current_boards, masks=env.current_normal_legal_masks)
env.close()
"""


def sample_tokens(n, steps=300, num_envs=6, seed=0):
    """実際の対局を種付きのランダムな手で進め、途中の観測を集める（float32 [num_envs, 150, 33]）。"""
    import subprocess
    import sys
    import tempfile

    key = (n, steps, num_envs, seed)
    if key not in _OBS_CACHE:
        with tempfile.TemporaryDirectory() as d:
            path = f"{d}/obs.npz"
            subprocess.run([sys.executable, "-c", _CHILD, str(n), str(steps), str(num_envs), str(seed), path],
                           check=True, capture_output=True)
            data = np.load(path)
            _OBS_CACHE[key] = (torch.from_numpy(data["tokens"].astype(np.float32)), torch.from_numpy(data["masks"].copy()))
    tokens, masks = _OBS_CACHE[key]
    return tokens.clone(), masks.clone()


# ------------------------------------------------------------------ 正解の R・D（仕様 5節）
def reference_distance():
    nb = NT + NV + NE
    adj = [[] for _ in range(nb)]
    for t, v in TOPO["tile_vertex"]:
        adj[T0 + t].append(V0 + v)
        adj[V0 + v].append(T0 + t)
    for v, e in TOPO["vertex_edge"]:
        adj[V0 + v].append(E0 + e)
        adj[E0 + e].append(V0 + v)
    d = np.zeros((N_TOK, N_TOK), dtype=np.int64)
    for s in range(nb):
        dist = [-1] * nb
        dist[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for w in adj[u]:
                if dist[w] < 0:
                    dist[w] = dist[u] + 1
                    q.append(w)
        d[s, :nb] = np.minimum(dist, 10)
    seats = range(S0, S0 + 4)
    for s in seats:
        d[s, :nb] = 11
        d[:nb, s] = 11
        for s2 in seats:
            d[s, s2] = 12
    d[G0, :] = 13
    d[:, G0] = 13
    np.fill_diagonal(d, 0)
    return d


def reference_relations(tokens, n):
    tok = tokens.numpy().astype(np.int64)
    out = np.zeros((tok.shape[0], N_TOK, N_TOK), dtype=np.int64)
    base = np.zeros((N_TOK, N_TOK), dtype=np.int64)
    for t, v in TOPO["tile_vertex"]:
        base[T0 + t, V0 + v] = 1
        base[V0 + v, T0 + t] = 2
    for v, e in TOPO["vertex_edge"]:
        base[V0 + v, E0 + e] = 3
        base[E0 + e, V0 + v] = 4
    for a, b in TOPO["vertex_vertex"]:
        base[V0 + a, V0 + b] = base[V0 + b, V0 + a] = 5
    for a, b in TOPO["edge_edge"]:
        base[E0 + a, E0 + b] = base[E0 + b, E0 + a] = 6
    for k in range(n):
        base[S0 + k, S0 + (k - 1) % n] = 14
        base[S0 + k, S0 + (k + 1) % n] = 13  # 2人戦で次と前が同じなら 13
    base[G0, :] = 15
    base[:, G0] = 15
    np.fill_diagonal(base, 0)
    for b in range(tok.shape[0]):
        r = base.copy()
        for v in range(NV):
            owner, building = tok[b, V0 + v, 0], tok[b, V0 + v, 1]
            if owner >= 0:
                r[V0 + v, S0 + owner] = 7 if building == 1 else 9
                r[S0 + owner, V0 + v] = 8 if building == 1 else 10
        for e in range(NE):
            owner = tok[b, E0 + e, 0]
            if owner >= 0:
                r[E0 + e, S0 + owner] = 11
                r[S0 + owner, E0 + e] = 12
        out[b] = r
    return out


# ------------------------------------------------------------------ テスト
@pytest.mark.parametrize("n", [2, 3, 4])
def test_output_shapes(n):
    model = make_model(n)
    tokens, masks = sample_tokens(n)
    assert masks.shape[1] == action_dim(n)
    with torch.no_grad():
        logits, win_probs, trade_logits = model(tokens)
        h = model.encode(tokens)
        logits2, win_probs2, _ = model.heads(h, tokens)
    B = tokens.shape[0]
    assert logits.shape == (B, action_dim(n)) and logits.dtype == torch.float32
    assert win_probs.shape == (B, n)
    assert trade_logits is None
    assert torch.isfinite(logits).all()
    assert ((win_probs > 0) & (win_probs < 1)).all()
    assert h.shape[:2] == (B, N_TOK)
    torch.testing.assert_close(logits, logits2)
    torch.testing.assert_close(win_probs, win_probs2)


def test_distance_matrix():
    model = make_model(4)
    d = model.distance
    assert d.shape == (N_TOK, N_TOK) and d.dtype == torch.long
    np.testing.assert_array_equal(d.cpu().numpy(), reference_distance())
    # 手で確かめる例：タイル0 の6つの頂点は距離1、隣のタイル1 は距離2（頂点を挟む）
    tile0_vertices = [V0 + v for t, v in TOPO["tile_vertex"] if t == 0]
    assert len(tile0_vertices) == 6 and all(int(d[T0, v]) == 1 for v in tile0_vertices)
    assert int(d[T0, T0 + 1]) == 2
    assert int(d[S0, T0]) == 11 and int(d[S0, S0 + 1]) == 12 and int(d[G0, S0]) == 13 and int(d[V0, V0]) == 0


@pytest.mark.parametrize("n", [2, 3, 4])
def test_relation_matrix(n):
    model = make_model(n)
    tokens, _ = sample_tokens(n, steps=400)
    r = model.relation_matrix(tokens)
    assert r.shape == (tokens.shape[0], N_TOK, N_TOK) and r.dtype == torch.long
    ref = reference_relations(tokens, n)
    # 空きの席（k >= n）の行と列は使われないので比べない
    keep = np.ones(N_TOK, dtype=bool)
    keep[S0 + n:S0 + 4] = False
    np.testing.assert_array_equal(r.cpu().numpy()[:, keep][:, :, keep], ref[:, keep][:, :, keep])
    # 対局の途中なので、所有の関係が実際に入っていること
    assert (ref == 7).any() and (ref == 11).any()


@pytest.mark.parametrize("n,bias_mode", [(2, "shared"), (3, "per_layer"), (4, "shared"), (4, "per_layer")])
def test_fast_attention_bias_matches_reference(n, bias_mode):
    """学習で使う注意のバイアスの作り（固定部分を共有し、所有の部分だけ局面ごと）が、
    R 全体を表から引く素直な作りと、値も勾配も同じになる（2026-11-30 の高速化）。"""
    model = make_model(n, gt_bias=bias_mode)
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():  # 初期値0のままだと差が出ないので、バイアスの表を乱数にする
        for emb in list(model.rel_bias) + list(model.dist_bias):
            emb.weight.copy_(torch.randn(emb.weight.shape, generator=g))
    tokens, _ = sample_tokens(n, steps=400)
    key_mask = torch.zeros(tokens.shape[0], 1, 1, N_TOK)
    key_mask[:, :, :, S0 + n:S0 + 4] = -1e9
    for i in range(len(model.rel_bias)):
        fast = model._attention_bias(i, model.owner_relations(tokens), key_mask)
        ref = model._attention_bias_reference(i, model.relation_matrix(tokens), key_mask)
        torch.testing.assert_close(fast, ref, rtol=0, atol=1e-6)
        grads = []
        for b in (fast, ref):
            model.zero_grad()
            (b * torch.linspace(-1, 1, b.numel()).reshape(b.shape)).sum().backward(retain_graph=True)
            grads.append(torch.cat([model.rel_bias[i].weight.grad.flatten(), model.dist_bias[i].weight.grad.flatten()]))
        # 勾配は大きな和（値が1万を超える）の足す順が違うので、相対の誤差で比べる
        torch.testing.assert_close(grads[0], grads[1], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("bias_mode", ["shared", "per_layer"])
def test_attention_padding_keeps_outputs(monkeypatch, bias_mode):
    """fp16 の速い計算のためにトークンを 150 → 152 に埋めても、出力と勾配は埋めないときと同じ
    （埋めたトークンはキーとして隠し、最後に取り除く）。CPU では fp16 の経路に入らないので、埋める処理だけを
    fp32 で強制して確かめる。"""
    n = 4
    assert gt_model.attention_layout(torch.device("cpu")) == (None, 0)  # CPU・fp32 では何もしない
    model = make_model(n, gt_bias=bias_mode)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for emb in list(model.rel_bias) + list(model.dist_bias):
            emb.weight.copy_(torch.randn(emb.weight.shape, generator=g))
    tokens, _ = sample_tokens(n, steps=300)

    def run():
        model.zero_grad()
        logits, win, _ = model(tokens)
        (logits.square().mean() + win.sum()).backward()
        return logits.detach(), win.detach(), [p.grad.clone() for p in model.parameters() if p.grad is not None]

    plain = run()
    monkeypatch.setattr(gt_model, "attention_layout", lambda device: (None, 2))
    padded = run()
    torch.testing.assert_close(padded[0], plain[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(padded[1], plain[1], rtol=1e-5, atol=1e-5)
    assert len(padded[2]) == len(plain[2])
    for a, b in zip(padded[2], plain[2]):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_fit_attention_bias_shapes():
    bias = torch.zeros(2, 4, N_TOK, N_TOK)
    out = gt_model.fit_attention_bias(bias, torch.float16, 2)
    assert out.shape == (2, 4, N_TOK + 2, N_TOK + 2) and out.dtype == torch.float16
    assert out.is_contiguous()
    assert torch.isinf(out[:, :, :N_TOK, N_TOK:]).all() and (out[:, :, :N_TOK, N_TOK:] < 0).all()  # 本物の行からは、埋めたキーを隠す
    assert (out[:, :, :N_TOK, :N_TOK] == 0).all() and (out[:, :, N_TOK:, :N_TOK] == 0).all()
    key_mask = torch.zeros(2, 1, 1, N_TOK)  # バイアスなしで空きの席のマスクだけのとき
    assert gt_model.fit_attention_bias(key_mask, None, 2).shape == (2, 1, 1, N_TOK + 2)
    assert gt_model.fit_attention_bias(bias, None, 0) is bias


@pytest.mark.parametrize("dtype", [None, torch.float16, torch.bfloat16])
def test_attention_bias_layout_matches_reference(dtype):
    """fp16 の速い注意のために、バイアスを埋め・型・並びを先に済ませて作っても（2026-12-03）、
    素直な作りを埋めて型を変えたものと、本物の行（クエリ）で値も勾配も同じ。並びは最後の軸が連続（速い注意の条件）。"""
    n = 3  # 空きの席があるとき
    model = make_model(n)
    g = torch.Generator().manual_seed(4)
    with torch.no_grad():
        for emb in list(model.rel_bias) + list(model.dist_bias):
            emb.weight.copy_(torch.randn(emb.weight.shape, generator=g))
    tokens, _ = sample_tokens(n, steps=300)
    key_mask = torch.zeros(tokens.shape[0], 1, 1, N_TOK)
    key_mask[:, :, :, S0 + n:S0 + 4] = -1e9
    fast = model._attention_bias(0, model.owner_relations(tokens), key_mask, dtype, 2)
    ref = gt_model.fit_attention_bias(model._attention_bias_reference(0, model.relation_matrix(tokens), key_mask), dtype, 2)
    assert fast.shape == (tokens.shape[0], 4, N_TOK + 2, N_TOK + 2) and fast.dtype == (dtype or torch.float32)
    assert fast.is_contiguous()
    torch.testing.assert_close(fast[:, :, :N_TOK], ref[:, :, :N_TOK], rtol=0, atol=1e-6)
    if dtype == torch.float16:  # 空きの席は -1e9 → fp16 では -inf（以前と同じ）
        assert torch.isinf(fast[:, :, :N_TOK, S0 + n:S0 + 4]).all()
    if dtype is not None:
        return
    grads = []
    for b in (fast, ref):
        model.zero_grad()
        w = torch.linspace(-1, 1, b[:, :, :N_TOK].numel()).reshape(b[:, :, :N_TOK].shape)
        (b[:, :, :N_TOK] * w).sum().backward()
        grads.append(torch.cat([model.rel_bias[0].weight.grad.flatten(), model.dist_bias[0].weight.grad.flatten()]))
    torch.testing.assert_close(grads[0], grads[1], rtol=1e-4, atol=1e-4)


def test_padding_seats_do_not_matter():
    n = 3
    model = make_model(n)
    tokens, _ = sample_tokens(n)
    noisy = tokens.clone()
    g = torch.Generator().manual_seed(1)
    noisy[:, S0 + n:S0 + 4, :] = torch.randint(-5, 20, (tokens.shape[0], 4 - n, N_FEAT), generator=g).float()
    noisy[:, S0 + n:S0 + 4, 0] = 0  # 有効の印は0のまま
    with torch.no_grad():
        a = model(tokens)
        b = model(noisy)
    torch.testing.assert_close(a[0], b[0])
    torch.testing.assert_close(a[1], b[1])


def permute_opponents(tokens, perm, n):
    """相手の席 1..n-1 を並べ替える。perm[old] = new（perm[0] = 0）。席の行と、頂点・辺の持ち主の値を入れ替える。"""
    out = tokens.clone()
    for old, new in enumerate(perm):
        out[:, S0 + new] = tokens[:, S0 + old]
    for rows in (slice(V0, E0), slice(E0, S0)):
        owners = tokens[:, rows, 0].long()
        mapped = owners.clone()
        for old, new in enumerate(perm):
            mapped[owners == old] = new
        out[:, rows, 0] = mapped.float()
    return out


def test_opponent_permutation():
    n = 4
    model = make_model(n)  # 初期化直後（R・D のバイアスは0）
    tokens, _ = sample_tokens(n)
    perm = [0, 2, 3, 1]
    with torch.no_grad():
        logits, win = model(tokens)[:2]
        logits_p, win_p = model(permute_opponents(tokens, perm, n))[:2]
    for old, new in enumerate(perm):
        torch.testing.assert_close(win_p[:, new], win[:, old], atol=1e-5, rtol=1e-4)
        for t in range(NT):
            torch.testing.assert_close(logits_p[:, t * n + new], logits[:, t * n + old], atol=1e-5, rtol=1e-4)
    # 盤面の行動（道・建物）と、その他の118通りは並べ替えで変わらない
    torch.testing.assert_close(logits_p[:, 19 * n:], logits[:, 19 * n:], atol=1e-5, rtol=1e-4)


def test_heads_follow_action_layout():
    n = 4
    model = make_model(n)
    tokens, _ = sample_tokens(n)
    with torch.no_grad():
        h = model.encode(tokens)
        base, _, _ = model.heads(h, tokens)

        def changed(row):
            h2 = h.clone()
            h2[:, row] += torch.randn_like(h2[:, row])
            logits, _, _ = model.heads(h2, tokens)
            return set(torch.nonzero((logits - base).abs().amax(dim=0) > 1e-6).flatten().tolist())

        for v in (0, 17, NV - 1):
            assert changed(V0 + v) == {19 * n + 72 + 2 * v, 19 * n + 73 + 2 * v}, f"vertex {v}"
        for e in (0, 40, NE - 1):
            assert changed(E0 + e) == {19 * n + e}, f"edge {e}"
        for t in (0, 9, NT - 1):
            assert changed(T0 + t) == {t * n + s for s in range(n)}, f"tile {t}"


@pytest.mark.parametrize("n", [2, 3, 4])
def test_initial_win_probs(n):
    model = make_model(n)
    tokens, _ = sample_tokens(n)
    with torch.no_grad():
        _, win, _ = model(tokens)
    assert abs(win.mean().item() - 1 / n) < 0.05, win.mean().item()


def test_bias_options():
    shared = make_model(4, gt_bias="shared")
    per_layer = make_model(4, gt_bias="per_layer")
    tokens, _ = sample_tokens(4)
    with torch.no_grad():
        for m in (shared, per_layer):
            logits, win, _ = m(tokens)
            assert torch.isfinite(logits).all() and torch.isfinite(win).all()

    def bias_params(m):
        return sum(p.numel() for name, p in m.named_parameters() if "bias" in name and ("rel" in name or "dist" in name))

    assert bias_params(per_layer) > bias_params(shared) > 0


@pytest.mark.parametrize("size, low, high", [("base", 0.15e6, 0.40e6), ("large", 0.6e6, 1.2e6)])
def test_parameter_counts(size, low, high):
    model = make_model(4, gt_size=size)
    count = sum(p.numel() for p in model.parameters())
    assert low <= count <= high, count


def test_onnx_matches_pytorch(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    model = make_model(4)
    tokens, _ = sample_tokens(4)

    class Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, tokens):
            logits, win, _ = self.m(tokens)
            return logits, win

    path = tmp_path / "gt.onnx"
    torch.onnx.export(Wrapper(model), (tokens[:2],), str(path), input_names=["tokens"],
                      output_names=["logits", "win_probs"], dynamic_axes={"tokens": {0: "batch"}, "logits": {0: "batch"}, "win_probs": {0: "batch"}},
                      opset_version=17)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out_logits, out_win = sess.run(None, {"tokens": tokens.numpy()})
    with torch.no_grad():
        logits, win, _ = model(tokens)
    np.testing.assert_allclose(out_logits, logits.numpy(), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(out_win, win.numpy(), atol=1e-4, rtol=1e-4)


def test_tanh_value_matches_xdim_head(tmp_path):
    """gt_value=tanh：価値は Xdim と同じ形（[B, 1]、−1〜1）で、頭の作り・パラメータ数も Xdim の value_head と同じ
    （価値の出し方までそろえて比べるため、2026-12-03）。ONNX の書き出しでは出力名が value になる。"""
    model = make_model(4, gt_value="tanh")
    tokens, _ = sample_tokens(4)
    with torch.no_grad():
        logits, value, trade = model(tokens)
    assert logits.shape == (tokens.shape[0], action_dim(4)) and trade is None
    assert value.shape == (tokens.shape[0], 1)
    assert (value.abs() < 1).all() and value.std() > 0  # 乱数の初期値なので、局面ごとに違う値

    # Xdim の value_head（pycatan/train/model.py、scalar_hidden_dim=64）と同じ作り
    xdim_value_head = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(model.value_head) == count(xdim_value_head)
    assert [type(m) for m in model.value_head] == [type(m) for m in xdim_value_head]

    policy = gt_model.CatanGTPolicy({"num_players": 4, "gt_value": "tanh"}).eval()
    with torch.no_grad():
        _, v, _ = policy(tokens[:3])
    assert v.shape == (3, 1)

    ort = pytest.importorskip("onnxruntime")
    path = str(tmp_path / "gt_tanh.onnx")
    gt_model.export_onnx(model, path)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    assert [o.name for o in sess.get_outputs()] == ["logits", "value"]
    out_logits, out_value = sess.run(None, {"tokens": tokens.numpy()})
    np.testing.assert_allclose(out_logits, logits.numpy(), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(out_value, value.numpy(), atol=1e-4, rtol=1e-4)
