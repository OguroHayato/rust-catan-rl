"""GT の学習の1回（learner）が、どの処理に時間を使っているかを調べる（CLAUDE.md 段階6）。

使い方（サーバーではコンテナの中で。GPU は1枚）:
    CUDA_VISIBLE_DEVICES=2 python script/profile_gt.py --device cuda
    python script/profile_gt.py --device cpu --batch 64 --inference_batch 128 --reps 1   # Mac での動作確認

結果は画面と results/profile_gt_<日時>.txt（と .json）に出す。モデルのコードは変えない。
調べること:
  1. 部品ごとの時間：R の組み立て、埋め込み、注意のバイアスの組み立て、各層、出力の頭、逆伝播、Adam の1歩
  2. torch.profiler：時間のかかった演算の上位
  3. 作りを変えたらどれだけ速くなるかの見込み（その場でモデルの関数を差し替えて測る。学習の結果とは無関係）
     - バイアスなし（R・D を使わない。速さの上限の目安）
     - R を局面ごとに作らない（所有の関係を除いた固定の R だけ）
     - バイアスを全局面で1つ [1, H, 150, 150] にする（所有の関係を入れない。速さの目安）
     - 所有の関係だけを局面ごとに足す（改善の案。結果は今の作りと同じになるはずなので、出力の差も表示する）
     - 層の数 2・6（1層あたりの時間）
     - 注意の計算の方式（PyTorch の SDPA の backend）を指定
精度は train.py と同じ Precision（fp16 では autocast と GradScaler）。
"""

import argparse
import datetime
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import pycatan
from pycatan.train import gt_model
from pycatan.train.gt_model import CatanGTModel, V0, E0, S0, G0, N_TOKENS, MAX_SEATS
from pycatan.train.precision import Precision


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def timeit(fn, device, reps):
    fn()  # 1回目（準備）は数えない
    sync(device)
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    sync(device)
    return (time.perf_counter() - start) / reps * 1000


def sample_tokens(n, players, seed=0):
    """実際の対局の途中の局面を n 個（ランダムな合法手で進めて集める）。"""
    num_envs = 64
    env = pycatan.MultiVecEnvState(num_envs, players=players, obs_format="graph", seed=seed)
    rng = np.random.default_rng(seed)
    boards = []
    step = 0
    while sum(b.shape[0] for b in boards) < n:
        masks = env.current_normal_legal_masks
        actions = np.array([rng.choice(np.flatnonzero(row)) for row in masks], dtype=np.uint16)
        if step % 10 == 0 and step > 0:
            boards.append(env.current_boards.copy())
        env.step(actions)
        for i in range(num_envs):
            if env.dones[i]:
                env.start(i)
        step += 1
    env.close()
    return torch.from_numpy(np.concatenate(boards)[:n].astype(np.float32))


def make_step(model, tokens, prec):
    """learner の1回と同じ順：autocast の中で順伝播、GradScaler で逆伝播、勾配のノルムを切って Adam。"""
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    scaler = prec.grad_scaler()

    def forward():
        with prec.autocast():
            logits, win, _ = model(tokens)
            return logits.float().mean() + win.float().mean()

    def step():
        loss = forward()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

    return forward, step


def stage_times(model, tokens, prec, device, reps):
    """部品ごとの順伝播の時間（学習のときと同じく勾配ありで）と、逆伝播・更新を含めた1回の時間。"""
    model.train()
    t = {}
    with prec.autocast():
        t["R の組み立て"] = timeit(lambda: model.relation_matrix(tokens), device, reps)
        t["埋め込み"] = timeit(lambda: model._embed(tokens), device, reps)
        relations = model.relation_matrix(tokens)
        x = model._embed(tokens)
        valid = torch.ones(tokens.shape[0], N_TOKENS, dtype=torch.bool, device=device)
        valid[:, S0:G0] = tokens[:, S0:G0, 0] > 0
        key_mask = torch.zeros(valid.shape, dtype=x.dtype, device=device).masked_fill(~valid, -1e9)[:, None, None, :]
        t["注意のバイアスの組み立て"] = timeit(lambda: model._attention_bias(0, relations, key_mask), device, reps)
        bias = model._attention_bias(0, relations, key_mask)
        for i, layer in enumerate(model.layers):
            t[f"層 {i}"] = timeit(lambda layer=layer, x=x: layer(x, bias, x[:, G0]), device, reps)
            x = layer(x, bias, x[:, G0])
        h = model.final_ln(x)
        t["出力の頭"] = timeit(lambda: model.heads(h, tokens), device, reps)
    forward, step = make_step(model, tokens, prec)
    t["順伝播（全体）"] = timeit(forward, device, reps)
    t["学習の1回（順伝播＋逆伝播＋Adam）"] = timeit(step, device, reps)
    t["逆伝播＋Adam（差し引き）"] = t["学習の1回（順伝播＋逆伝播＋Adam）"] - t["順伝播（全体）"]
    return t


def train_and_infer_ms(model, tokens, inf_tokens, prec, device, reps):
    model.train()
    _, step = make_step(model, tokens, prec)
    train_ms = timeit(step, device, reps)
    model.eval()

    def infer():
        with torch.no_grad(), prec.autocast():
            model(inf_tokens)

    infer_ms = timeit(infer, device, reps)
    return train_ms, infer_ms


# ---------------------------------------------------------------- 差し替え（見込みを測るためだけ）
def variant_no_bias(model):
    model.relation_matrix = lambda tokens: None
    model._attention_bias = lambda index, relations, key_mask: key_mask


def variant_static_relations(model):
    model.relation_matrix = lambda tokens: model.static_relations.unsqueeze(0).expand(tokens.shape[0], -1, -1)


def variant_shared_bias(model):
    """バイアスを全局面で共通の [1, H, L, L] にする（固定の R と D から）。所有の関係は入らない。"""
    model.relation_matrix = lambda tokens: None

    def bias(index, relations, key_mask):
        rel = model.rel_bias[index](model.static_relations).permute(2, 0, 1).unsqueeze(0)
        dist = model.dist_bias[index](model.distance).permute(2, 0, 1).unsqueeze(0)
        return rel + dist + key_mask

    model._attention_bias = bias


def variant_ownership_blocks(model):
    """改善の案：R のうち局面ごとに変わるのは「頂点・辺 × 席」の所有の関係（7〜12）だけ。
    固定の R と D のバイアスは全局面で共通の [H, L, L] を1回だけ表から引き、所有の部分 [B, H, 126, 4] と
    [B, H, 4, 126] だけを局面ごとに引いて上書きする。数式は今の作り（rel_bias[R] + dist_bias[D]）と同じ。
    巨大な [B, 150, 150] の表引き（とその逆伝播）がなくなる。"""
    original_relation_matrix = model.relation_matrix

    def owner_blocks(tokens):
        r = original_relation_matrix(tokens)  # 所有の部分を取り出すためだけ（測る時間に含まれる。実装では小さく作れる）
        return r[:, V0:S0, S0:G0], r[:, S0:G0, V0:S0]

    def owner_blocks_small(tokens):
        """R 全体を作らずに、所有の部分だけを作る（gt_model.relation_matrix と同じ規則）。"""
        seats = torch.arange(MAX_SEATS, device=tokens.device)
        v_owner = tokens[:, V0:E0, 0].long()
        is_city = tokens[:, V0:E0, 1].long() == 2
        owns = v_owner.unsqueeze(-1) == seats
        v_to_s = torch.where(is_city, gt_model.REL_VERTEX_OWNER_CITY, gt_model.REL_VERTEX_OWNER_SETTLEMENT).unsqueeze(-1)
        s_to_v = torch.where(is_city, gt_model.REL_OWNER_VERTEX_CITY, gt_model.REL_OWNER_VERTEX_SETTLEMENT).unsqueeze(-1)
        e_owns = tokens[:, E0:S0, 0].long().unsqueeze(-1) == seats
        to_seat = torch.cat([torch.where(owns, v_to_s, 0), torch.where(e_owns, gt_model.REL_EDGE_OWNER_ROAD, 0)], dim=1)
        from_seat = torch.cat([torch.where(owns, s_to_v, 0), torch.where(e_owns, gt_model.REL_OWNER_EDGE_ROAD, 0)], dim=1)
        return to_seat, from_seat.transpose(1, 2)  # [B, 126, 4]、[B, 4, 126]

    model.relation_matrix = owner_blocks_small

    def bias(index, blocks, key_mask):
        to_seat, from_seat = blocks
        emb_r, emb_d = model.rel_bias[index], model.dist_bias[index]
        dist = emb_d(model.distance)  # [L, L, H]
        shared = (emb_r(model.static_relations) + dist).permute(2, 0, 1)  # [H, L, L]
        B = to_seat.shape[0]
        full = shared.unsqueeze(0).expand(B, -1, -1, -1).clone()
        full[:, :, V0:S0, S0:G0] = (emb_r(to_seat) + dist[V0:S0, S0:G0]).permute(0, 3, 1, 2)
        full[:, :, S0:G0, V0:S0] = (emb_r(from_seat) + dist[S0:G0, V0:S0]).permute(0, 3, 1, 2)
        return full + key_mask

    model._attention_bias = bias


def sdpa_backend(name):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel([getattr(SDPBackend, name)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=1024, help="学習の1回の局面数（learner の --batch_size の既定）")
    ap.add_argument("--inference_batch", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--players", type=int, default=4)
    ap.add_argument("--precisions", default="fp32,fp16")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    device = torch.device(args.device)
    precisions = args.precisions.split(",")

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.out_dir, exist_ok=True)
    txt_path = os.path.join(args.out_dir, f"profile_gt_{stamp}.txt")
    lines = []

    def out(s=""):
        print(s, flush=True)
        lines.append(s)
        with open(txt_path, "w") as f:
            f.write("\n".join(lines) + "\n")

    name = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    out(f"device={name}  torch {torch.__version__}  学習の1回 {args.batch}局面、推論 {args.inference_batch}局面、{args.reps}回の平均")
    tokens_all = sample_tokens(max(args.batch, args.inference_batch), args.players).to(device)
    tokens, inf_tokens = tokens_all[:args.batch], tokens_all[:args.inference_batch]
    result = {"device": name, "batch": args.batch, "inference_batch": args.inference_batch, "stages": {}, "variants": {}}

    def fresh(**extra):
        torch.manual_seed(0)
        return CatanGTModel({"num_players": args.players, **extra}).to(device)

    # 1. 部品ごとの時間
    for p in precisions:
        prec = Precision(p, device)
        out(f"\n== 1. 部品ごとの時間（GT-base、{p}、ミリ秒）")
        t = stage_times(fresh(), tokens, prec, device, args.reps)
        total = t["学習の1回（順伝播＋逆伝播＋Adam）"]
        for k, v in t.items():
            out(f"  {k:34s} {v:9.1f}  ({v / total * 100:5.1f}%)")
        result["stages"][p] = t

    # 2. torch.profiler（学習の1回）
    for p in precisions:
        prec = Precision(p, device)
        model = fresh()
        model.train()
        _, step = make_step(model, tokens, prec)
        step()
        sync(device)
        activities = [torch.profiler.ProfilerActivity.CPU]
        sort_key = "self_cpu_time_total"
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
            sort_key = "self_cuda_time_total"
        with torch.profiler.profile(activities=activities) as prof:
            for _ in range(3):
                step()
            sync(device)
        out(f"\n== 2. 時間のかかった演算の上位（GT-base、{p}、学習の1回×3、{sort_key}）")
        for line in prof.key_averages().table(sort_by=sort_key, row_limit=25).splitlines():
            out("  " + line)

    # 3-0. 改善の案が今の作りと同じ結果になるか（バイアスを乱数にして比べる。初期値0のままだと差が出ないため）
    ref, new = fresh(), fresh()
    with torch.no_grad():
        for m in (ref, new):
            torch.manual_seed(1)
            for emb in list(m.rel_bias) + list(m.dist_bias):
                emb.weight.normal_()
    variant_ownership_blocks(new)
    with torch.no_grad():
        a, b = ref(tokens[:256]), new(tokens[:256])
    diff = max((a[0] - b[0]).abs().max().item(), (a[1] - b[1]).abs().max().item())
    out(f"\n== 3-0. 改善の案と今の作りの出力の差（fp32、256局面）: 最大 {diff:.2e}（1e-4 より小さければ同じとみなす）")
    result["ownership_blocks_max_diff"] = diff

    # 3. 作りを変えたときの見込み
    variants = [
        ("今の作り（GT-base）", {}, None, None),
        ("バイアスなし（上限の目安）", {}, variant_no_bias, None),
        ("R を局面ごとに作らない", {}, variant_static_relations, None),
        ("バイアスを全局面で1つにする", {}, variant_shared_bias, None),
        ("所有の関係だけ局面ごと（案）", {}, variant_ownership_blocks, None),
        ("層 2", {"gt_n_layers": 2}, None, None),
        ("層 6", {"gt_n_layers": 6}, None, None),
        ("SDPA: MATH", {}, None, "MATH"),
        ("SDPA: EFFICIENT_ATTENTION", {}, None, "EFFICIENT_ATTENTION"),
    ]
    for p in precisions:
        prec = Precision(p, device)
        out(f"\n== 3. 作りを変えたときの見込み（{p}、ミリ秒。倍率は今の作りに対して）")
        base_train = None
        for label, extra, patch, backend in variants:
            model = fresh(**extra)
            if patch:
                patch(model)
            try:
                if backend:
                    with sdpa_backend(backend):
                        tr, inf = train_and_infer_ms(model, tokens, inf_tokens, prec, device, args.reps)
                else:
                    tr, inf = train_and_infer_ms(model, tokens, inf_tokens, prec, device, args.reps)
            except Exception as e:  # 使えない backend など
                out(f"  {label:30s} 使えない: {type(e).__name__}: {str(e).splitlines()[0][:120]}")
                result["variants"][f"{p}/{label}"] = {"error": repr(e)[:300]}
                continue
            base_train = base_train or tr
            out(f"  {label:30s} 学習の1回 {tr:8.1f}（{tr / base_train:4.2f}倍）  推論 {inf:8.1f}")
            result["variants"][f"{p}/{label}"] = {"train_ms": tr, "inference_ms": inf}
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if device.type == "cuda":
        out(f"\nGPU のメモリの最大: {torch.cuda.max_memory_allocated(device) / 2**20:.0f} MB")
    with open(txt_path.replace(".txt", ".json"), "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    out(f"\n保存: {txt_path}")


if __name__ == "__main__":
    main()
