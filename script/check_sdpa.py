"""GT の注意で、速い計算（SDPA の EFFICIENT_ATTENTION）が使えない理由を調べる。

profile_gt.py では、バイアス付きの注意で EFFICIENT_ATTENTION が「No available kernel」になり、
遅い MATH（bmm＋softmax）で動いていた。一方、バイアスなしの fp16 は学習が 0.42倍の時間だった。
そこで、GT と同じ形（B 局面、4ヘッド、ヘッドの次元 16、L=150）の q・k・v とバイアスで、
条件を1つずつ変えて EFFICIENT_ATTENTION が動くか、動いたら MATH より速いかを確かめる。

    CUDA_VISIBLE_DEVICES=2 python script/check_sdpa.py

変える条件：
  - 精度：fp32 / fp16（q・k・v）
  - バイアスの型：q と同じ / fp32 のまま（autocast の中ではバイアスが fp32 で残りうる）
  - 長さ L：150（今）/ 152・160（8・16 の倍数に埋めたとき）
  - バイアスに勾配が要るか（学習では要る）
動かなかったときは、PyTorch が出す「なぜ使わなかったか」の警告をそのまま表示する。
"""

import argparse
import time
import warnings

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def run(backend, q, k, v, bias, train):
    with sdpa_kernel([backend]):
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        if train:
            out.float().sum().backward()
    return out


def timed(backend, q, k, v, bias, train, reps):
    for _ in range(3):
        run(backend, q, k, v, bias, train)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        run(backend, q, k, v, bias, train)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000


def make(B, H, L, dh, dtype, bias_dtype, bias_grad, train, device):
    g = torch.Generator(device=device).manual_seed(0)
    q, k, v = (torch.randn(B, H, L, dh, device=device, dtype=dtype, generator=g).requires_grad_(train) for _ in range(3))
    bias = None
    if bias_dtype is not None:
        bias = torch.randn(B, H, L, L, device=device, dtype=bias_dtype, generator=g)
        bias[:, :, :, -2:] = float("-inf")  # 空きの席のように、いくつかのキーを隠す
        bias.requires_grad_(bias_grad)
    return q, k, v, bias


def describe(t):
    return f"{str(t.dtype).replace('torch.', '')} {tuple(t.shape)} stride={t.stride()} contiguous={t.is_contiguous()}"


def try_efficient(q, k, v, bias):
    """EFFICIENT を強制して順伝播＋逆伝播。動けば '動く'、動かなければ PyTorch の警告（理由）。"""
    q, k, v = (t.detach().requires_grad_(True) for t in (q, k, v))
    bias = bias.detach().requires_grad_(bias.requires_grad) if bias is not None else None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            run(SDPBackend.EFFICIENT_ATTENTION, q, k, v, bias, True)
            return "動く"
        except RuntimeError as e:
            msgs = [str(w.message).replace("\n", " ") for w in caught] or [str(e).splitlines()[0]]
            return "使えない: " + " / ".join(m[:200] for m in msgs[:4])


def check_model(batch):
    """GT のモデルの中で実際に SDPA に渡している q・k・v・バイアスを、fp16 の autocast の中で取り出し、
    そのまま／contiguous にしたものなどで EFFICIENT が動くかを調べる（単体の check では動くのに、
    profile_gt.py ではモデルの中で「使えない」になったため）。"""
    from pycatan.train import gt_model

    captured = []
    original = F.scaled_dot_product_attention

    def spy(q, k, v, attn_mask=None, **kw):
        if not captured:
            captured.append((q, k, v, attn_mask, torch.is_autocast_enabled("cuda")))
        return original(q, k, v, attn_mask=attn_mask, **kw)

    model = gt_model.CatanGTModel({"num_players": 4}).cuda().train()
    tokens = torch.zeros(batch, gt_model.N_TOKENS, gt_model.N_FEATURES, device="cuda")
    tokens[:, gt_model.S0:gt_model.S0 + 4, 0] = 1
    tokens[:, gt_model.V0:gt_model.E0, 0] = -1  # 頂点・辺は持ち主なし
    tokens[:, gt_model.E0:gt_model.S0, 0] = -1
    gt_model.F.scaled_dot_product_attention = spy
    try:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            layout = gt_model.attention_layout(tokens.device)
            logits, win, _ = model(tokens)
    finally:
        gt_model.F.scaled_dot_product_attention = original
    q, k, v, bias, autocast_on = captured[0]
    print(f"\n== モデルの中の SDPA（fp16 の autocast、{batch}局面）")
    print(f"  attention_layout: {layout}  autocast: {autocast_on}")
    for name, t in (("q", q), ("k", k), ("v", v), ("bias", bias)):
        print(f"  {name:5}{describe(t)}  requires_grad={t.requires_grad}")
    print(f"  {'そのまま':28}{try_efficient(q, k, v, bias)}")
    print(f"  {'q・k・v を contiguous':28}{try_efficient(q.contiguous(), k.contiguous(), v.contiguous(), bias)}")
    print(f"  {'bias を contiguous':28}{try_efficient(q, k, v, bias.contiguous())}")
    print(f"  {'両方 contiguous':28}{try_efficient(q.contiguous(), k.contiguous(), v.contiguous(), bias.contiguous())}")
    print(f"  {'bias の勾配なし':28}{try_efficient(q, k, v, bias.detach())}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--model", action="store_true", help="GT のモデルの中の SDPA の入力だけを調べる")
    args = p.parse_args()
    device = "cuda"
    if args.model:
        print(f"{torch.cuda.get_device_name()}  torch {torch.__version__}")
        check_model(args.batch)
        return
    print(f"{torch.cuda.get_device_name()}  torch {torch.__version__}  B={args.batch} H=4 dh=16")
    print(f"{'精度':6}{'バイアス':10}{'L':>5}{'勾配':>5}  {'EFFICIENT':>12}{'MATH':>10}  理由（動かなかったとき）")

    cases = []
    for dtype in (torch.float32, torch.float16):
        for bias_kind in ("なし", "同じ型", "fp32"):
            for L in (150, 152, 160):
                for bias_grad in ((False, True) if bias_kind != "なし" else (False,)):
                    cases.append((dtype, bias_kind, L, bias_grad))

    for dtype, bias_kind, L, bias_grad in cases:
        bias_dtype = {"なし": None, "同じ型": dtype, "fp32": torch.float32}[bias_kind]
        name = "fp32" if dtype == torch.float32 else "fp16"
        tensors = make(args.batch, 4, L, 16, dtype, bias_dtype, bias_grad, True, device)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                eff = f"{timed(SDPBackend.EFFICIENT_ATTENTION, *tensors, True, args.reps):9.1f}ms"
                reason = ""
            except RuntimeError as e:
                eff = "使えない"
                msgs = [str(w.message).replace("\n", " ") for w in caught] or [str(e).splitlines()[0]]
                reason = " / ".join(m[:160] for m in msgs[:3])
        tensors = make(args.batch, 4, L, 16, dtype, bias_dtype, bias_grad, True, device)
        math = f"{timed(SDPBackend.MATH, *tensors, True, args.reps):7.1f}ms"
        print(f"{name:6}{bias_kind:10}{L:>5}{'要' if bias_grad else '不要':>5}  {eff:>12}{math:>10}  {reason}")
        torch.cuda.empty_cache()

    print("\n時間は、1層の注意の順伝播＋逆伝播（GT-base は4層）。")


if __name__ == "__main__":
    main()
