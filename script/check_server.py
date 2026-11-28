"""サーバーの前提の確認（docs/setup_server.md の手順1・2）。

使い方（リポジトリの直下で）:
    .venv/bin/python script/check_server.py            # 仮想環境を作ったあと
    python3 script/check_server.py --system-only       # 仮想環境を作る前（OS 側の道具だけ）

何も変更しない。結果を表示し、--out を付けると JSON にも保存する。
問題があった項目は「NG」、確認できなかった項目は「--」と表示する。
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys

results = {}


def run(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + r.stderr).strip()
        return r.returncode, out
    except FileNotFoundError:
        return None, "not found"
    except subprocess.TimeoutExpired:
        return None, "timeout"


def show(name, ok, detail):
    mark = {True: "ok", False: "NG", None: "--"}[ok]
    print(f"[{mark}] {name}: {detail}")
    results[name] = {"ok": ok, "detail": detail}


def check_system():
    print("== OS と道具")
    show("platform", None, platform.platform())
    show("nproc", None, f"{os.cpu_count()} CPU（train.py の actor は1つあたり 0.5 CPU を取る）")
    code, out = run(["free", "-h"])
    show("memory", None if code is None else True, out.splitlines()[1] if code == 0 and len(out.splitlines()) > 1 else out)
    code, out = run(["df", "-h", "."])
    show("disk (this dir)", None if code is None else True, out.splitlines()[-1] if code == 0 else out)

    code, out = run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.used,memory.total,utilization.gpu",
                     "--format=csv,noheader"])
    show("nvidia-smi", code == 0, "\n    " + out.replace("\n", "\n    ") if code == 0 else out)
    code, out = run(["nvidia-smi"])
    if code == 0:
        cuda_line = next((l for l in out.splitlines() if "CUDA Version" in l), "")
        show("driver CUDA version", True, cuda_line.strip(" |"))
        # 他の人の GPU 使用状況
        code2, procs = run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader"])
        show("GPU processes (others)", None, procs if procs else "なし")

    code, out = run(["java", "-version"])
    ok = code == 0 and any(f'version "{v}' in out or f"version \"{v}" in out for v in ["11", "17", "21", "22", "23", "24", "25"])
    show("java (11+)", ok if code is not None else False, out.splitlines()[0] if out else out)
    for tool in ["rustc", "cargo", "uv", "git"]:
        code, out = run([tool, "--version"])
        if code is None and tool in ("rustc", "cargo"):
            alt = os.path.expanduser(f"~/.cargo/bin/{tool}")
            if os.path.exists(alt):
                code, out = run([alt, "--version"])
                out += "（~/.cargo/bin にある。PATH に追加: source ~/.cargo/env）"
        show(tool, code == 0, out.splitlines()[0] if out else out)

    code, out = run(["git", "submodule", "status"])
    if code == 0:
        sub_ok = out.strip().startswith("b9c41531") or " b9c41531" in out
        show("submodule external/jsettlers", sub_ok and not out.lstrip().startswith("-"),
             out.strip() + ("" if sub_ok else "  ← b9c4153 であるべき。git submodule update --init"))
    code, out = run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    show("git branch", code == 0 and out == "stage0-env" or None, out)


def check_python():
    print("== Python と GPU")
    show("python", sys.version_info[:2] == (3, 12), sys.version.split()[0] + f" ({sys.executable})")
    try:
        import torch
    except Exception as e:
        show("torch", False, repr(e))
        return
    show("torch", torch.__version__.startswith("2.6.0"), f"{torch.__version__}, built for CUDA {torch.version.cuda}")
    show("cuda available", torch.cuda.is_available(), str(torch.cuda.is_available()))
    if torch.cuda.is_available():
        show("cudnn", True, str(torch.backends.cudnn.version()))
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            cap = torch.cuda.get_device_capability(i)
            try:
                x = torch.randn(1024, 1024, device=f"cuda:{i}")
                y = (x @ x).sum().item()
                free, total = torch.cuda.mem_get_info(i)
                ok = y == y  # NaN でない
                detail = (f"{p.name}, {p.total_memory / 2**30:.1f} GiB（空き {free / 2**30:.1f} GiB）, "
                          f"capability {cap[0]}.{cap[1]}, bf16 {'対応' if cap >= (8, 0) else '非対応 → --precision fp32（既定）'}")
            except Exception as e:
                ok, detail = False, f"{p.name}: 計算に失敗 {e!r}"
            show(f"gpu {i}", ok, detail)
        # fp16 の autocast が動くか（--precision fp16 を使う場合）
        try:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                z = torch.nn.Linear(8, 8).cuda()(torch.randn(4, 8, device="cuda"))
            show("fp16 autocast", z.dtype == torch.float16, str(z.dtype))
        except Exception as e:
            show("fp16 autocast", False, repr(e))

    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        show("onnxruntime", True, f"{ort.__version__}, providers={providers}")
        # JSettlers との評価は CPU で ONNX を動かす（run_bot.py は device="cpu"）。CUDA は任意
        import pycatan
        from importlib import resources
        model = str(resources.files("pycatan") / "main_model.onnx")
        ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        show("onnx model on CPU", True, model)
        if "CUDAExecutionProvider" in providers:
            try:
                s = ort.InferenceSession(model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
                # 任意の項目なので、使えなくても NG にしない（評価は run_bot.py で CPU に固定されている）。
                # uv.lock の onnxruntime-gpu 1.20 は cuDNN 9 の一部（libcudnn_adv）を必要とするが、
                # torch 2.6.0 の nvidia-cudnn-cu12 9.1 からは読み込めないことがある
                on_cuda = "CUDAExecutionProvider" in s.get_providers()
                show("onnx model on CUDA（任意）", True if on_cuda else None,
                     str(s.get_providers()) + ("" if on_cuda else "（CUDA は使えない。評価は CPU なので学習には影響しない）"))
            except Exception as e:
                show("onnx model on CUDA（任意）", None, f"使えない（評価は CPU なので学習には影響しない）: {e!r}")
    except Exception as e:
        show("onnxruntime / pycatan", False, repr(e))

    for name in ["numpy", "ray", "tensorboard", "msgpack", "zstandard"]:
        try:
            mod = __import__(name)
            show(name, True, getattr(mod, "__version__", "?"))
        except Exception as e:
            show(name, False, repr(e))

    try:
        import pycatan

        fmt = pycatan.PyObservationFormat()
        env = pycatan.SingleEnvironment.new(format=fmt, opponents=3, trade_activated=True)
        _, board, flat, normal, trade, _, _ = env.start()
        env.close()
        jar = os.path.exists(os.path.join(os.path.dirname(pycatan.__file__), "JSettlersServer-2.7.00.jar"))
        show("pycatan", normal.shape[0] == 374 and jar,
             f"4人の行動 {normal.shape[0]}（374 であるべき）, JSettlers の jar {'あり' if jar else 'なし'}")
    except Exception as e:
        show("pycatan", False, repr(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system-only", action="store_true", help="OS 側の道具だけ確認する（仮想環境を作る前）")
    ap.add_argument("--out", default=None, help="結果を JSON に保存するパス")
    args = ap.parse_args()
    check_system()
    if not args.system_only:
        check_python()
    ng = [k for k, v in results.items() if v["ok"] is False]
    print("== まとめ:", "すべて ok" if not ng else f"NG: {', '.join(ng)}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
    sys.exit(1 if ng else 0)


if __name__ == "__main__":
    main()
