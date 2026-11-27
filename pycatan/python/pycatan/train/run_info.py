"""実験の記録（コードの版・計算機・シードなど）を実験フォルダに書き出す。

run_info.json に書くもの:
- git: コミットのハッシュ、ブランチ、未コミットの差分の有無と、変更・未追跡のファイル、
  サブモジュール（JSettlers）のコミット
- 実行: コマンドライン、開始時刻、シード、精度
- 計算機: ホスト名、OS、CPU のコア数、メモリ、GPU の名前とメモリ、ドライバ、CUDA、cuDNN
- パッケージ: Python、torch、numpy、ray、onnx、onnxruntime など

未コミットの差分があるときは、その内容を git_diff.patch として同じフォルダに保存する
（どのコードで回したかを後から再現できるように）。
"""

import datetime
import json
import os
import platform
import socket
import subprocess
import sys
from importlib import metadata


def _run(cmd, cwd=None, strip=True):
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            return None
        # git status --porcelain は行頭の空白に意味があるので、末尾だけ削る
        return r.stdout.strip() if strip else r.stdout.rstrip("\n")
    except (OSError, subprocess.SubprocessError):
        return None


def _git_info(repo_dir):
    if _run(["git", "rev-parse", "--is-inside-work-tree"], cwd=repo_dir) != "true":
        return {"available": False}
    status = _run(["git", "status", "--porcelain"], cwd=repo_dir, strip=False) or ""
    changed = [l[3:] for l in status.splitlines() if not l.startswith("??")]
    untracked = [l[3:] for l in status.splitlines() if l.startswith("??")]
    submodules = {}
    for line in (_run(["git", "submodule", "status"], cwd=repo_dir, strip=False) or "").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            # 行頭の記号: ' ' 一致、'+' 登録と違うコミット、'-' 未取得
            flag = line[0] if line[0] in "+-U" else " "
            submodules[parts[1]] = {"commit": parts[0].lstrip("+-U"), "matches_registered": flag == " "}
    return {
        "available": True,
        "commit": _run(["git", "rev-parse", "HEAD"], cwd=repo_dir),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_dir),
        "dirty": len(changed) > 0,  # 追跡中のファイルに未コミットの変更があるか
        "changed_files": changed,
        "untracked_files": untracked,
        "submodules": submodules,
        "remote_origin": _run(["git", "remote", "get-url", "origin"], cwd=repo_dir),
    }


def _package_versions(names):
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def _machine_info():
    info = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
    }
    try:
        info["memory_total_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        info["memory_total_gb"] = None
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        info["cudnn"] = torch.backends.cudnn.version() if torch.cuda.is_available() else None
        info["mps_available"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        if torch.cuda.is_available():
            info["gpus"] = [
                {
                    "index": i,
                    "name": torch.cuda.get_device_name(i),
                    "memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 1),
                    "capability": ".".join(map(str, torch.cuda.get_device_capability(i))),
                    "bf16_supported": torch.cuda.get_device_capability(i) >= (8, 0),
                }
                for i in range(torch.cuda.device_count())
            ]
        else:
            info["gpus"] = []
    except Exception as e:  # torch が無い・壊れている場合も記録は残す
        info["torch_error"] = repr(e)
    info["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    smi = _run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader"])
    info["nvidia_smi"] = smi.splitlines() if smi else None
    return info


def collect_run_info(repo_dir, args_dict):
    return {
        "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": [sys.executable] + sys.argv,
        "cwd": os.getcwd(),
        "seed": args_dict.get("seed"),
        "precision": args_dict.get("precision"),
        "git": _git_info(repo_dir),
        "machine": _machine_info(),
        "packages": _package_versions(
            ["pycatan", "torch", "numpy", "ray", "onnx", "onnxruntime", "onnxruntime-gpu",
             "tensorboard", "msgpack", "zstandard", "maturin"]
        ),
    }


def save_run_info(exp_dir, repo_dir, args_dict, filename="run_info.json"):
    """run_info を書き出し、未コミットの差分があれば git_diff.patch も保存する。書いたパスを返す。"""
    info = collect_run_info(repo_dir, args_dict)
    path = os.path.join(exp_dir, filename)
    with open(path, "w") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    if info["git"].get("dirty"):
        diff = _run(["git", "diff", "HEAD"], cwd=repo_dir)
        if diff:
            stem = os.path.splitext(filename)[0].replace("run_info", "git_diff")
            with open(os.path.join(exp_dir, stem + ".patch"), "w") as f:
                f.write(diff + "\n")
    return path, info
