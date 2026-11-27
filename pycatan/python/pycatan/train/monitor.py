"""学習の速さの計測（1秒あたりのステップ数、1時間あたりの対局数、GPU のメモリ、律速の推定）。

各プロセス（Actor・InferenceServer・Learner）は Reporter で「件数」と「時間の内訳」を数え、
一定間隔で Monitor（Ray のアクター）に送る。Monitor は間隔ごとに集計して、
TensorBoard（tensorboard/speed）、speed_log.csv、標準出力に書く。

時間の内訳（各プロセスの壁時計の時間のうち、何に使ったか）:
- Actor:            wait = 推論サーバーの返事を待った時間、env = 環境を進めた時間
- InferenceServer:  compute = 推論の時間、idle = 依頼が来るのを待った時間
- Learner:          compute = 更新の時間、wait = データ（棋譜）が来るのを待った時間

律速の推定（bottleneck）:
- learner がデータ待ちの割合 < 0.5 → learner（更新が追いつかない）
- それ以外（データが足りない）で、actor が推論待ちの割合 > 0.5
    - 推論サーバーの計算の割合 > 0.7 → inference（推論の計算が足りない）
    - そうでなければ → inference_latency（バッチが小さい・往復の遅れ）
- それ以外 → actor（環境を進める CPU が足りない）
"""

import csv
import os
import subprocess
import time
from collections import defaultdict


class Reporter:
    """各プロセスの中で件数と時間を数え、interval 秒ごとに Monitor へ送る。"""

    def __init__(self, monitor, source, interval=60.0, device=None):
        self.monitor = monitor
        self.source = source
        self.interval = interval
        self.device = device
        self.counts = defaultdict(float)
        self.last = time.perf_counter()

    def add(self, key, value=1.0):
        self.counts[key] += value

    def timed(self, key):
        return _Timer(self, key)

    def maybe_report(self):
        if self.monitor is None:
            return
        now = time.perf_counter()
        wall = now - self.last
        if wall < self.interval:
            return
        stats = dict(self.counts)
        stats["wall"] = wall
        stats.update(self._gpu_memory())
        self.monitor.report.remote(self.source, stats)
        self.counts.clear()
        self.last = now

    def _gpu_memory(self):
        if self.device is None or getattr(self.device, "type", None) != "cuda":
            return {}
        import torch

        out = {
            "gpu_mem_allocated_mb": torch.cuda.memory_allocated(self.device) / 2**20,
            "gpu_mem_peak_mb": torch.cuda.max_memory_allocated(self.device) / 2**20,
            "gpu_mem_reserved_mb": torch.cuda.memory_reserved(self.device) / 2**20,
        }
        torch.cuda.reset_peak_memory_stats(self.device)
        return out


class _Timer:
    def __init__(self, reporter, key):
        self.reporter = reporter
        self.key = key

    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.reporter.counts[self.key] += time.perf_counter() - self.t
        return False


def _nvidia_smi():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if r.returncode != 0:
        return []
    gpus = []
    for line in r.stdout.strip().splitlines():
        try:
            idx, used, total, util = [x.strip() for x in line.split(",")]
            gpus.append({"index": int(idx), "mem_used_mb": float(used), "mem_total_mb": float(total), "util": float(util)})
        except ValueError:
            continue
    return gpus


def _frac(num, den):
    return num / den if den > 0 else 0.0


class MonitorImpl:
    """Ray のアクターとして使う（train.py で ray.remote(MonitorImpl) する）。"""

    CSV_FIELDS = [
        "time", "elapsed_sec", "decisions_per_sec", "games_per_hour", "truncated_per_hour",
        "learner_updates_per_hour", "learner_samples_per_sec", "est_days_for_target",
        "actor_wait_frac", "actor_env_frac", "inference_compute_frac", "inference_rows_per_batch",
        "learner_compute_frac", "learner_wait_frac", "learner_gpu_peak_mb", "inference_gpu_peak_mb",
        "nvidia_smi", "bottleneck",
    ]

    def __init__(self, exp_dir, interval=60.0, target_learner_steps=160000):
        from torch.utils.tensorboard import SummaryWriter

        self.interval = interval
        self.target_learner_steps = target_learner_steps
        self.writer = SummaryWriter(log_dir=os.path.join(exp_dir, "tensorboard", "speed"))
        self.csv_path = os.path.join(exp_dir, "speed_log.csv")
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="") as f:
                csv.writer(f).writerow(self.CSV_FIELDS)
        self.start = time.time()
        self.last_flush = time.time()
        self.step = 0
        self.pending = defaultdict(list)  # source の種類 -> その間隔に届いた報告

    def report(self, source, stats):
        kind = source.split(":")[0]  # "actor:3" -> "actor"
        self.pending[kind].append(stats)
        if time.time() - self.last_flush >= self.interval:
            self.flush()

    def flush(self):
        now = time.time()
        if not self.pending:
            return None  # この区間に報告が1件もない（終了時の最後の flush など）
        span = max(now - self.last_flush, 1e-6)
        self.last_flush = now
        p, self.pending = self.pending, defaultdict(list)

        def total(kind, key):
            return sum(s.get(key, 0.0) for s in p.get(kind, []))

        def peak(kind, key):
            vals = [s[key] for s in p.get(kind, []) if key in s]
            return max(vals) if vals else None

        m = {}
        m["decisions_per_sec"] = total("actor", "decisions") / span
        m["games_per_hour"] = total("actor", "games") / span * 3600
        m["truncated_per_hour"] = total("actor", "truncated") / span * 3600
        updates_per_hour = total("learner", "updates") / span * 3600
        m["learner_updates_per_hour"] = updates_per_hour
        m["learner_samples_per_sec"] = total("learner", "samples") / span
        m["est_days_for_target"] = (self.target_learner_steps / updates_per_hour / 24) if updates_per_hour > 0 else None
        m["actor_wait_frac"] = _frac(total("actor", "t_wait"), total("actor", "wall"))
        m["actor_env_frac"] = _frac(total("actor", "t_env"), total("actor", "wall"))
        m["inference_compute_frac"] = _frac(total("inference", "t_compute"), total("inference", "wall"))
        m["inference_rows_per_batch"] = _frac(total("inference", "rows"), total("inference", "batches"))
        m["learner_compute_frac"] = _frac(total("learner", "t_compute"), total("learner", "wall"))
        m["learner_wait_frac"] = _frac(total("learner", "t_wait"), total("learner", "wall"))
        m["learner_gpu_peak_mb"] = peak("learner", "gpu_mem_peak_mb")
        m["inference_gpu_peak_mb"] = peak("inference", "gpu_mem_peak_mb")
        gpus = _nvidia_smi()
        m["nvidia_smi"] = ";".join(f"gpu{g['index']}:{g['mem_used_mb']:.0f}/{g['mem_total_mb']:.0f}MB,{g['util']:.0f}%" for g in gpus)

        if not p.get("learner"):
            bottleneck = "unknown"
        elif m["learner_wait_frac"] < 0.5:
            bottleneck = "learner"
        elif m["actor_wait_frac"] > 0.5:
            bottleneck = "inference" if m["inference_compute_frac"] > 0.7 else "inference_latency"
        else:
            bottleneck = "actor"
        m["bottleneck"] = bottleneck

        for k, v in m.items():
            if isinstance(v, (int, float)) and v is not None:
                self.writer.add_scalar(f"Speed/{k}", v, self.step)
        for g in gpus:
            self.writer.add_scalar(f"GPU/gpu{g['index']}_mem_used_mb", g["mem_used_mb"], self.step)
            self.writer.add_scalar(f"GPU/gpu{g['index']}_util", g["util"], self.step)
        self.writer.flush()

        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_sec": round(now - self.start, 1), **m}
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow([row.get(k) for k in self.CSV_FIELDS])

        est = f"{m['est_days_for_target']:.1f}d" if m["est_days_for_target"] else "-"
        print(
            f"[Speed] {m['decisions_per_sec']:.0f} steps/s, {m['games_per_hour']:.0f} games/h, "
            f"{updates_per_hour:.0f} updates/h (est {est} for {self.target_learner_steps}), "
            f"actor wait {m['actor_wait_frac']:.2f}, inference busy {m['inference_compute_frac']:.2f} "
            f"({m['inference_rows_per_batch']:.0f} rows/batch), learner busy {m['learner_compute_frac']:.2f}, "
            f"bottleneck={bottleneck}" + (f", {m['nvidia_smi']}" if m["nvidia_smi"] else ""),
            flush=True,
        )
        self.step += 1
        return m
