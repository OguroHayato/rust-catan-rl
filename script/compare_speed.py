"""実験ごとの速さ（experiments/<名前>/speed_log.csv）を、最後の30分の平均で並べて比べる。

    python3 script/compare_speed.py                      # 既定の実験のうち、あるものを全部
    python3 script/compare_speed.py xdim_notrade_speed gt_notrade_speed_v2

標準ライブラリだけで動くので、サーバーのホスト側（コンテナの外）でも実行できる。
"""

import csv
import math
import os
import sys

DEFAULT = ["xdim_notrade_speed", "gt_notrade_speed", "gt_notrade_speed_fp16", "gt_notrade_speed_v2"]
COLS = [
    "decisions_per_sec", "games_per_hour", "learner_updates_per_hour", "est_days_for_target",
    "inference_compute_frac", "learner_compute_frac", "learner_gpu_peak_mb", "inference_gpu_peak_mb",
]
WINDOW_SEC = 1800


def summary(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    t = float(rows[-1]["elapsed_sec"])
    window = [r for r in rows if float(r["elapsed_sec"]) >= t - WINDOW_SEC]
    out = {"minutes": round(t / 60)}
    for k in COLS:
        values = []
        for r in window:
            try:
                v = float(r.get(k, ""))
            except ValueError:
                continue
            if math.isfinite(v):
                values.append(v)
        out[k] = round(sum(values) / len(values), 3) if values else None
    return out


def main(names):
    found = []
    for n in names:
        path = os.path.join("experiments", n, "speed_log.csv")
        s = summary(path) if os.path.exists(path) else None
        if s is None:
            print(f"（{n}: speed_log.csv が無いか空）")
        else:
            found.append((n, s))
    if not found:
        return
    print(f"{'':26}" + "".join(f"{n[-14:]:>16}" for n, _ in found))
    for k in ["minutes"] + COLS:
        print(f"{k:26}" + "".join(f"{str(s[k]):>16}" for _, s in found))


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT)
