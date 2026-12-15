"""自己対戦（同じモデル4体、Rust のエンジン）を回して、振る舞いの分析用の記録を取る。

    # 論文の公開モデル（HTA）。交易あり
    python script/record_selfplay.py --name hta_trade --trade --games 1000
    # 同じ重みで交易を止める
    python script/record_selfplay.py --name hta_notrade --games 1000
    # 自分で学習したモデル（先に script/export_onnx.py で ONNX にする）
    python script/record_selfplay.py --name gt_notrade --main_model exports/gt_xxx/main_model.onnx --games 1000

記録は results/selfplay/<name>/ に、meta.json（条件）と records_*.msgpack.zst（shard_size 局ずつ）。
--workers を2以上にすると、別々のプロセスで回して <name>/w0, w1, ... に分けて保存する（シードも別）。
記録の中身と読み方は docs/selfplay_records.md。モデルは CPU（onnxruntime）で動かすので GPU は使わない。
"""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib import resources

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git_info():
    def run(*cmd):
        try:
            return subprocess.run(cmd, cwd=REPO_DIR, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None
    return {"commit": run("git", "rev-parse", "HEAD"), "dirty": bool(run("git", "status", "--porcelain"))}


def worker(args, index, out_dir, games, seed):
    from pycatan import selfplay

    threads = max(1, (os.cpu_count() or 1) // args.workers) if args.workers > 1 else None
    agent = selfplay.Agent(args.main_model, args.trade_model, trade=args.trade, sample=args.sample,
                           num_players=args.num_players, seed=seed, threads=threads, two_stage=args.two_stage)
    meta = {"name": args.name, "worker": index, "argv": sys.argv, "git": git_info()}
    log = print if index == 0 else None
    return selfplay.run_selfplay(agent, out_dir, games=games, num_envs=args.num_envs, num_players=args.num_players,
                                 trade=args.trade, seed=seed, max_steps=args.max_steps,
                                 shard_size=args.shard_size, meta=meta, log=log)


def main():
    root = resources.files("pycatan")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="記録の名前（results/selfplay/<name> に保存）")
    ap.add_argument("--main_model", default=str(root / "main_model.onnx"), help="方策のモデル（ONNX）。既定は論文の公開モデル")
    ap.add_argument("--trade_model", default=str(root / "trade_model.onnx"), help="交易のモデル（--trade のときだけ使う）")
    ap.add_argument("--trade", action="store_true", help="交易ありの卓にし、HTA と同じ一手読みで交易する")
    ap.add_argument("--two_stage", action="store_true",
                    help="交易を PPO の手として2段で選ぶモデル（Xdim-B・GT-B）。--trade と一緒に使う。--trade_model は使わない")
    ap.add_argument("--sample", action="store_true", help="確率どおりに手を選ぶ（既定は論文の評価と同じく一番高い手）")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--num_envs", type=int, default=32, help="1プロセスで同時に進める対局の数")
    ap.add_argument("--workers", type=int, default=1, help="プロセスの数")
    ap.add_argument("--num_players", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0, help="盤面・手番の順・サイコロのシード（ワーカーごとに seed*1000+番号）")
    ap.add_argument("--max_steps", type=int, default=3000, help="この手数で打ち切り（学習中の評価と同じ）")
    ap.add_argument("--shard_size", type=int, default=1000, help="1つのファイルに入れる局の数")
    ap.add_argument("--out_root", default=os.path.join(REPO_DIR, "results", "selfplay"))
    args = ap.parse_args()
    if args.two_stage and not args.trade:
        ap.error("--two_stage は --trade と一緒に使う")

    out = os.path.join(args.out_root, args.name)
    if os.path.exists(out) and os.listdir(out):
        sys.exit(f"{out} はすでにある。別の --name にするか、消してから回す")
    if args.workers == 1:
        print(worker(args, 0, out, args.games, args.seed))
        return
    per = [args.games // args.workers + (1 if i < args.games % args.workers else 0) for i in range(args.workers)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(worker, args, i, os.path.join(out, f"w{i}"), per[i], args.seed * 1000 + i)
                   for i in range(args.workers) if per[i] > 0]
        results = [f.result() for f in futures]
    total = {k: sum(r[k] for r in results) for k in ("games", "truncated", "steps")}
    print(f"合計 {total}、最も遅いワーカー {max(r['elapsed_sec'] for r in results):.0f} 秒 → {out}")


if __name__ == "__main__":
    main()
