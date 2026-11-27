# 研究室サーバーでの環境構築と確認

本番の学習と評価は研究室サーバー（Linux、RTX 2080 Ti 11GB ×4）で行う。Mac 側の手順は [setup_mac.md](setup_mac.md)。
仮想環境（`.venv`）はサーバーで新しく作り、Mac のものは使わない。

この手順はまだサーバーで通していない（2026-11-27 時点）。詰まったら、推測で回避策を重ねず、エラーの全文を残して相談する。

## 0. 全体の流れ

1. 前提の確認（ドライバ・CUDA・CPU・メモリ・Java・Rust・uv）
2. 取得と仮想環境（`uv sync --frozen`）
3. 確認（CLAUDE.md 2.6 の 1〜7。Mac と同じ）
4. Xdim の交易なしを短時間（1〜2時間）回して速さを測り、1本の学習にかかる日数を見積もる（2.6 の 8）
5. 3人戦の短い学習（2.6 の 9）

## 1. 前提の確認

まず OS 側の道具を確認する（仮想環境を作る前なので、システムの python3 で動かす）：

```bash
python3 script/check_server.py --system-only
```

個別に見るときのコマンド：

```bash
nvidia-smi                 # ドライバのバージョン、CUDA Version、他の人の GPU の使用状況
nproc                      # CPU のコア数（並列の対局数の上限を決める）
free -h                    # メモリ
java -version              # 11 以上（ビルドのたびに JSettlers を Gradle でビルドする）
rustc --version            # stable（README では 1.91 以上）
uv --version
```

### CUDA とドライバ

- `uv.lock` の torch は 2.6.0（PyPI の既定の版で、CUDA 12.4 用）。CUDA の実行ライブラリ（nvidia-*-cu12）は pip のパッケージとして入るので、サーバーに CUDA Toolkit が無くても動く。必要なのは**ドライバ**だけ
- ドライバは CUDA 12.x に対応している必要がある。目安は `nvidia-smi` の右上の `CUDA Version` が 12.4 以上。12.0〜12.3 でも多くの場合は動く（CUDA の互換性の仕組みによる）が、動かなければドライバの更新が必要（管理者に相談）
- RTX 2080 Ti（Turing、compute capability 7.5）は torch 2.6.0 の CUDA 12.4 版で使える。**bf16 は使えない**ので、精度は既定の `--precision fp32` のままにする

### 他の人の GPU の使用状況

- `nvidia-smi` の下の表（Processes）で、使われている GPU を確認する
- 使う GPU を決めたら、実行するときに `CUDA_VISIBLE_DEVICES=2,3` のように指定する（Ray はこの中から割り当てる）

## 2. 取得と仮想環境

```bash
git clone --recurse-submodules https://github.com/OguroHayato/rust-catan-rl.git
cd rust-catan-rl
git switch stage0-env
git submodule update --init --recursive
git submodule status       # b9c41531... external/jsettlers（行頭が - なら未取得）
```

仮想環境とビルド。**`uv` のコマンドには必ず `--frozen` を付ける**（理由は下）：

```bash
export UV_FROZEN=1                         # 以後の uv sync / uv run がすべて --frozen になる
uv sync --frozen                           # uv.lock の版で .venv を作る（torch 2.6.0 など）
uv run --frozen maturin develop --release  # Rust の拡張をリリース版でビルド（初回は Gradle の取得で数分）
```

- **`--frozen` が必要な理由**：`uv.lock` が `pyproject.toml` より古い。`pyproject.toml` では torch などの学習用パッケージが追加の依存（`[train]`）になっているが、`uv.lock` では通常の依存として固定されている。`--frozen` を付けずに `uv sync` すると、ロックファイルが作り直されて版が変わったり、torch が入らなかったりする恐れがある
- `uv.lock` には TensorRT（tensorrt、torch-tensorrt）も入っていて、取得が数 GB ある。`train.py` は TensorRT を使わないので、入らない・遅いときは除いてよい：
  `uv sync --frozen --no-install-package torch-tensorrt --no-install-package tensorrt --no-install-package tensorrt-cu12 --no-install-package tensorrt-cu12-bindings --no-install-package tensorrt-cu12-libs`
- Rust のコードを変えたら（`git pull` で変わったときも）`uv run --frozen maturin develop --release` を再実行する

Python 側を含めて確認する：

```bash
.venv/bin/python script/check_server.py --out server_check.json
```

`NG` が無ければよい。GPU ごとに名前・メモリ・空きメモリ・bf16 の対応が出る。`onnx model on CUDA（任意）` は使えなくてもよい（JSettlers との評価は CPU で ONNX を動かすため）。

## 3. 確認（2.6 の 1〜7）

Mac と同じ。詳しい見方は [setup_mac.md](setup_mac.md) の「4. 確認」を参照。

```bash
.venv/bin/python -c "import pycatan, torch; print('ok', torch.__version__, torch.cuda.is_available())"
cargo test 2>&1 | grep "test result"
.venv/bin/python script/check_env.py all --games 100
.venv/bin/python script/train.py --smoke --trade_deactivated
.venv/bin/python script/run_parallel_experiment.py --workers 1 --games 3 --cpu --id check7 --result_dir results
```

GPU を使った試運転（`--smoke` は GPU の割り当てを 0 にするので、既定値の 1.0 とは違う値を明示して上書きする）：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python script/train.py --smoke --trade_deactivated --gpu_inference_server 0.5 --gpu_learner 0.5
```

## 4. 速さの計測と日数の見積もり（2.6 の 8）

Xdim の交易なしを 1〜2時間回す。例（GPU 2枚、推論サーバーと learner に1枚ずつ）：

```bash
CUDA_VISIBLE_DEVICES=0,1 timeout 2h .venv/bin/python script/train.py \
  --trade_deactivated --use_archive --seed 1 \
  --experiment_name xdim_notrade_speed \
  --num_actors 24
```

- `--num_actors`：actor は1つあたり 0.5 CPU を取る。目安は `2 × (nproc − 4)` 以下（残りは推論サーバー・learner・evaluator など）。CPU が足りないと、Ray は足りない actor を待たせたまま進む
- `--num_envs`（既定 128）は actor 1つあたりの並列の対局数。メモリが足りなければ減らす
- evaluator は既定で CPU で動く（`--gpu_evaluator 0`）。速さだけ測るなら `--no_eval` でもよい
- 精度は既定の fp32。`run_info.json` に GPU 名・ドライバ・CUDA・コミットなどが残る
- 終わったあと Ray のプロセスが残っていたら `.venv/bin/ray stop`

結果の見方（`experiments/xdim_notrade_speed/`）：

| ファイル | 中身 |
|---|---|
| `speed_log.csv` | 60秒ごとの速さ。`decisions_per_sec`（1秒あたりのステップ数）、`games_per_hour`、`learner_updates_per_hour`、`est_days_for_target`（その速さで learner が 160000 回更新するのにかかる日数）、`learner_gpu_peak_mb`・`inference_gpu_peak_mb`、`nvidia_smi`（GPU ごとのメモリと使用率）、`bottleneck` |
| `tensorboard/speed`、`tensorboard/learner` | 同じ内容のグラフと損失 |
| 標準出力の `[Speed]` の行 | 60秒ごとの要約 |

- 立ち上がり直後は遅いので、最後の30分ほどの `est_days_for_target` の平均で見積もる
- `bottleneck` の意味：`learner`（更新が追いつかない）、`inference`（推論の計算が足りない）、`inference_latency`（バッチが小さい・往復の遅れ）、`actor`（環境を進める CPU が足りない）。`actor` なら `--num_actors` を増やす、`learner` なら learner の GPU やバッチを見直す、など
- **要確認**：CLAUDE.md の「1本の学習（16万ステップ）」を learner の更新回数として見積もっている（`--target_learner_steps 160000`）。違う意味なら `--target_learner_steps` を変える（学習は止まらない。見積もりにだけ使う）

## 5. 3人戦の短い学習（2.6 の 9）

```bash
CUDA_VISIBLE_DEVICES=0,1 timeout 30m .venv/bin/python script/train.py \
  --trade_deactivated --use_archive --seed 1 --num_players 3 \
  --experiment_name xdim_notrade_p3_short --num_actors 24
```

- Mac では 2・3・4人戦（アーカイブあり・なし）の試運転が通っている
- `train_log.csv` に行が増え続け、エラーで止まらなければよい

## 6. よくある失敗

| 症状 | 原因と対処 |
|---|---|
| `torch.cuda.is_available()` が False | ドライバが古い（CUDA 12.x 非対応）か、GPU が見えていない（`CUDA_VISIBLE_DEVICES` の指定ミス）。`nvidia-smi` が動くか、`CUDA Version` を確認 |
| `CUDA error: no kernel image is available` | torch の版と GPU が合っていない。`uv.lock` の torch 2.6.0 以外が入っていないか（`--frozen` を付け忘れて版が変わった）を確認 |
| `uv sync` で torch の版が変わった・torch が入らない | `--frozen` を付け忘れた。`.venv` を消して `uv sync --frozen` からやり直す |
| ビルドで `Failed to execute gradlew.` | `external/jsettlers` が空（`git submodule update --init`）か、Java が無い（`java -version`） |
| ビルドで Gradle の取得に失敗する（`Could not resolve` や接続のタイムアウト） | サーバーから外部（services.gradle.org、Maven Central）に接続できない。プロキシが必要なら `~/.gradle/gradle.properties` に `systemProp.https.proxyHost` などを書く。外部に一切出られない場合は相談（`pycatan/build.rs` はビルドのたびに Gradle を実行するため） |
| `cargo: command not found` | `source "$HOME/.cargo/env"`、または rustup で Rust を入れる |
| 学習が始まらず止まる | Ray が GPU や CPU の空きを待っている。`CUDA_VISIBLE_DEVICES` の GPU の数と `--gpu_*` の合計、`--num_actors` と `nproc` を確認 |
| GPU のメモリ不足（`CUDA out of memory`） | 他の人が使っていないか確認し、`--num_envs`、`--batch_size`、`--inference_batch_size` を減らす |
| `bf16` 関係のエラー・極端に遅い | 2080 Ti は bf16 非対応。`--precision fp32`（既定）にする |
| Ray の一時ファイルでディスクが埋まる | `~/ray_temp` に作られる。終わった実験のものは消してよい |
| `Port(s) already in use` と出る、または JSettlers との対局が始まらず止まる | 指定したポートを他のプロセスが使っている。`--start_port` を変える（`--workers` の数だけ連番のポートを使う）。使用中のポートは `lsof -nP -iTCP:<port> -sTCP:LISTEN`（Linux なら `ss -ltnp`）で確認 |
