# 研究室サーバーでの環境構築と確認（Docker）

本番の学習と評価は研究室サーバー hades（Ubuntu 24.04、RTX 2080 Ti 11GB ×4、CPU 24、メモリ 125GB）で行う。Mac 側の手順は [setup_mac.md](setup_mac.md)。

研究室の決まりで、サーバーでは **Docker のコンテナの中で動かす**。このリポジトリには、そのためのファイルがある：

| ファイル | 中身 |
|---|---|
| `docker/Dockerfile` | CUDA の base イメージに、Python 3.12.13（uv）、Rust 1.91.1、Java 17、uv 0.11.28 を入れる。torch などはイメージに入れない |
| `docker/compose.yml` | リポジトリ全体を `/work` にマウント、GPU をすべて見せる、`/dev/shm` を 16GB（Ray 用） |
| `Makefile`（直下） | `make init`・`setup`・`in`・`check`・`run`・`ps`・`stop`・`down` |

この手順はまだサーバーで通していない（2026-11-28 時点）。詰まったら、推測で回避策を重ねず、エラーの全文を残して相談する。

## 0. 全体の流れ

1. 前提の確認（済み、2026-11-28）
2. 取得、イメージの作成、仮想環境（`make init` → `make setup`）
3. 確認（CLAUDE.md 2.6 の 1〜7。Mac と同じ）
4. Xdim の交易なしを1〜2時間回して速さを測り、1本の学習にかかる日数を見積もる（2.6 の 8）
5. 3人戦の短い学習（2.6 の 9）

## 1. 前提の確認（済み）

2026-11-28 に確認した結果：

| 項目 | 結果 |
|---|---|
| ドライバ | 570.133.07、CUDA Version 12.8（torch 2.6.0 の CUDA 12.4 版が動く） |
| コンテナから GPU が見えるか | `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi` で 4枚とも見えた |
| CPU・メモリ・ディスク | 24・125GB（空き 82GB）・空き 935GB |
| docker | sudo なしで使える |

- 他の人の GPU の使い方は `nvidia-smi` の下の表（Processes）か、netdata のページ（要 VPN）で見る
- GPU は4枚とも、日数の制限なく使ってよい見込み（2026-11-28 時点の認識。正式な決まりは未確認）。使う前に、他の人が使っていないかは毎回確認する
- 2080 Ti（compute capability 7.5）は **bf16 非対応**。精度は既定の `--precision fp32` のままにする

## 2. 取得、イメージ、仮想環境

サーバーに SSH で入り、ホームの下で：

```bash
git clone --recurse-submodules https://github.com/OguroHayato/rust-catan-rl.git
cd rust-catan-rl
git switch stage0-env
git submodule update --init --recursive
git submodule status       # b9c41531... external/jsettlers（行頭が - なら未取得）
```

イメージを作ってコンテナを起動する（初回は数分）：

```bash
make init
```

コンテナの中に `.venv` を作り、Rust の拡張をリリース版でビルドする（初回は torch・CUDA のライブラリと Gradle の取得で10分以上かかることがある）：

```bash
make setup
```

`make setup` がしていること：

- `uv sync --frozen`：`uv.lock` の版で `/work/.venv`（ホストから見るとリポジトリの `.venv`）を作る。TensorRT は `train.py` で使わず数 GB あるので除く
  - **`--frozen` が必要な理由**：`uv.lock` が `pyproject.toml` より古い。`pyproject.toml` では torch などが追加の依存（`[train]`）だが、`uv.lock` では通常の依存として固定されている。`--frozen` を付けないとロックファイルが作り直されて版が変わる恐れがある。コンテナの中では環境変数 `UV_FROZEN=1` も設定してある
- `maturin develop --release --uv`：Rust の拡張をリリース版でビルドして `.venv` に入れる。ビルドのたびに JSettlers も Gradle でビルドされる

Rust のコードを変えたら（`git pull` で変わったときも）`make setup` を再実行する。Python のコードだけなら不要。

### コンテナの中の環境

- `make in` でコンテナに入る。利用者はホストと同じ UID の `dev` なので、作ったファイルはホストの自分の持ち物になる
- `PATH` の先頭が `/work/.venv/bin` なので、`python` が `.venv` の Python になる（`.venv/bin/python` と書いても同じ）
- キャッシュ（uv、Gradle）は `/work/.cache` にあるので、`make down` してコンテナを作り直しても、torch などを取り直さない
- コンテナの中のポート（JSettlers の 8880〜）は、ホストや他の人のコンテナとはぶつからない（ポートを外に出していないため）
- イメージを作り直した（`docker/Dockerfile` を変えた）ら、`.venv` も作り直す：`rm -rf .venv && make setup`

Python 側を含めて確認する：

```bash
make check
```

`NG` が無ければよい（結果は `server_check.json` にも残る）。GPU ごとに名前・メモリ・空きメモリ・bf16 の対応が出る。`onnx model on CUDA（任意）` は使えなくてもよい（JSettlers との評価は CPU で ONNX を動かすため）。

## 3. 確認（2.6 の 1〜7）

`make in` でコンテナに入って、Mac と同じコマンドを上から順に流す。詳しい見方は [setup_mac.md](setup_mac.md) の「4. 確認」を参照。

```bash
python -c "import pycatan, torch; print('ok', torch.__version__, torch.cuda.is_available())"
```

```bash
cargo test 2>&1 | grep "test result"
```

```bash
python script/check_env.py all --games 100
```

```bash
python script/train.py --smoke --trade_deactivated
```

```bash
python script/run_parallel_experiment.py --workers 1 --games 3 --cpu --id check7 --result_dir results
```

GPU を使った試運転（`--smoke` は GPU の割り当てを 0 にするので、既定値の 1.0 とは違う値を明示して上書きする）：

```bash
CUDA_VISIBLE_DEVICES=0 python script/train.py --smoke --trade_deactivated --gpu_inference_server 0.5 --gpu_learner 0.5
```

## 4. 速さの計測と日数の見積もり（2.6 の 8）

長い学習は、SSH が切れても止まらないように `make run` で裏で動かす（ホストで実行する。コンテナに入って直接動かすと、SSH が切れたときに止まる）。

Xdim の交易なしを2時間回す。例（GPU 2枚、推論サーバーと learner に1枚ずつ）：

```bash
make run CMD="CUDA_VISIBLE_DEVICES=0,1 timeout 2h python script/train.py --trade_deactivated --use_archive --seed 1 --experiment_name xdim_notrade_speed --num_actors 24"
```

- 出力は `logs/<日時>.log`。`tail -f logs/<日時>.log` で見る（Ctrl-C で見るのをやめても学習は止まらない）
- 動いているかは `make ps`、途中で止めるのは `make stop`
- `--num_actors`：actor は1つあたり 0.5 CPU を取る。CPU は 24 なので、上限の目安は `2 × (24 − 4) = 40`（残りは推論サーバー・learner・evaluator など）。まず 24 で測り、`bottleneck` が `actor` なら増やす。CPU はサーバーの他の人と共有なので、使いすぎに注意
- `--num_envs`（既定 128）は actor 1つあたりの並列の対局数。メモリが足りなければ減らす
- evaluator は既定で CPU で動く（`--gpu_evaluator 0`）。速さだけ測るなら `--no_eval` でもよい
- 精度は既定の fp32。`run_info.json` に GPU 名・ドライバ・CUDA・コミットなどが残る

結果の見方（`experiments/xdim_notrade_speed/`）：

| ファイル | 中身 |
|---|---|
| `speed_log.csv` | 60秒ごとの速さ。`decisions_per_sec`（1秒あたりのステップ数）、`games_per_hour`、`learner_updates_per_hour`、`est_days_for_target`（その速さで learner が 160000 回更新するのにかかる日数）、`learner_gpu_peak_mb`・`inference_gpu_peak_mb`、`nvidia_smi`（GPU ごとのメモリと使用率）、`bottleneck` |
| `tensorboard/speed`、`tensorboard/learner` | 同じ内容のグラフと損失 |
| ログの `[Speed]` の行 | 60秒ごとの要約 |

- 立ち上がり直後は遅いので、最後の30分ほどの `est_days_for_target` の平均で見積もる
- `bottleneck` の意味：`learner`（更新が追いつかない）、`inference`（推論の計算が足りない）、`inference_latency`（バッチが小さい・往復の遅れ）、`actor`（環境を進める CPU が足りない）。`actor` なら `--num_actors` を増やす、`learner` なら learner の GPU やバッチを見直す、など
- **要確認**：CLAUDE.md の「1本の学習（16万ステップ）」を learner の更新回数として見積もっている（`--target_learner_steps 160000`）。違う意味なら `--target_learner_steps` を変える（学習は止まらない。見積もりにだけ使う）

## 5. 3人戦の短い学習（2.6 の 9）

```bash
make run CMD="CUDA_VISIBLE_DEVICES=0,1 timeout 30m python script/train.py --trade_deactivated --use_archive --seed 1 --num_players 3 --experiment_name xdim_notrade_p3_short --num_actors 24"
```

- Mac では 2・3・4人戦（アーカイブあり・なし）の試運転が通っている
- `experiments/xdim_notrade_p3_short/train_log.csv` に行が増え続け、エラーで止まらなければよい

## 6. 片付け

- `make down` でコンテナを消す。リポジトリの中のファイル（`.venv`、`experiments`、`results`、`logs`、`.cache`）はホストに残る
- 次に使うときは `make init` だけでよい（`.venv` はそのまま使える）

## 7. よくある失敗

| 症状 | 原因と対処 |
|---|---|
| `make init` で `could not select device driver "nvidia"` | サーバーの nvidia-container-toolkit の問題。`docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi` が通るか確認し、通らなければ管理者に相談 |
| コンテナの中で `torch.cuda.is_available()` が False | `CUDA_VISIBLE_DEVICES` の指定ミス（存在しない番号）か、コンテナを GPU なしで作った。`make in` → `nvidia-smi` で GPU が見えるか確認 |
| `CUDA error: no kernel image is available` | torch の版と GPU が合っていない。`uv.lock` の torch 2.6.0 以外が入っていないか（`--frozen` を付け忘れて版が変わった）を確認 |
| `uv sync` で torch の版が変わった・torch が入らない | `--frozen` を付け忘れた。`rm -rf .venv && make setup` でやり直す |
| `.venv/bin/python` が見つからない・壊れている | イメージを作り直して Python の場所が変わった。`rm -rf .venv && make setup` |
| ビルドで `Failed to execute gradlew.` | `external/jsettlers` が空（`git submodule update --init`） |
| ビルドで Gradle の取得に失敗する（`Could not resolve` や接続のタイムアウト） | サーバーから外部（services.gradle.org、Maven Central）に接続できない。プロキシが必要なら `.cache/gradle/gradle.properties` に `systemProp.https.proxyHost` などを書く。外部に一切出られない場合は相談（`pycatan/build.rs` はビルドのたびに Gradle を実行するため） |
| 学習が始まらず止まる | Ray が GPU や CPU の空きを待っている。`CUDA_VISIBLE_DEVICES` の GPU の数と `--gpu_*` の合計、`--num_actors` と CPU の数（24）を確認 |
| Ray が `/dev/shm` が小さいと警告する、Ray のオブジェクトの受け渡しが遅い | `docker/compose.yml` の `shm_size` を増やし、`make down && make init` |
| GPU のメモリ不足（`CUDA out of memory`） | 他の人が使っていないか確認し、`--num_envs`、`--batch_size`、`--inference_batch_size` を減らす |
| `bf16` 関係のエラー・極端に遅い | 2080 Ti は bf16 非対応。`--precision fp32`（既定）にする |
| `make stop` のあとも GPU のメモリが使われたまま | `make ps` で残ったプロセスを確認し、`make down` でコンテナごと消す |
| `Port(s) already in use` と出る、または JSettlers との対局が始まらず止まる | コンテナの中の別のプロセスがポートを使っている（前の評価が残っているなど）。`--start_port` を変えるか、コンテナの中で `ss -ltnp` で確認 |
| ホストから `.venv` や `experiments` を消せない | 以前に root のコンテナで作ったファイル。`make in` してコンテナの中から消す |
