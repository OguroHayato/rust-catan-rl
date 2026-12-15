# 研究室サーバーでの環境構築と確認（Docker）

本番の学習と評価は研究室サーバー hades（Ubuntu 24.04、RTX 2080 Ti 11GB ×4、CPU 24、メモリ 125GB）で行う。Mac 側の手順は [setup_mac.md](setup_mac.md)。

研究室の決まりで、サーバーでは **Docker のコンテナの中で動かす**。このリポジトリには、そのためのファイルがある：

| ファイル | 中身 |
|---|---|
| `docker/Dockerfile` | CUDA の base イメージに、Python 3.12.13（uv）、Rust 1.91.1、Java 17、uv 0.11.28 を入れる。torch などはイメージに入れない |
| `docker/compose.yml` | リポジトリ全体を `/work` にマウント、GPU をすべて見せる、`/dev/shm` を 16GB（Ray 用） |
| `Makefile`（直下） | `make init`・`setup`・`in`・`check`・`run`・`ps`・`stop`・`down` |

1〜5 は 2026-11-28〜29 にサーバーで通した（結果は各節）。詰まったら、推測で回避策を重ねず、エラーの全文を残して相談する。

## 0. 全体の流れ

1. 前提の確認（済み、2026-11-28）
2. 取得、イメージの作成、仮想環境（`make init` → `make setup`）
3. 確認（CLAUDE.md 2.6 の 1〜7。Mac と同じ）
4. Xdim の交易なしを1〜2時間回して速さを測り、1本の学習にかかる日数を見積もる（2.6 の 8）
5. 3人戦の短い学習（2.6 の 9）
6. GT の速さの計測と学習（CLAUDE.md 段階6）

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
- 2026-11-29〜12-10 は、他の人のために **GPU 0 を空けておく**予定。`CUDA_VISIBLE_DEVICES` は 1・2・3 から選ぶ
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

**結果（2026-11-28、`experiments/xdim_notrade_speed`、GPU 0・1、actor 24、seed 1）**：最後の30分の平均

| 項目 | 値 |
|---|---|
| 1秒あたりの手 | 11,691 |
| 1時間あたりの対局 | 69,360 |
| 1時間あたりの learner の更新 | 1,135（2時間で 2,028 回） |
| 16万回の更新にかかる日数 | **約5.9日** |
| GPU のメモリの最大 | learner 1.35GB、推論 0.36GB（11GB のうち） |
| `bottleneck` | 最初は `inference`、後半は `learner`（推論の計算の割合 0.96、learner の計算の割合 0.62。どちらもほぼ満杯） |

- `timeout` で止めたとき、ログの最後に Ray の `SIGTERM received` のスタックトレースと `timeout: the monitored command dumped core` が出るが、想定どおり。プロセスは残らなかった（`make ps` が空、GPU も空）
- ディスク：対局の記録（`data/`）は2時間で 74MB → 1本（約6日）で約5GB

## 5. 3人戦の短い学習（2.6 の 9）

```bash
make run CMD="CUDA_VISIBLE_DEVICES=0,1 timeout 30m python script/train.py --trade_deactivated --use_archive --seed 1 --num_players 3 --experiment_name xdim_notrade_p3_short --num_actors 24"
```

- Mac では 2・3・4人戦（アーカイブあり・なし）の試運転が通っている
- `experiments/xdim_notrade_p3_short/train_log.csv` に行が増え続け、エラーで止まらなければよい
- 結果（2026-11-29）：30分で learner の更新 302 回、`Traceback` なし

## 6. GT の速さの計測と学習（CLAUDE.md 段階6）

GT の経路は `--model_type gt` で選ぶ（観測は自動で `graph` になる。`--trade_deactivated` が必要）。大きさは `--gt_size base`（既定、Xdim とほぼ同じパラメータ数）か `large`。報酬は `--gt_reward xdim`（既定、Xdim と同じ学習の信号）か `win`。詳しくは [graph_obs_design.md](graph_obs_design.md)。

**6-1. 取得とビルドし直し**（Rust のコードが変わったので、`make setup` が必要）

```bash
git pull
make setup
```

**6-2. モデル単体の速さ（GPU 1枚、数分）**

```bash
make in
CUDA_VISIBLE_DEVICES=1 python script/bench_models.py --device cuda
exit
```

Xdim と GT-base・GT-large の、推論と学習の1回の時間を比べる（Mac の CPU では GT-base が推論 2.1倍・学習 1.4倍）。

**6-3. GT の交易なしを2時間（4節と同じ条件で、GPU だけ 1・2 に）**

```bash
make run CMD="CUDA_VISIBLE_DEVICES=1,2 timeout 2h python script/train.py --trade_deactivated --use_archive --seed 1 --model_type gt --experiment_name gt_notrade_speed --num_actors 24"
```

- 1〜2分後に `tail -f logs/<日時>.log` で `[Speed]` と `Learner completed step` が増えていくのを確かめる
- 2時間後、4節と同じやり方で `experiments/gt_notrade_speed/speed_log.csv` の最後の30分の平均を出し、Xdim と比べる
- GPU のメモリ不足なら `--batch_size`・`--inference_batch_size` を減らす。遅すぎるなら層数・次元・並列数を見直す（CLAUDE.md 段階6）
- 対局の記録から観測を作り直す関数と JSettlers との評価は、まだ Xdim だけ（GT の学習には要らない）

**結果（2026-11-29、GPU 2・3、ほかは4節の Xdim と同じ条件）**：

`bench_models.py`（GPU 2、モデル単体）：

| モデル | 推論 2048局面 | 学習の1回 1024局面 | メモリ（推論・学習） |
|---|---|---|---|
| Xdim | 26.7 ms | 62.4 ms | 0.56GB・1.2GB |
| GT-base | 140.3 ms（5.3倍） | 335.4 ms（5.4倍） | 3.1GB・4.7GB |
| GT-large | 180.7 ms（6.8倍） | 406.3 ms（6.5倍） | 3.5GB・7.3GB |

2時間の学習（`experiments/gt_notrade_speed`、最後の30分の平均。Xdim は4節の値）：

| 項目 | Xdim | GT-base |
|---|---|---|
| 1秒あたりの手 | 11,691 | 7,948 |
| 1時間あたりの対局 | 69,360 | 29,774 |
| 1時間あたりの learner の更新 | 1,135 | 298（2時間で 551 回） |
| 16万回の更新にかかる日数 | 5.9日 | **21.7日** |
| 計算の割合（推論・learner） | 0.96・0.62 | 0.95・0.96 |
| GPU のメモリの最大（learner・推論） | 1.35GB・0.36GB | 4.98GB・1.67GB |
| `bottleneck` | learner | learner |
| 対局の記録（2時間） | 74MB | 43MB |

- エラーなく2時間回った（`Traceback` 0、プロセスも残らなかった）。GT の初期の価値の予測は 0.25（1/4）から始まる
- learner の計算がほぼ100%で、更新の速さが Xdim の約 1/3.8。このままでは1本に約22日かかる
- fp16（`bench_models.py --precisions fp32,fp16`）：Xdim は約1.7倍速くなったが、GT-base の学習の1回は 334.8 → 331.3 ms でほぼ変わらない
- fp16 で GT の学習を1時間（`experiments/gt_notrade_speed_fp16`、最後の30分の平均）：更新 294回/時、16万回で 22.0日。fp32（298回/時、21.7日）と変わらない。`Traceback` なし

**6-4. GT の学習の1回の内訳（`script/profile_gt.py`）**

部品ごとの時間、時間のかかった演算の上位、作りを変えたときの見込み（バイアスなし、所有の関係だけ局面ごとに足す案など）を測る。数分。結果は `results/profile_gt_<日時>.txt`。学習が動いている間に始めても、終わるのを待ってから測る：

```bash
make run CMD="CUDA_VISIBLE_DEVICES=2 bash script/wait_for_train.sh python script/profile_gt.py --device cuda"
```

## 6.5 サーバーが落ちたときの再開

- 学習は 10回ごとに `latest_checkpoint.pth`、500回ごとに `checkpoint_XXXXXXXX.pth` を保存する（モデル、オプティマイザ、アーカイブ、評価器の状態）。落ちても失うのは最後の保存からの10回以下
- サーバーが戻ったら `make up` のあと、`--resume_dir` で続きから回す。設定は実験フォルダの `args.json` から読み直す

```bash
make run CMD="CUDA_VISIBLE_DEVICES=2,3 python script/train.py --resume_dir experiments/<実験名>"
```

- `--resume_dir` を付けずに最初と同じコマンド（同じ `--experiment_name`）を回すと、0回からの学習で `args.json` とチェックポイントが上書きされてしまう。2026-12-16 から、チェックポイントのある実験の名前では始めずにエラーで止まる

## 7. 片付け

- `make down` でコンテナを消す。リポジトリの中のファイル（`.venv`、`experiments`、`results`、`logs`、`.cache`）はホストに残る
- 次に使うときは `make init` だけでよい（`.venv` はそのまま使える）

## 8. よくある失敗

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
