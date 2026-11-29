# Mac での環境構築と確認

Mac（Apple Silicon）は、実装・単体テスト・ごく小さな試運転に使う。本番の学習は研究室サーバーで行う（[setup_server.md](setup_server.md)）。
仮想環境（`.venv`）は計算機ごとに作り、共有しない。

確認した環境（2026-11-27）：MacBook Pro（M4 Pro）、macOS 26、Rust 1.100、OpenJDK 17、uv 0.11、Python 3.12.13。

## 1. 前提

| もの | 確認のコマンド | 備考 |
|---|---|---|
| Rust（stable） | `rustc --version` | 見つからないときは `source "$HOME/.cargo/env"` |
| Java 11 以上 | `java -version` | ビルドのたびに JSettlers を Gradle でビルドするので必須 |
| uv | `uv --version` | |
| Python 3.12 | （uv が用意する） | `requires-python = ">=3.12, <3.13"` |

## 2. 取得

```bash
git clone --recurse-submodules https://github.com/OguroHayato/rust-catan-rl.git
cd rust-catan-rl
git switch stage0-env          # 研究用の変更はこのブランチ
git submodule update --init --recursive
git submodule status           # b9c41531... external/jsettlers と出ればよい（行頭が - なら未取得）
```

- JSettlers（`external/jsettlers`）は jsettlers2-custom のコミット `b9c4153`。論文の評価と同じ（作者に確認済み）
- 本家（nogulong/rust-catan-rl）には、このサブモジュールのコミットが登録されていない。本家を clone すると `external/jsettlers` が空になりビルドが失敗するので、必ずフォークの `stage0-env` を使う

## 3. 仮想環境（`uv.lock` の版に揃える）

`uv sync` は使わない（`uv.lock` に Mac では入らない GPU 用のパッケージが入っているため失敗する）。
代わりに、`uv.lock` から GPU 専用のもの（onnxruntime-gpu、tensorrt、torch-tensorrt、nvidia-*）を除いた一覧を作って入れる。
こうすると torch 2.6.0、onnx 1.16.1、ray 2.54.0、numpy 2.4.2 など、サーバーと同じ版になる。

```bash
uv venv --python 3.12
uv export --frozen --no-hashes --no-emit-project --no-dev \
  | grep -vE '^(onnxruntime-gpu|tensorrt|torch-tensorrt|nvidia-)' > /tmp/requirements-mac.txt
printf 'onnxruntime==1.20.*\npytest\n' >> /tmp/requirements-mac.txt   # CPU 版の onnxruntime と pytest を足す
uv pip install --python .venv -r /tmp/requirements-mac.txt
```

Rust の拡張をビルドする（初回は Gradle の取得があるので数分かかる）：

```bash
uv pip install --python .venv -e . --no-deps
```

- Rust のコード（`catan/`、`pycatan/src/`）を変えたら、このコマンドを再実行する。Python のコードは再ビルド不要
- 実行は `.venv/bin/python ...` で行う。`uv run` は依存関係を同期しようとして失敗する

## 4. 確認（CLAUDE.md 2.6 の 1〜7）

上から順に実行する。

```bash
.venv/bin/python -c "import pycatan, torch; print('ok', torch.__version__)"   # 1. 2.6.0 と出る
cargo test 2>&1 | grep "test result"                                         # 2. 最初の行が 143 passed
.venv/bin/python script/check_env.py all --games 100                         # 3〜5 と種の再現性
```

`check_env.py all` は、2・3・4人それぞれについて次を確認し、15行すべて `ok` なら通過（約30秒）：

| 項目 | 内容 |
|---|---|
| games（2.6 の 3） | ランダムな対局を各100局。すべて終局し、Rust 側で不正な手が0回 |
| vecenv（2.6 の 4） | `MultiVecEnvState` で観測の形（4人なら盤面 21×11×21、ベクトル 69、行動 374）、終局→次の局（`start`）、打ち切り（`reset`） |
| seed | 同じ種なら対局が一致し、違う種・種なしなら別の対局になる |
| model（2.6 の 5） | Xdim のモデルに開始直後と対局の途中の観測を通し、ロジット・価値の形と範囲、合法手のマスクとの対応 |
| graph | GT 用の観測（トークンの行列 150×33）。同じ種の xdim の環境と並べて同じ手を送り、終局・打ち切りを通してもずれないこと、隣接表の数（docs/graph_obs_design.md） |

試運転（2.6 の 6、約20〜30秒）：

```bash
.venv/bin/python script/train.py --smoke --trade_deactivated
```

- `--smoke` は CPU、actor 1、環境 4、1局最大300手、learner 3ステップ、評価なし。コマンドラインで既定値と違う値を指定した引数はそのまま使われる（既定値と同じ値を明示した場合は区別できず、`--smoke` の値になる）
- 最後に `Training finished at learner step 3` と出て、`experiments/smoke_<日時>/` に `train_log.csv`（3行）、`speed_log.csv`、`run_info.json`、`checkpoints/latest_checkpoint.pth` ができればよい
- 人数や交易を変えた確認：`--num_players 2`、`--num_players 3`、`--use_archive`、交易あり（`--trade_deactivated` を外す）、終局まで進める（`--max_episode_steps 3000`）

JSettlers との対局（2.6 の 7。Mac では3局で約25秒）：

```bash
.venv/bin/python script/run_parallel_experiment.py --workers 1 --games 3 --cpu --id check7 --result_dir results
```

- 学習済みの `pycatan/python/pycatan/main_model.onnx` と、JSettlers の SmartBot 3体が対局する（交易なし。交易ありは `--trade`）
- `results/results_check7_all.json` に各局の勝者と点数が残る。`winner` が `TIMEOUT` でなく、点数が入っていればよい
- 別の ONNX を使うときは `--model <path>`
- 既定のポートは 8880 から。他のプロセスが使っていると `Port(s) already in use` で止まるので、`--start_port` を変える
- 確認の記録（2026-11-27、Mac）：交易なし3局で学習済みモデルが2勝、交易あり2局で2勝。すべて最後まで終局

## 5. よくある失敗

| 症状 | 原因と対処 |
|---|---|
| `cargo: command not found` | `source "$HOME/.cargo/env"`（`.zshenv` に書いてあっても、ツールから起動したシェルでは読まれないことがある） |
| ビルドで `Failed to execute gradlew.` や `Java build failed!` | `external/jsettlers` が空（`git submodule update --init`）か、Java が無い |
| 初回のビルドが遅い | Gradle の取得。2回目からは速い |
| `uv sync` / `uv run` が失敗する | Mac では使わない（上の手順で `.venv/bin/python` を使う） |
| `import pycatan` で古い挙動のまま | Rust を変えたあと再ビルドしていない（`uv pip install --python .venv -e . --no-deps`） |
| 試運転が始まらず止まる | GPU の割り当てが 1 のままだと Ray が GPU を待ち続ける。`--smoke` を付けるか `--gpu_inference_server 0 --gpu_learner 0` |
| 対局を自作するとき手がずれる（不正な手のエラーが大量に出る） | 終局後は `start`、打ち切りのときだけ `reset` を呼ぶ（`train.py` の Actor と同じ）。終局後に `reset` を送ると次の局に信号が残る |
| 2〜4人を1つのプロセスで混ぜる | 対局は動くが、対局記録の行動の番号は最初に作った環境の人数で決まる（Rust 側の行動の一覧がプロセスで1回だけ作られる）。確認スクリプトは人数ごとに別プロセスで回している |
| `Port(s) already in use` と出る、または JSettlers との対局が始まらず止まる | 指定したポートを他のプロセスが使っている。`--start_port` を変える（`--workers` の数だけ連番のポートを使う）。使用中のポートは `lsof -nP -iTCP:<port> -sTCP:LISTEN`（Linux なら `ss -ltnp`）で確認 |
