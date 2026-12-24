# 学習したモデルの評価（JSettlers）と記録

## 1. 学習した実験を ONNX にする

評価も自己対戦の記録も ONNX のモデルを CPU で動かす。学習のチェックポイントから書き出す：

```bash
python script/export_onnx.py experiments/<実験名>            # → exports/<実験名>/
```

- 設定（`--model_type`、`--gt_size`、`--gt_value` など）は実験の `args.json` から読む
- Xdim：`main_model.onnx` と `trade_model.onnx`（論文の公開モデルと同じ形）。GT：`main_model.onnx`（入力 `tokens`）
- 書き出したあと、実際の局面で PyTorch と出力が一致するかを確かめ、差を `export_info.json` に残す（1e-3 を超えたら止まる）

## 2. SmartBot × 3 との対局（論文の評価と同じ）

```bash
# 論文の公開モデル（HTA）。--trade で自分のボットも交易する
python script/run_parallel_experiment.py --workers 4 --games 100 --cpu --id hta_trade --trade
# 自分で学習した Xdim（交易なし）
python script/run_parallel_experiment.py --workers 4 --games 100 --cpu --id xdim --model exports/<実験名>/main_model.onnx
# GT（交易なし）
python script/run_parallel_experiment.py --workers 4 --games 100 --cpu --id gt --model exports/<実験名>/main_model.onnx --model_type gt
```

- `--trade` が切り替えるのは、**自分のボットが交易するかだけ**。SmartBot どうしは、どちらの設定でも交易できる卓のまま。そのため GT（交易なし）と HTA（交易あり）は同じ卓で比べられる
- 手は、確率が一番高い手を選ぶ（`pycatan/jsettlers/agents.py`）
- GT（`--model_type gt`、`GTNoTradeAgent`）：JSettlers の局面を、学習のときと同じトークンの行列にして渡す（`PyTricellState.to_observation(graph=True)`、中身は `graph_observation.rs` の `generate_tokens`）。交易の提案はせず、SmartBot からの提案は必ず断る。銀行・港との交易は使う
- 結果は `results/results_<id>_all.json`。1局ごとに、席、勝者、得点、交易の記録、`model_type`、`decision_errors`
  - `decision_errors`：自分のボットが手を決められず、代わりにターンを終えた回数。**0 でなければ観測やモデルに問題がある**（負けても普通の対局に見えるので、必ず確かめる）
- `--save_messages` を付けると、対局のメッセージを全部残す（2-1）
- ポートは `--start_port`（既定 8880）から。Mac では 8890 を別のプロセスが使っているので、8950 番台などにする

### 2-1. 対局のメッセージを全部残す（`--save_messages`）

`results_<id>_all.json` には、勝敗と自分の交易しか残らない。`--save_messages` を付けると、自分のボットがサーバーと送受信したメッセージを、届いた順に全部残す。ターン、サイコロ、配置、建設、盗賊、開発カード、相手どうしの交易が入る。付けなければ何も残さず、動きは変わらない。

- 出力は `results/messages_<id>_w<ワーカーの番号>.jsonl.zst`（ワーカーごと。まとめない）。1局が1行で、中身の説明は `pycatan/jsettlers/message_log.py` の先頭。1局あたり約6 KB（2,000局で約12 MB）
- 結果との対応は、`results_<id>_all.json` の `message_log`（ファイル名）と `game_name` の組で取る。`game_name` だけだと、同時に走る別のワーカーの対局と重なる
- 見えるのは自分の席に届く情報だけ。相手が引いた開発カードの種類や、相手どうしの盗賊で動いた資源の種類は入らない
- 記録を同じモデルのボットに読ませると、同じ対局を再現できる（そのときの観測や、方策・価値の値を後から計算できる）。例外は捨て札：モデルが選ぶのは残すカードまでで、残りから何を捨てるかは Rust の乱数で決まる（`jsettler_state.rs`）。実際に捨てた札は記録に残っている
- 時間切れの局は `finished` が `false`。ワーカーの最後の局が時間切れだったときだけは、書く前にボットが止まるので残らない

```python
from pycatan.jsettlers.message_log import read_message_log

for game in read_message_log("results/messages_gtb_2000_w0.jsonl.zst"):
    for ms, direction, message in game["messages"]:  # direction は "<"（受信）か ">"（送信）
        ...
```

### 2-2. 交易の集計

`--save_messages` の記録から、提案・受諾・相手が払えたか・交易のあとの建設を集計する。Mac の CPU で、2,000局あたり数秒。

```bash
python script/analyze_trades.py --dir results --id gtb_2000 --out results/trades_gtb_2000.json
python script/summarize_trades.py GT-B=results/trades_gtb_2000.json HTA=results/trades_hta_trade_2000.json
```

- 相手の手札は、公開情報だけから「ありうる手札の集合」として追う。「確実に払えない」は、その候補のどれにも求める資源がないこと
- 検算を毎回表示する：サーバーが知らせる枚数とのずれ（`count_mismatch`）、自分の手札とのずれ（`own_hand_mismatch`）、結果の JSON の提案・受諾の数との一致

### 2-3. 対局の全体の統計

同じ記録から、得点の内訳・最初の配置・建設の時期・資源の出入りをモデルごとに並べる。`--compare A,B` は、自分の得点と一番上の相手の得点が同じ局面どうしで A と B を比べる（先行した分を除いて、そこから勝ち切れるかを見る）。5モデル・1万局で約10秒。

```bash
python script/analyze_games.py --dir results GT=gt_tanh_2000 GT-B=gtb_2000 --compare GT-B,GT
```

- 検算を毎回表示する：サイコロの収入、手札の枚数、最終得点の内訳、勝利点カード（意味はスクリプトの先頭）
- ± は対局の揺れだけ。学習ごとのばらつきは入っていない

## 3. 自己対戦の記録（振る舞いの分析）

`docs/selfplay_records.md`。
