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
- ポートは `--start_port`（既定 8880）から。Mac では 8890 を別のプロセスが使っているので、8950 番台などにする

## 3. 自己対戦の記録（振る舞いの分析）

`docs/selfplay_records.md`。
