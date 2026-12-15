# 自己対戦の記録（振る舞いの分析用）

`script/record_selfplay.py` で、同じモデル4体の自己対戦を Rust のエンジンで回し、分析用の記録を取る。
コードは `pycatan/python/pycatan/selfplay.py`、テストは `tests/test_selfplay.py`。

## 回し方

```bash
# 論文の公開モデル（HTA、交易ありで学習したもの）。交易ありの卓
python script/record_selfplay.py --name hta_trade --trade --games 1000
# 同じ重みで交易を止める（交易なしの卓）
python script/record_selfplay.py --name hta_notrade --games 1000
# 自分で学習したモデルは、先に script/export_onnx.py で ONNX にする
python script/record_selfplay.py --name gt_notrade --main_model exports/<実験名>/main_model.onnx --games 1000
# 交易を2段で選ぶモデル（Xdim-B・GT-B。docs/trade_two_stage.md）。交易のモデルは使わない
python script/record_selfplay.py --name gt_b --main_model exports/<実験名>/main_model.onnx --trade --two_stage --games 1000
```

- モデルは ONNX を CPU で動かす（GPU は使わない）。Xdim（入力 `board`・`flat`）と GT（入力 `tokens`）を入力の名前で見分ける
- 手の選び方は、論文の JSettlers の評価（`pycatan/jsettlers/agents.py`）と同じく、確率が一番高い手。`--sample` で確率どおり
- 交易なしのモデルは、提案せず、提案を受けても必ず断る（評価の `NoTradeAgent` と同じ）。`--trade` では HTA と同じ一手読みで交易の中身を決める
- `--trade --two_stage` では、学習と同じ2段の合成（`pycatan/train/two_stage.py`）で、通常の手と交易をまとめた平らな行動（4人戦で 733 通り）の確率を作り、そこから選ぶ（評価の `TwoStageTradeAgent` と同じ）
- `--workers N` で N プロセスに分ける（`<name>/w0`、`w1`、…。シードは `seed*1000+番号`）
- 打ち切りは 3000 手（学習中の評価と同じ）。打ち切りの局も `winner=-1` で残す
- 記録するのは**始めた順で最初の `--games` 局**。それだけ始めたら新しい局は記録せず、始めた局が全部終わるまで回す（終わった順で止めると、途中の長い局が抜けて短い局に偏る。2026-12-15 に修正。`meta.json` の `selection` が `first_started`）
- Mac（M4 Pro）での速さの目安：交易なし 1プロセスで約2,500手/秒（約4万局/時）、交易ありは一手読みで約1/8

## ファイル

| ファイル | 中身 |
|---|---|
| `meta.json` | 条件：モデルのパスと SHA-256、交易、手の選び方、シード、git のコミット、引数、結果の数。自分で学習したモデルは `agent.main_model_export` に、ONNX の隣の `export_info.json`（元の実験、チェックポイント、学習の回数、書き出したときのコミット）も写す（公開モデルは null） |
| `records_00000.msgpack.zst` … | `shard_size`（既定 1000）局ずつ。`selfplay.load_records(path)` で局の dict のリストになる |

## 1局の dict

| キー | 中身 |
|---|---|
| `history` | エンジンの棋譜（GameHistory を msgpack にしたバイト列）。盤面・サイコロ・全員の手が入る |
| `summary` | エンジンの集計（総手数、サイコロの回数、開発カードの手番の数、勝者など） |
| `vps` | 各席の勝利点（打ち切りは全員0） |
| `winner` | 勝者の席。打ち切りは -1 |
| `truncated` | 打ち切りか |
| `agent_of_seat` | 各席のモデルの番号（自己対戦では全席 0。モデルを混ぜた卓のために残す） |
| `steps` | 1手ごとの記録（下の表）。各列は長さ T の numpy の配列 |

**席の番号は手番の順（0 が先手）**。`get_turn_observation` が返す手番のプレイヤーの番号と同じ。
環境（`MultiVecEnvState`）のプレイヤーの番号は手番の順と違う（最初に打った順が手番の順になる）ので、記録では席に直して保存している。

## 1手ごとの記録（`steps`）

| 列 | 型 | 中身 |
|---|---|---|
| `seat` | uint8 | 手番の席 |
| `action` | uint16 | 環境に渡した手。0〜372 は通常の手（`docs/graph_obs_design.md` 4節）。373 以上は交易の提案で、`action − 373` が交易の番号（`pycatan.get_trade_table(4)` の行）。2026-12-16 に、以前の「0〜373・374 以上」の書き間違いを直した（エンジンの行動の一覧では 373 が交易の0番。HTA の一手読みも 373＋番号を返す） |
| `chosen_prob` | float16 | 方策が選んだ手の確率（一手読みの交易の提案は「提案する」の確率。`--two_stage` では選んだ交易そのものの確率） |
| `entropy` | float16 | 合法手の上での方策のエントロピー |
| `value` | float16 | 価値。Xdim は tanh の値（−1〜1）、GT は自分の席の勝率か tanh の値 |
| `num_legal` | uint16 | 合法手の数（交易なしのモデルは、提案と承諾を除いた数。`--two_stage` では平らな行動の数） |
| `top_actions` | uint16 [T, 5] | 確率の上位5手（`--two_stage` では平らな行動の番号。373 以上が交易） |
| `top_probs` | float16 [T, 5] | その確率 |

`steps` の t 番目は、棋譜の t 手目と同じ（テストで、手と手番の席が一致することを確かめている）。

## 局面を作り直す

```python
from pycatan import selfplay
games = selfplay.load_records("results/selfplay/hta_trade/records_00000.msgpack.zst")
g = games[0]
board, flat, legal, seat, action, winner, turn, action_type, detail = selfplay.replay_step(g["history"], 10)
```

- 返る観測は Xdim の形（盤面 (21, 11, 21)、数の列 69）。手番の席から見た観測
- `action_type`：1＝開発カードを買う、2＝盗賊（`detail` は奪う相手）、3＝独占（`detail` は資源）、0＝それ以外
- 局面の特徴（順位、点差、手札の枚数など）は保存していないので、ここから計算する。何を分析するかが後から変わっても、対局を回し直さなくて済む
