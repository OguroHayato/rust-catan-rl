"""プレイヤー間の交易を2段で選ぶ方策の合成（GT-B・Xdim-B で共通）。

行動の並びは --simple_ppo と同じ平らな形（4人戦で 733 通り）：
  0..372   通常の手（交易の提案を除く。371・372 は申し込まれた交易を受ける・断る）
  373..732 プレイヤー間の交易 j = 交換の組み合わせ r × 相手 k（j = r*(人数-1) + (k-1)。get_trade_table の並び）

モデルは2つのロジットを出す：
  1段目 main  [B, 374]：通常の手 373 通り ＋ 「交易を提案する」1枠（最後の列）
  2段目 trade [B, 360]：どの交換を誰に申し込むか
これを合法手のマスクを使って 733 通りの対数確率に組み立てる：
  log π(通常の手 a) = log_softmax(1段目)[a]
  log π(交易 j)     = log_softmax(1段目)[提案] + log_softmax(2段目)[j]
2段目の正規化は合法な交易だけで行う。合法な交易が1つもなければ「提案」は選べない。

返す値は対数確率なので、呼び出し側の既存のマスクと log_softmax を通しても変わらない
（合法な手の確率の合計が 1 のため）。マスクされた手には min_val を入れる。
"""
import numpy as np
import torch
import torch.nn.functional as F

MIN_VAL = -1e9


def two_stage_log_probs(main_logits, trade_logits, flat_mask, min_val=MIN_VAL):
    """main_logits [B, M+1]、trade_logits [B, T]、flat_mask [B, M+T]（bool）→ 対数確率 [B, M+T]（float32）。

    M は提案を除いた通常の手の数（4人戦で 373）。1段目の最後の列が「提案」。
    """
    main_logits = main_logits.float()
    trade_logits = trade_logits.float()
    flat_mask = flat_mask.bool()
    M = main_logits.shape[1] - 1
    assert flat_mask.shape[1] == M + trade_logits.shape[1], (main_logits.shape, trade_logits.shape, flat_mask.shape)
    normal_mask, trade_mask = flat_mask[:, :M], flat_mask[:, M:]
    propose_ok = trade_mask.any(dim=1, keepdim=True)

    stage1_mask = torch.cat([normal_mask, propose_ok], dim=1)
    lp1 = F.log_softmax(main_logits.masked_fill(~stage1_mask, min_val), dim=-1)
    lp2 = F.log_softmax(trade_logits.masked_fill(~trade_mask, min_val), dim=-1)

    out = torch.cat([lp1[:, :M], lp1[:, M:] + lp2], dim=1)
    return out.masked_fill(~flat_mask, min_val)


def two_stage_log_probs_np(main_logits, trade_logits, flat_mask, min_val=MIN_VAL):
    """two_stage_log_probs の numpy 版（ONNX で動かす JSettlers のエージェント用）"""
    main_logits = np.asarray(main_logits, dtype=np.float64)
    trade_logits = np.asarray(trade_logits, dtype=np.float64)
    flat_mask = np.asarray(flat_mask, dtype=bool)
    M = main_logits.shape[1] - 1
    assert flat_mask.shape[1] == M + trade_logits.shape[1]
    normal_mask, trade_mask = flat_mask[:, :M], flat_mask[:, M:]
    propose_ok = trade_mask.any(axis=1, keepdims=True)

    def log_softmax(x, mask):
        x = np.where(mask, x, min_val)
        x = x - x.max(axis=1, keepdims=True)
        return x - np.log(np.exp(x).sum(axis=1, keepdims=True))

    lp1 = log_softmax(main_logits, np.concatenate([normal_mask, propose_ok], axis=1))
    lp2 = log_softmax(trade_logits, trade_mask)
    out = np.concatenate([lp1[:, :M], lp1[:, M:] + lp2], axis=1)
    return np.where(flat_mask, out, min_val).astype(np.float32)


def flat_policy_logits(config, logits, trade_logits, flat_mask):
    """学習の各所（推論サーバー・評価・learner）で、モデルの出力を平らな行動のロジットにそろえる。
    --trade_head two_stage のときだけ2段を合成し、それ以外はモデルの出力をそのまま返す"""
    if config.get("trade_head", "flat") != "two_stage":
        return logits
    return two_stage_log_probs(logits, trade_logits, flat_mask)


def logits_l2(config, logits, trade_logits):
    """ロジットの L2 の罰を（通常の手, 交易の提案）に分けて返す。どちらも和の平均で、係数はまだかけない。

    logits はモデルの生の出力（flat_policy_logits で合成する前）。
    - two_stage：logits（374）と trade_logits（360）を分ける。交易の側は --trade_L2_coef（既定 0）をかける。
      係数の設定がない（2026-12-26 より前に始めた学習の再開）ときは、当時と同じく 734 個にまとめて --L2_coef をかける
      交易は 180 通りほどの中から1つを選ぶので、1つのロジットに届く学習の信号は小さい。通常の手と同じ
      係数の罰を毎回かけると 0 付近に押さえられ、提案がほぼでたらめのままになった（2026-12-26、docs/trade_two_stage.md）
    - flat：--trade_L2_coef を指定したときだけ分ける。指定しなければ従来どおり 733 通りにまとめてかける
    - HTA・交易なし：従来どおり（交易の頭には元から罰がかからない）
    """
    coef = config.get("trade_L2_coef")
    if config.get("trade_head", "flat") == "two_stage":
        normal, trade = logits, trade_logits.float()
        if coef is None:
            return (normal ** 2).sum(dim=-1).mean() + (trade ** 2).sum(dim=-1).mean(), logits.new_zeros(())
    elif config.get("simple_ppo") and coef is not None:
        n = config["num_trade_actions"]
        normal, trade = logits[:, :-n], logits[:, -n:]
    else:
        return (logits ** 2).sum(dim=-1).mean(), logits.new_zeros(())
    return (normal ** 2).sum(dim=-1).mean(), (trade ** 2).sum(dim=-1).mean()


def policy_entropy(config, probs, log_probs, flat_mask):
    """方策のエントロピーを（手を選ぶ分, 提案の中身の分）に分けて返す。どちらもバッチの平均で、係数はまだかけない。

    probs・log_probs [B, A]：平らな行動の確率と対数確率（マスク済み）。足すと、行動全体のエントロピーになる：
      全体 = 「通常の手 ＋ 提案する」のエントロピー ＋ 提案する確率 × 提案の中身のエントロピー
    - --trade_entropy_coef があるとき（two_stage の既定は 0）：2つに分ける。1つ目の範囲は HTA と同じ 374 通り。
      2つ目にも --entropy_coef をかけると、提案の中身がぼやけるうえ、「提案する」を選ぶだけで得になる
      （0.01 × log 180 ＝ アドバンテージ 0.05 相当。2026-12-26、docs/trade_two_stage.md）
    - ないとき（HTA・交易なし・flat の既定）：従来どおり、全体を1つ目に入れる
    """
    mask = flat_mask.float()
    total = (-(probs * log_probs) * mask).sum(dim=-1)
    if config.get("trade_entropy_coef") is None:
        return total.mean(), total.new_zeros(())
    n = config["num_trade_actions"]
    normal = (-(probs[:, :-n] * log_probs[:, :-n]) * mask[:, :-n]).sum(dim=-1)
    lp_propose = torch.logsumexp(log_probs[:, -n:], dim=-1)  # 合法な交易がなければ約 −1e9 で、確率は 0
    choose = normal - lp_propose.exp() * lp_propose
    return choose.mean(), (total - choose).mean()


@torch.no_grad()
def trade_spread(log_probs, flat_mask, num_trade_actions):
    """交易の提案が、どれだけでたらめに近いか。(散らばり, 1位の確率, でたらめなときの1位の確率) の平均。

    log_probs [B, M+T]：平らな行動の対数確率。提案の中での確率に直して、エントロピー ÷ log(合法な提案の数) を取る。
    1.0 なら完全にでたらめ。合法な提案が2通り以上ある行だけを使い、なければ None。
    """
    mask = flat_mask[:, -num_trade_actions:].bool()
    count = mask.sum(dim=1)
    rows = count >= 2
    if not rows.any():
        return None
    mask, count = mask[rows], count[rows].float()
    lp = F.log_softmax(log_probs[rows][:, -num_trade_actions:].float().masked_fill(~mask, MIN_VAL), dim=-1)
    p = lp.exp()
    entropy = -(p * lp).masked_fill(~mask, 0.0).sum(dim=-1)
    return (entropy / count.log()).mean().item(), p.max(dim=-1).values.mean().item(), (1.0 / count).mean().item()
