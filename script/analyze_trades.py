"""評価の記録（--save_messages）から、自分のボットの交易を集計する（docs/evaluation.md 2-2）。

    python script/analyze_trades.py --dir results --id gtb_2000 --out trades_gtb_2000.json
    python script/summarize_trades.py GT-B=trades_gtb_2000.json HTA=trades_hta_trade_2000.json

相手の手札は、公開情報（最初の配置、サイコロ、建設、銀行・港、交易、盗賊、捨て札の枚数）から「ありうる手札の集合」として席ごとに追う。
相手どうしの盗賊と相手の捨て札は種類が見えないので、その分だけ候補が増える。したがって
  - 候補のどれにも求める資源がない → その相手は確実に応じられない（"no"）
  - 候補の全部に求める資源がある → 確実に応じられる（"yes"）
  - それ以外 → 公開情報だけでは分からない（"maybe"）
検算：サイコロ・独占のたびにサーバーが知らせる枚数と、候補の枚数が合うかを数える（count_mismatch）。
資源の並びは JSettlers の順（土・鉱石・羊・麦・木）。
"""

import argparse
import collections
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

from pycatan.jsettlers.message_log import read_message_log

ZERO = (0,) * 5
# JSettlers の4人用の盤面で、メッセージに出てくる番号。タイルは上の段から左→右に並び、右隣は +0x22。
# 段ごとの（左端の番号、海を含むタイルの数）。頂点の番号は、タイルの番号からの差が6通り
HEX_ROWS = ((0x17, 4), (0x15, 5), (0x13, 6), (0x11, 7), (0x31, 6), (0x51, 5), (0x71, 4))
HEX_IDS = [first + 0x22 * i for first, n in HEX_ROWS for i in range(n)]
HEX_TO_NODES = (0x01, 0x12, 0x21, 0x10, -0x01, -0x10)
MAX_HANDS = 20000  # 候補がこれを超えたら、その席は「分からない」にする


class Hand:
    """1つの席の、ありうる手札の集合"""

    def __init__(self):
        self.hands = {ZERO}
        self.mismatch = 0
        self.checked = 0

    def _set(self, hands):
        if not hands:  # 記録と矛盾した。数えたうえで、そのまま続ける
            self.mismatch += 1
            return
        self.hands = hands

    def change(self, delta):
        if len(self.hands) <= MAX_HANDS:
            out = {tuple(a + b for a, b in zip(h, delta)) for h in self.hands}
            self._set({h for h in out if min(h) >= 0})

    def lose_unknown(self, k):
        hands = self.hands
        for _ in range(k):
            hands = {h[:i] + (h[i] - 1,) + h[i + 1:] for h in hands for i in range(5) if h[i] > 0}
        self._set(hands)

    def gain_one_of(self, kinds):
        self._set({h[:i] + (h[i] + 1,) + h[i + 1:] for h in self.hands for i in kinds})

    def set_kind(self, i, n):
        self._set({h[:i] + (n,) + h[i + 1:] for h in self.hands})

    def check_count(self, n):
        self.checked += 1
        self._set({h for h in self.hands if sum(h) == n})

    def kinds(self):
        return [i for i in range(5) if any(h[i] for h in self.hands)]

    def can_pay(self, need):
        ok = sum(all(a >= b for a, b in zip(h, need)) for h in self.hands)
        return "no" if ok == 0 else "yes" if ok == len(self.hands) else "maybe"


def ints(parts):
    return tuple(int(x) for x in parts)


def node_resources(layout):
    """頂点の番号 → 周りのタイルから1つずつもらう資源（最初の配置の2つ目の開拓地でもらう分。通知は来ない）"""
    out = collections.defaultdict(lambda: [0] * 5)
    for hex_id, kind in zip(HEX_IDS, layout):
        if 1 <= kind <= 5:  # メッセージでは 0 が砂漠、6 が海、7 以上が港
            for d in HEX_TO_NODES:
                out[hex_id + d][kind - 1] += 1
    return out


def analyze_game(game):
    me = game["seat"]
    hands = [Hand() for _ in range(4)]
    turn = -1  # サイコロを振った回数
    current = None
    out = {"turns": 0, "offers": [], "received": [], "bank": [], "others_trades": 0, "others_offers": 0,
           "own_hand_checked": 0, "own_hand_mismatch": 0,
           "turn_log": []}  # 手番ごとの [相対の席, 道, 開拓地, 都市, 開発カードの購入]
    settlements = [0] * 4  # 最初の配置で置いた開拓地の数
    points = [0] * 4  # 盤面の得点（開拓地1、都市2）
    bonus = {5: None, 6: None}  # 最大騎士力（5）・最長交易路（6）を持つ席
    def public_vp(p):
        return points[p] + 2 * sum(holder == p for holder in bonus.values())
    pending = None  # 返事を待っている自分の提案
    incoming = None  # 自分に来ている提案
    for _, direction, message in game["messages"]:
        if "|" not in message:
            continue
        kind, body = message.split("|", 1)
        a = body.replace("|", ",").split(",")
        if direction == ">":
            if incoming is not None and kind in ("1039", "1037"):
                incoming["accept"] = kind == "1039"
                incoming = None
            continue
        if kind == "1009" and a[2] in ("1", "2"):
            points[int(a[1])] += 1  # 都市は開拓地の上に建つので、どちらも +1
        if kind == "1096":
            for i in range(1, len(a) - 1, 2):
                if int(a[i]) in bonus:
                    bonus[int(a[i])] = int(a[i + 1])
        if kind == "1014":
            start_resources = node_resources(ints(a[1:38]))
        elif kind == "1009" and turn < 0 and a[2] == "1":
            p = int(a[1])
            settlements[p] += 1
            if settlements[p] == 2:
                hands[p].change(start_resources[int(a[3])])
        elif kind == "1009" and turn >= 0:
            out["turn_log"][-1][1 + int(a[2])] += 1
        elif kind == "1046" and a[2] == "0" and turn >= 0:
            out["turn_log"][-1][4] += 1
        elif kind == "1026":
            current = int(a[1])
            pending = incoming = None
        elif kind == "1028":
            if int(a[1]) > 0:
                turn += 1
                out["turn_log"].append([(current - me) % 4, 0, 0, 0, 0])
        elif kind == "1092":  # サイコロの収入：席、増えたあとの枚数、(枚数, 種類)…、0
            i = 2
            for _ in range(int(a[1])):
                p, count = int(a[i]), int(a[i + 1])
                i += 2
                gain = [0] * 5
                while i < len(a) and a[i] != "0":  # 最後の席には 0 が付かない
                    gain[int(a[i + 1]) - 1] += int(a[i])
                    i += 2
                i += 1
                hands[p].change(gain)
                hands[p].check_count(count)
        elif kind in ("1024", "1086"):
            p, action = int(a[1]), int(a[2])
            pairs = [(int(a[i]), int(a[i + 1])) for i in range(3, len(a) - 1, 2)]
            res = {k: v for k, v in pairs if 1 <= k <= 5}
            if p < 0 or not res:
                continue
            if action == 100 and len(res) == 5:  # 自分の手札の全部の内訳
                truth = tuple(res[k] for k in range(1, 6))
                out["own_hand_checked"] += 1
                out["own_hand_mismatch"] += hands[p].hands != {truth}
                hands[p].hands = {truth}
            elif action == 100:
                for k, v in res.items():
                    hands[p].set_kind(k - 1, v)
            else:
                sign = 1 if action == 101 else -1
                hands[p].change([sign * res.get(k, 0) for k in range(1, 6)])
        elif kind == "1063":
            hands[int(a[1])].check_count(int(a[2]))
        elif kind == "1052":
            hands[int(a[6])].change(ints(a[1:6]))
        elif kind == "1033":
            p = int(a[1][1:])
            known, unknown = ints(a[2:7]), int(a[7])
            hands[p].change([-x for x in known])
            if unknown:
                hands[p].lose_unknown(unknown)
        elif kind == "1102" and a[3] == "R":
            thief, victim, res = int(a[1]), int(a[2]), int(a[4])
            if 1 <= res <= 5:
                delta = [int(k == res - 1) for k in range(5)]
                hands[thief].change(delta)
                hands[victim].change([-x for x in delta])
            elif int(a[5]) > 0:
                kinds = hands[victim].kinds()
                hands[victim].lose_unknown(1)
                hands[thief].gain_one_of(kinds)
        elif kind == "1040":
            give, get, p = ints(a[1:6]), ints(a[6:11]), int(a[11])
            if p >= 0:
                hands[p].change([y - x for x, y in zip(give, get)])
                if p == me:
                    out["bank"].append(sum(give) / max(1, sum(get)))
        elif kind == "1041":
            p, to = int(a[1]), [x == "true" for x in a[2:6]]
            give, get = ints(a[6:11]), ints(a[11:16])
            if p == me:
                target = to.index(True)
                pending = {"turn": turn, "give": give, "get": get, "target": (target - me) % 4,
                           "can": hands[target].can_pay(get),
                           "can_others": [hands[q].can_pay(get) for q in range(4) if q not in (me, target)],
                           "candidates": len(hands[target].hands),
                           "target_cards": sum(next(iter(hands[target].hands))),
                           "vp_me": public_vp(me), "vp_target": public_vp(target), "result": "none"}
                out["offers"].append(pending)
            else:
                if pending is not None and pending["result"] == "none":
                    pending["result"], pending = "countered", None
                if current == p:
                    out["others_offers"] += 1
                if to[me]:
                    (hand,) = hands[me].hands if len(hands[me].hands) == 1 else (None,)
                    incoming = {"turn": turn, "give": get, "get": give, "from": (p - me) % 4, "own_turn": current == me,
                                "can": hands[me].can_pay(get), "hand": hand, "accept": None, "done": False,
                                "vp_me": public_vp(me), "vp_from": public_vp(p),
                                "vp_max": max(public_vp(q) for q in range(4) if q != me)}
                    out["received"].append(incoming)
        elif kind == "1039":
            accepter, proposer = int(a[1]), int(a[2])
            to_accepter, to_proposer = ints(a[3:8]), ints(a[8:13])
            hands[accepter].change([x - y for x, y in zip(to_accepter, to_proposer)])
            hands[proposer].change([y - x for x, y in zip(to_accepter, to_proposer)])
            if proposer == me and pending is not None:
                pending["result"], pending = "accepted", None
            elif accepter == me:
                out["received"][-1]["done"] = True
            elif me not in (accepter, proposer):
                out["others_trades"] += 1
        elif kind == "1037":
            if pending is not None and (int(a[1]) - me) % 4 == pending["target"]:
                pending["result"], pending = "declined", None
    out["turns"] = turn + 1
    out["public_vp"] = [public_vp((me + k) % 4) for k in range(4)]
    out["count_checked"] = sum(h.checked for h in hands)
    out["count_mismatch"] = sum(h.mismatch for h in hands)
    return out


def analyze_file(path):
    return [(os.path.basename(path), g["game_name"], analyze_game(g)) for g in read_message_log(path)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="results")
    ap.add_argument("--id", required=True, help="評価の id（results_<id>_all.json と messages_<id>_w*.jsonl.zst）")
    ap.add_argument("--out", required=True, help="1局ごとの集計を書くファイル（JSON）")
    args = ap.parse_args()
    with open(os.path.join(args.dir, f"results_{args.id}_all.json")) as f:
        results = {(r["message_log"], r["game_name"]): r for r in json.load(f)}
    files = sorted(glob.glob(os.path.join(args.dir, f"messages_{args.id}_w*.jsonl.zst")))
    with ProcessPoolExecutor() as ex:
        games = [x for part in ex.map(analyze_file, files) for x in part]
    assert len(games) == len(results), (len(games), len(results))
    rows = []
    for name, game_name, g in games:
        r = results[(name, game_name)]
        logs = collections.Counter((t["type"], t.get("result") or t.get("action")) for t in r["trade_logs"])
        g.update(win=r["winner"] == "MyBot_1", winner=(r["winner_seat"] - r["seat_assignments"]["MyBot_1"]) % 4, vp=r["scores"].get("MyBot_1"),
                 log_offers=sum(v for (k, _), v in logs.items() if k == "OFFER"),
                 log_offers_accepted=logs[("OFFER", "ACCEPTED")], log_received=sum(v for (k, _), v in logs.items() if k == "RECEIVE"),
                 log_accept=logs[("RECEIVE_RESPONSE", "ACCEPT")])
        rows.append(g)
    with open(args.out, "w") as f:
        json.dump(rows, f)
    checks = {k: sum(g[k] for g in rows) for k in ("count_checked", "count_mismatch", "own_hand_checked", "own_hand_mismatch")}
    print(args.id, len(rows), "局", checks)
    print("  結果のJSONとの照合（記録 / JSON）：提案", sum(len(g["offers"]) for g in rows), "/", sum(g["log_offers"] for g in rows),
          "成立", sum(o["result"] == "accepted" for g in rows for o in g["offers"]), "/", sum(g["log_offers_accepted"] for g in rows),
          "受信", sum(len(g["received"]) for g in rows), "/", sum(g["log_received"] for g in rows),
          "受諾", sum(bool(o["accept"]) for g in rows for o in g["received"]), "/", sum(g["log_accept"] for g in rows))


if __name__ == "__main__":
    main()
