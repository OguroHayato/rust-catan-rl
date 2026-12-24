"""評価の記録（--save_messages）から、対局の全体の統計をモデルごとに並べる（docs/evaluation.md 2-3）。

    python script/analyze_games.py --dir results GT=gt_tanh_2000 GT-B=gtb_2000 --compare GT-B,GT

配置・建設・資源の出入り・得点の内訳を、4席すべてについて集計する。± は95%の幅（局を単位にした標準誤差の1.96倍）で、
学習ごとのばらつきは入っていない。
検算（数を毎回表示する）：
  - dice   盤面の数字・建物・盗賊から計算したサイコロの収入が、サーバーの知らせた収入と一致しない回数（銀行の在庫切れでもずれる）
  - count  資源の出入りを足した枚数が、サーバーの知らせた枚数と一致しない回数
  - score  開拓地・都市・最長交易路・最大騎士力・勝利点カードの合計が、最終得点と一致しない席の数
  - hidden 自分が引いた勝利点カードの数が、決着のあとに公開された数と一致しない局の数
"""

import argparse
import collections
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from analyze_trades import HEX_IDS, HEX_TO_NODES, ints
from pycatan.jsettlers.message_log import read_message_log

# 盤面のメッセージ（1014）の数字の符号 → サイコロの目、目 → 出やすさ（36回中の回数）
DICE = (2, 3, 4, 5, 6, 8, 9, 10, 11, 12)
PIPS = {n: 6 - abs(7 - n) for n in DICE}
FLOWS = ("start", "dice", "steal", "robbed", "discard", "card", "monopolized", "bank_out", "bank_in", "trade_out", "trade_in", "spent")


def parse_board(a):
    """1014 の中身 → (タイル→(資源0〜4, 目), 頂点→タイルのリスト, 頂点→港（0 は3対1、1〜5 は資源の2対1）, 盗賊のタイル)"""
    layout, numbers = ints(a[1:38]), ints(a[38:75])
    tiles, nodes, ports = {}, collections.defaultdict(list), {}
    for hex_id, kind, number in zip(HEX_IDS, layout, numbers):
        around = [hex_id + d for d in HEX_TO_NODES]
        if 1 <= kind <= 5:
            tiles[hex_id] = (kind - 1, DICE[number])
            for node in around:
                nodes[node].append(hex_id)
        elif kind >= 7:  # 港のタイル。向き（1〜6）の辺の両端の頂点が港に接する
            face, port = (kind - 6, 0) if kind <= 12 else (kind >> 4, kind & 15)
            for node in (around[face - 1], around[face % 6]):
                ports[node] = port
    return tiles, nodes, ports, int(a[75])


def analyze_game(game):
    me = game["seat"]
    seats = [{**dict.fromkeys(FLOWS, 0), "blocked": 0, "roads": 0, "cities": 0, "dev": 0, "knights": 0, "vp_cards": 0,
              "nodes": [], "settle_turn": [], "city_turn": [], "dev_turn": [], "own_turns": 0, "vp_at": [], "bank": [], "ports": 0}
             for _ in range(4)]
    income = [[0] * 5 for _ in range(4)]  # サイコロの収入の内訳
    buildings = [{} for _ in range(4)]  # 頂点 → 1（開拓地）/ 2（都市）
    bonus = {5: -1, 6: -1}  # 最大騎士力 / 最長交易路 を持つ席
    check = collections.Counter()
    turns, current, first, expected, scores = 0, None, None, None, None
    hidden, hidden_log = 0, []  # 自分が持っている勝利点カードの枚数（ほかの席の分は終わるまで見えない）
    vp_log, trade_log, robber_log = [], [], []  # サイコロごとの公開の得点（4席）／成立した交易 [何回目のサイコロ, 受けた席, 出した席]／盗賊 [何回目, 動かした席, 盗まれた席]

    def count(p):
        s = seats[p]
        return sum(s[k] for k in ("start", "dice", "steal", "card", "bank_in", "trade_in")) - sum(
            s[k] for k in ("robbed", "discard", "monopolized", "bank_out", "trade_out", "spent"))

    def public_vp(p):
        return sum(buildings[p].values()) + 2 * sum(holder == p for holder in bonus.values())

    for _, direction, message in game["messages"]:
        if direction != "<" or "|" not in message:
            continue
        kind, body = message.split("|", 1)
        a = body.replace("|", ",").split(",")
        if kind == "1014":
            tiles, nodes, ports, robber = parse_board(a)
        elif kind == "1026":
            current = int(a[1])
        elif kind == "1009":
            p, piece, node = int(a[1]), int(a[2]), int(a[3])
            s = seats[p]
            if piece == 0:
                s["roads"] += 1
                continue
            buildings[p][node] = piece
            if piece == 2:
                s["cities"] += 1
                s["city_turn"].append(s["own_turns"])
                continue
            s["nodes"].append(node)
            s["settle_turn"].append(s["own_turns"])
            if len(s["nodes"]) == 1 and first is None:
                first = p
            if len(s["nodes"]) == 2:
                s["start"] = len(nodes[node])
        elif kind == "1028" and int(a[1]) > 0:
            roll = int(a[1])
            turns += 1
            vp_log.append([public_vp(p) for p in range(4)])
            hidden_log.append(hidden)
            s = seats[current]
            s["vp_at"].append(public_vp(current))  # 手番の始め（サイコロのとき）の公開の得点
            s["own_turns"] += 1
            expected = [[0] * 5 for _ in range(4)]
            for p in range(4):
                for node, size in buildings[p].items():
                    for tile in nodes[node]:
                        res, number = tiles[tile]
                        if number == roll:
                            if tile == robber:
                                seats[p]["blocked"] += size
                            else:
                                expected[p][res] += size
            check["rolls"] += 1
            total = sum(map(sum, expected))
            if total == 0:
                expected = None
        elif kind == "1092":
            got, i, announced = [[0] * 5 for _ in range(4)], 2, {}
            for _ in range(int(a[1])):
                p, announced[int(a[i])] = int(a[i]), int(a[i + 1])
                i += 2
                while i < len(a) and a[i] != "0":
                    got[p][int(a[i + 1]) - 1] += int(a[i])
                    i += 2
                i += 1
            check["dice"] += got != expected
            expected = None
            for p, n in announced.items():
                seats[p]["dice"] += sum(got[p])
                income[p] = [x + y for x, y in zip(income[p], got[p])]
                check["counted"] += 1
                check["count"] += count(p) != n
        elif kind in ("1024", "1086"):
            p, action = int(a[1]), int(a[2])
            amount = sum(int(a[i + 1]) for i in range(3, len(a) - 1, 2) if 1 <= int(a[i]) <= 5)
            if p >= 0 and action == 101:
                seats[p]["card"] += amount  # 独占で集めた分
            elif p >= 0 and action == 102:
                seats[p]["spent"] += amount
        elif kind == "1063":  # 独占された席の残りの枚数
            p = int(a[1])
            seats[p]["monopolized"] += count(p) - int(a[2])
        elif kind == "1052":
            seats[int(a[6])]["card"] += sum(ints(a[1:6]))
        elif kind == "1033":
            seats[int(a[1][1:])]["discard"] += sum(ints(a[2:8]))
        elif kind == "1034":
            robber = int(a[2])
        elif kind == "1102" and a[3] == "R":
            n = int(a[5])
            robber_log.append([turns, int(a[1]), int(a[2])])
            seats[int(a[1])]["steal"] += n
            seats[int(a[2])]["robbed"] += n
        elif kind == "1040" and int(a[11]) >= 0:
            s, give, get = seats[int(a[11])], sum(ints(a[1:6])), sum(ints(a[6:11]))
            s["bank_out"] += give
            s["bank_in"] += get
            s["bank"].append(round(give / max(1, get)))
        elif kind == "1039":
            accepter, proposer = int(a[1]), int(a[2])
            trade_log.append([turns, accepter, proposer])
            for p, gain, loss in ((accepter, a[3:8], a[8:13]), (proposer, a[8:13], a[3:8])):
                seats[p]["trade_in"] += sum(ints(gain))
                seats[p]["trade_out"] += sum(ints(loss))
        elif kind == "1046":
            s, action, cards = seats[int(a[1])], int(a[2]), ints(a[3:])
            if action == 0:
                s["dev"] += 1
                s["dev_turn"].append(s["own_turns"])
                hidden += int(a[1]) == me and 4 <= cards[0] <= 8
            elif action == 1:
                s["knights"] += cards.count(9)
            elif action == 3:  # 決着のあとに公開される勝利点カード
                s["vp_cards"] += sum(4 <= c <= 8 for c in cards)
        elif kind == "1096":
            for i in range(1, len(a) - 1, 2):
                if int(a[i]) in bonus:
                    bonus[int(a[i])] = int(a[i + 1])
        elif kind == "1061" and a[1] != "t2":
            scores = ints(a[1:5])

    for p, s in enumerate(seats):
        start = [t for node in s["nodes"][:2] for t in nodes[node]]
        s["pips"] = sum(PIPS[tiles[t][1]] for t in start)
        s["pips_by"] = [sum(PIPS[tiles[t][1]] for t in start if tiles[t][0] == r) for r in range(5)]
        s["kinds"] = len({tiles[t][0] for t in start})
        s["start_port"] = max((2 if ports[n] else 1 for n in s["nodes"][:2] if n in ports), default=0)  # 0 なし、1 3対1、2 2対1
        s["port2"] = any(ports.get(n, 0) > 0 for n in s["nodes"])
        s["port_any"] = any(n in ports for n in s["nodes"])
        s["settlements"] = len(s.pop("nodes"))
        s["army"], s["road"] = bonus[5] == p, bonus[6] == p
        s["left"] = count(p)
        s["income"] = income[p]
        s["score"] = scores[p]
        check["seats"] += 1
        check["score"] += public_vp(p) + s["vp_cards"] != scores[p]
    order = [(me + k) % 4 for k in range(4)]  # 以下、席は自分から見た相対順（0＝自分）
    vp_log.append([public_vp(p) for p in range(4)])
    hidden_log.append(hidden)
    check["hidden"] += hidden != seats[me]["vp_cards"]
    return {"turns": turns, "order": (me - first) % 4, "seats": [seats[p] for p in order], "check": dict(check),
            "hidden_log": hidden_log, "vp_log": [[v[p] for p in order] for v in vp_log],
            "trade_log": [[t, (x - me) % 4, (y - me) % 4] for t, x, y in trade_log],
            "robber_log": [[t, (x - me) % 4, (y - me) % 4] for t, x, y in robber_log]}


def analyze_file(path):
    return [(os.path.basename(path), g["game_name"], analyze_game(g)) for g in read_message_log(path)]


def load(directory, run_id, ex):
    with open(os.path.join(directory, f"results_{run_id}_all.json")) as f:
        results = {(r["message_log"], r["game_name"]): r for r in json.load(f)}
    rows = []
    for part in ex.map(analyze_file, sorted(glob.glob(os.path.join(directory, f"messages_{run_id}_w*.jsonl.zst")))):
        for name, game_name, g in part:
            r = results.pop((name, game_name))
            g["win"] = r["winner"] == "MyBot_1"
            g["winner"] = (r["winner_seat"] - r["seat_assignments"]["MyBot_1"]) % 4
            assert g["seats"][0]["score"] == r["scores"]["MyBot_1"], (name, game_name)
            rows.append(g)
    assert not results, f"記録のない対局が {len(results)} 局ある"
    return rows


# ---- 表 ----

def reached(turns, k, by):  # k 個目を、自分の by 回目の手番までに建てたか
    return len(turns) >= k and turns[k - 1] <= by


def rows_of_table():
    me = lambda f: (lambda g: f(g["seats"][0]))  # noqa: E731
    bots = lambda f: (lambda g: float(np.mean([f(s) for s in g["seats"][1:]])))  # noqa: E731
    vp_at = lambda k: (lambda s: s["vp_at"][k - 1] if len(s["vp_at"]) >= k else s["score"])  # noqa: E731
    per10 = lambda key: (lambda g: 10 * g["seats"][0][key] / g["seats"][0]["own_turns"])  # noqa: E731
    lost, won = (lambda g: not g["win"]), (lambda g: g["win"])
    R = [("**勝敗**",), ("勝率", lambda g: g["win"], 1), ("平均点", me(lambda s: s["score"])),
         ("負けた局の自分の得点", me(lambda s: s["score"]), 0, lost), ("自分の手番の数（勝った局）", me(lambda s: s["own_turns"]), 0, won),
         ("自分の手番の数（負けた局）", me(lambda s: s["own_turns"]), 0, lost)]
    R += [(f"最初の配置が{k + 1}番目のときの勝率", lambda g: g["win"], 1, lambda g, k=k: g["order"] == k) for k in range(4)]
    R += [("**得点の内訳（点）**",), ("開拓地", me(lambda s: s["settlements"] - s["cities"])), ("都市", me(lambda s: 2 * s["cities"])),
          ("最長交易路", me(lambda s: 2 * s["road"])), ("最大騎士力", me(lambda s: 2 * s["army"])), ("勝利点カード", me(lambda s: s["vp_cards"])),
          ("**最初の配置（開拓地2つ）**",), ("出目の強さの合計", me(lambda s: s["pips"])), ("　SmartBot の平均", bots(lambda s: s["pips"])),
          ("資源の種類の数", me(lambda s: s["kinds"])), ("　SmartBot の平均", bots(lambda s: s["kinds"]))]
    R += [(f"　{name}の出目の強さ", me(lambda s, r=r: s["pips_by"][r])) for r, name in enumerate(("土", "鉱石", "羊", "麦", "木"))]
    R += [("港に接している", me(lambda s: s["start_port"] > 0), 1), ("　2対1の港", me(lambda s: s["start_port"] == 2), 1),
          ("**進み方**",), ("建てた開拓地（最初の2つを含む）", me(lambda s: s["settlements"])), ("建てた都市", me(lambda s: s["cities"])),
          ("道（最初の2本を含む）", me(lambda s: s["roads"])), ("買った開発カード", me(lambda s: s["dev"])), ("使った騎士", me(lambda s: s["knights"])),
          ("3つ目の開拓地を10手番目までに建てた", me(lambda s: reached(s["settle_turn"], 3, 10)), 1),
          ("最初の都市を10手番目までに建てた", me(lambda s: reached(s["city_turn"], 1, 10)), 1),
          ("公開の得点（自分の10手番目の始め）", me(vp_at(10))), ("　SmartBot の平均", bots(vp_at(10))),
          ("公開の得点（自分の15手番目の始め）", me(vp_at(15))), ("　SmartBot の平均", bots(vp_at(15))),
          ("最後までに2対1の港を持った", me(lambda s: s["port2"]), 1), ("最後までに何かの港を持った", me(lambda s: s["port_any"]), 1),
          ("**資源（自分の10手番あたりの枚数）**",), ("サイコロの収入", per10("dice")), ("盗賊に止められた収入", per10("blocked")),
          ("盗んだ", per10("steal")), ("盗まれた", per10("robbed")), ("7で捨てた", per10("discard")), ("独占・収穫で得た", per10("card")),
          ("独占で取られた", per10("monopolized")), ("銀行・港に出した", per10("bank_out")), ("銀行・港でもらった", per10("bank_in")),
          ("ほかの席に渡した", per10("trade_out")), ("ほかの席からもらった", per10("trade_in")), ("建設・開発カードに使った", per10("spent")),
          ("最後に余った枚数（1局）", me(lambda s: s["left"])), ("使った枚数 ÷ 得点（1局）", me(lambda s: s["spent"] / s["score"]))]
    return R


def print_table(models):
    print("| | " + " | ".join(models) + " |\n|---|" + "---|" * len(models))
    for label, *spec in rows_of_table():
        cells = []
        if spec:
            f, pct, games = spec[0], (spec[1] if len(spec) > 1 else 0), (spec[2] if len(spec) > 2 else lambda g: True)
            for rows in models.values():
                x = np.array([f(g) for g in rows if games(g)], float)
                m, w = x.mean(), 1.96 * x.std(ddof=1) / len(x) ** 0.5
                cells.append(f"{100 * m:.1f}%±{100 * w:.1f}" if pct else f"{m:.2f}±{w:.2f}")
        print(f"| {label} | " + " | ".join(cells or [""] * len(models)) + " |")


def my_vp(g, t):  # t 回目のサイコロのときの自分の得点（隠れた勝利点カードも含む）
    return g["vp_log"][t][0] + g["hidden_log"][t]


def print_compare(models, a, b, ahead=20):
    """自分の得点と、一番上の SmartBot の公開の得点が同じ局面どうしで、a と b の差を比べる（層ごとの差の重み付き平均）"""
    print(f"\n{a} − {b}\n\n| サイコロの回数 | 自分の得点の差 | 一番上の相手の得点の差 | 得点をそろえた勝率の差（pt） | 次の{ahead}回の自分の伸び | 次の{ahead}回の一番上の相手の伸び |\n|" + "---|" * 6)
    for t in (20, 40, 60):
        X = []
        for d, name in ((1, a), (0, b)):
            for g in models[name]:
                last = len(g["vp_log"]) - 1
                if t < last:  # まだ続いている局だけ
                    u = min(t + ahead, last)
                    opp, opp_u = max(g["vp_log"][t][1:]), max(g["vp_log"][u][1:])
                    X.append((d, my_vp(g, t), opp, 100 * g["win"], my_vp(g, u) - my_vp(g, t), opp_u - opp))
        X = np.array(X, float)
        _, k = np.unique(X[:, 1:3], axis=0, return_inverse=True)
        k = k.reshape(-1)
        center = lambda v: v - (np.bincount(k, v) / np.bincount(k))[k]  # noqa: E731
        d = center(X[:, 0])
        cells = [f"{X[X[:, 0] == 1, c].mean() - X[X[:, 0] == 0, c].mean():+.2f}" for c in (1, 2)]
        for c, digits in ((3, 1), (4, 2), (5, 2)):
            y = center(X[:, c])
            coef = d @ y / (d @ d)
            width = 1.96 * np.sqrt(d ** 2 @ (y - coef * d) ** 2) / (d @ d)
            cells.append(f"{coef:+.{digits}f}±{width:.{digits}f}")
        print(f"| {t} | " + " | ".join(cells) + " |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", metavar="名前=id")
    ap.add_argument("--dir", default="results")
    ap.add_argument("--compare", nargs="*", default=[], metavar="A,B", help="得点をそろえて A と B を比べる（例：GT-B,GT）")
    ap.add_argument("--out", help="1局ごとの集計を書くファイル（JSON）")
    args = ap.parse_args()
    with ProcessPoolExecutor() as ex:
        models = {name: load(args.dir, run_id, ex) for name, run_id in (r.split("=", 1) for r in args.runs)}
    for name, rows in models.items():
        check = sum((collections.Counter(g["check"]) for g in rows), collections.Counter())
        print(f"検算 {name}: {len(rows)}局  dice {check['dice']}/{check['rolls']}  count {check['count']}/{check['counted']}"
              f"  score {check['score']}/{check['seats']}  hidden {check['hidden']}/{len(rows)}")
    print()
    print_table(models)
    for pair in args.compare:
        print_compare(models, *pair.split(","))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(models, f)


if __name__ == "__main__":
    main()
