"""analyze_trades.py の出力を、モデルごとに並べた表にする（docs/evaluation.md 2-2）。

    python script/summarize_trades.py Xdim-B=trades_xdimb.json GT-B=trades_gtb.json HTA=trades_hta.json

± は95%の幅（局を単位にしたブートストラップ）。学習ごとのばらつきは入っていない。
「受けたとき」と「断ったとき」の差は、選んだ提案の違いも含む（受けたことによる効果とは限らない）。
"""

import sys

import numpy as np

BUILD, ANY = (2, 3), (1, 2, 3, 4)  # turn_log の列：開拓地・都市 / 道・開発カードも含めて何か


def rate(pairs, rng, n_boot=400):
    num, den = np.array(pairs, float).T
    i = rng.integers(0, len(num), (n_boot, len(num)))
    return num.sum() / max(1, den.sum()), 1.96 * (num[i].sum(1) / np.maximum(1, den[i].sum(1))).std()


def partner_built(g, o, kinds):
    turn = g["turn_log"][o["turn"]]
    return turn[0] == o["from"] and any(turn[k] for k in kinds)


def me_built_next(g, o, kinds):
    for turn in g["turn_log"][o["turn"] + 1:o["turn"] + 5]:
        if turn[0] == 0:
            return any(turn[k] for k in kinds)
    return False


def main():
    import json
    models = {}
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1)
        with open(path) as f:
            models[name] = json.load(f)
    if not models:
        sys.exit(__doc__)
    rng = np.random.default_rng(0)

    def row(label, f, pct=False, games=lambda g: True):
        cells = []
        for rows in models.values():
            r, w = rate([f(g) for g in rows if games(g)], rng)
            cells.append(f"{100 * r:.1f}%±{100 * w:.1f}" if pct else f"{r:.2f}±{w:.2f}")
        print(f"| {label} | " + " | ".join(cells) + " |")

    def share(label, items, num, den=lambda g, o: True, **kw):  # den に当たるもののうち num の割合
        row(label, lambda g: (sum(bool(num(g, o)) for o in items(g) if den(g, o)), sum(bool(den(g, o)) for o in items(g))),
            pct=True, **kw)

    def per_game(label, items, cond=lambda g, o: True):
        row(label, lambda g: (sum(bool(cond(g, o)) for o in items(g)), 1))

    offers = lambda g: g["offers"]  # noqa: E731
    received = lambda g: g["received"]  # noqa: E731
    payable = lambda g: [o for o in g["received"] if o["can"] == "yes" and o["accept"] is not None]  # noqa: E731
    size = lambda o: (sum(o["give"]), sum(o["get"]))  # noqa: E731

    print("| | " + " | ".join(models) + " |\n|---|" + "---|" * len(models))
    row("勝率", lambda g: (g["win"], 1), pct=True)
    row("手番の数（全員、1局）", lambda g: (g["turns"], 1))
    print("| **自分の提案** |" + " |" * len(models))
    per_game("提案（1局）", offers)
    per_game("成立（1局）", offers, lambda g, o: o["result"] == "accepted")
    share("成立した割合", offers, lambda g, o: o["result"] == "accepted")
    for can, label in (("no", "相手が確実に払えない提案"), ("maybe", "相手が払えるか分からない提案"), ("yes", "相手が確実に払える提案")):
        share(label, offers, lambda g, o: o["can"] == can)
    row("　比較：同じ提案をほかの2人に出したら、確実に払えない割合",
        lambda g: (sum(c == "no" for o in g["offers"] for c in o["can_others"]), 2 * len(g["offers"])), pct=True)
    share("3人とも確実に払えない提案", offers, lambda g, o: o["can"] == "no" and o["can_others"] == ["no", "no"])
    share("払えない相手を選んだが、ほかに確実に払える相手がいた提案", offers, lambda g, o: o["can"] == "no" and "yes" in o["can_others"])
    share("確実に払える相手への提案の成立率", offers, lambda g, o: o["result"] == "accepted", lambda g, o: o["can"] == "yes")
    for r in ((1, 1), (2, 1), (1, 2)):
        share(f"{r[0]}枚渡して{r[1]}枚もらう提案", offers, lambda g, o: size(o) == r)
        share("　その成立率", offers, lambda g, o: o["result"] == "accepted", lambda g, o: size(o) == r)
    print("| **来た提案** |" + " |" * len(models))
    per_game("来た提案（1局）", received)
    per_game("うち自分が払える（1局）", received, lambda g, o: o["can"] == "yes")
    per_game("受けて成立（1局）", received, lambda g, o: o["done"])
    share("払えるときに受ける割合", payable, lambda g, o: o["accept"])
    share("　同じ枚数の交換", payable, lambda g, o: o["accept"], lambda g, o: size(o)[0] == size(o)[1])
    share("　自分がもらう枚数のほうが多い", payable, lambda g, o: o["accept"], lambda g, o: size(o)[0] < size(o)[1])
    share("　相手の公開の得点が0〜3点", payable, lambda g, o: o["accept"], lambda g, o: o["vp_from"] <= 3)
    share("　相手の公開の得点が6点以上", payable, lambda g, o: o["accept"], lambda g, o: o["vp_from"] >= 6)
    print("| **交易のあと** |" + " |" * len(models))
    for who, f in (("相手がその手番で", partner_built), ("自分が次の手番で", me_built_next)):
        for kinds, what in ((BUILD, "開拓地か都市を建てた"), (ANY, "何か建てた・買った")):
            share(f"受けたとき：{who}{what}", payable, lambda g, o: f(g, o, kinds), lambda g, o: o["done"])
            share(f"断ったとき：{who}{what}", payable, lambda g, o: f(g, o, kinds), lambda g, o: not o["accept"])
    lost = lambda g: not g["win"]  # noqa: E731
    share("負けた局で、受けた交易の相手が勝者だった", received, lambda g, o: o["from"] == g["winner"], lambda g, o: o["done"], games=lost)
    share("負けた局で、断った提案の相手が勝者だった", payable, lambda g, o: o["from"] == g["winner"], lambda g, o: not o["accept"], games=lost)
    for label, games in (("勝った局", lambda g: g["win"]), ("負けた局", lost)):
        row(f"受けて成立（10手番あたり、{label}）", lambda g: (10 * sum(o["done"] for o in g["received"]), g["turns"]), games=games)
    print("| **銀行・港** |" + " |" * len(models))
    row("交換の回数（1局）", lambda g: (len(g["bank"]), 1))
    for r in (4, 3, 2):
        row(f"{r}対1の割合", lambda g: (sum(round(x) == r for x in g["bank"]), len(g["bank"])), pct=True)
    row("SmartBot どうしの交易（1局）", lambda g: (g["others_trades"], 1))


if __name__ == "__main__":
    main()
