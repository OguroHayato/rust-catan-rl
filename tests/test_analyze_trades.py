"""評価の記録から交易を集計する script/analyze_trades.py のテスト（手で確かめられる小さな記録）"""

import os
import sys

import pytest

pytest.importorskip("pycatan")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "script"))
import analyze_trades as at  # noqa: E402


def test_board_ids():
    nodes = at.node_resources([1] * 37)
    assert len(set(at.HEX_IDS)) == 37
    land = [6, 7, 8] + [11, 12, 13]  # 段の内側のタイルは陸。隣り合うタイルは頂点を2つ共有する
    a, b = ({at.HEX_IDS[i] + d for d in at.HEX_TO_NODES} for i in land[:2])
    assert len(a & b) == 2
    assert max(sum(v) for v in nodes.values()) == 3  # 1つの頂点に接するタイルは3つまで


def test_hidden_steal_and_discard_keep_every_possible_hand():
    h = at.Hand()
    h.change((2, 0, 1, 0, 0))
    h.lose_unknown(1)  # 土か羊のどちらかを1枚取られた
    assert h.hands == {(1, 0, 1, 0, 0), (2, 0, 0, 0, 0)}
    assert [h.can_pay(n) for n in ((1, 0, 0, 0, 0), (0, 0, 1, 0, 0), (0, 1, 0, 0, 0))] == ["yes", "maybe", "no"]
    h.change((0, 0, -1, 0, 0))  # 羊を使ったので、取られたのは土だったと分かる
    assert h.hands == {(1, 0, 0, 0, 0)} and h.mismatch == 0
    h.change((0, 0, 0, 0, -1))  # 持っていないものは使えない → 矛盾として数える
    assert h.mismatch == 1


def test_trades_are_read_from_messages():
    recv = [
        "1026|g,0,15", "1028|g,8", "1092|g|2|0|1|1|1|0|2|2|2|4",  # 席0が土1、席2が麦2
        "1041|g,0,false,false,true,false,1,0,0,0,0,0,0,0,1,0",  # 自分（席0）→ 席2：土を渡して麦がほしい
        "1039|g,2,0,1,0,0,0,0,0,0,0,1,0",  # 席2が受けた
        "1026|g,2,15", "1028|g,3",
        "1041|g,2,true,false,false,false,1,0,0,0,0,0,0,0,1,0",  # 席2 → 自分：土を渡して麦がほしい
    ]
    messages = [[0, "<", m] for m in recv] + [[1, ">", "1039|g,0,2"], [2, "<", "1039|g,0,2,1,0,0,0,0,0,0,0,1,0"],
                                              [3, "<", "1009|g,2,1,100"]]
    g = at.analyze_game({"seat": 0, "messages": messages})
    (offer,), (got,) = g["offers"], g["received"]
    assert (offer["target"], offer["can"], offer["result"]) == (2, "yes", "accepted")
    assert (got["from"], got["can"], got["accept"], got["done"], got["hand"]) == (2, "yes", True, True, (0, 0, 0, 1, 0))
    assert g["turns"] == 2 and g["turn_log"][1] == [2, 0, 1, 0, 0] and g["count_mismatch"] == 0
