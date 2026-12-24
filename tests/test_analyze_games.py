"""対局の全体の統計 script/analyze_games.py のテスト（手で確かめられる小さな盤面と記録）"""

import os
import sys

import pytest

pytest.importorskip("pycatan")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "script"))
import analyze_games as ag  # noqa: E402

LAND = [i for i, h in enumerate(ag.HEX_IDS) if h in (  # 陸のタイル19枚の位置
    0x37, 0x59, 0x7B, 0x35, 0x57, 0x79, 0x9B, 0x33, 0x55, 0x77, 0x99, 0xBB, 0x53, 0x75, 0x97, 0xB9, 0x73, 0x95, 0xB7)]


def board(kinds=None, numbers=None, ports=None, robber=0x77):
    """陸は全部「土の6」。kinds・numbers・ports でタイルの番号ごとに変える"""
    layout, number = [6] * 37, [-1] * 37
    for i in LAND:
        layout[i], number[i] = 1, 4  # 4 は6の目
    for table, target in ((kinds, layout), (numbers, number), (ports, layout)):
        for hex_id, v in (table or {}).items():
            target[ag.HEX_IDS.index(hex_id)] = v
    return "1014|g," + ",".join(map(str, layout + number + [robber]))


def test_parse_board():
    a = board({0x77: 0, 0x55: 4}, {0x77: -1, 0x55: 9}, {0x17: 9, 0x5B: (4 << 4) | 5}).split("|")[1].split(",")
    tiles, nodes, ports, robber = ag.parse_board(a)
    assert len(tiles) == 18 and robber == 0x77 and 0x77 not in tiles
    assert tiles[0x55] == (3, 12) and tiles[0x37] == (0, 6)
    assert len(nodes) == 54
    # 左上の海のタイル（向き3＝右下）の港は3対1、上の海のタイル（向き4＝左下）の港は木の2対1。どちらも陸に接する頂点が2つ
    assert sorted(ports.values()) == [0, 0, 5, 5]
    assert all(n in nodes for n in ports)


def test_income_flows_and_points():
    first, second = 0x55 + 0x01, 0x55 - 0x01  # 0x55 のタイルの上と左下の頂点
    recv = [board({0x55: 4}, {0x55: 9}), "1026|g,0,5"]
    recv += [f"1009|g,{p},1,{n}" for p, n in ((0, first), (1, 0x99 + 0x01), (2, 0x9B + 0x01), (3, 0xB7 + 0x21), (3, 0x95 + 0x10),
                                              (2, 0x7B + 0x01), (1, 0xBB + 0x21), (0, second))]
    recv += ["1026|g,0,15", "1028|g,12", "1092|g|1|0|5|2|4",  # 0x55 は麦の12。2つの開拓地で2枚（最初の3枚と合わせて5枚）
             "1046|g,0,0,4", "1086|g|0|102|2|1|3|1|4|1",  # 開発カード（勝利点）を3枚で買った
             "1009|g,0,2," + str(first),  # 都市
             "1040|g,0,0,0,2,0,0,0,0,0,1,0",  # 銀行：2枚出して1枚もらった
             "1046|g,0,3,4", "1061|g,4,2,2,2,true,true,true,true"]
    g = ag.analyze_game({"seat": 0, "messages": [[0, "<", m] for m in recv]})
    s = g["seats"][0]
    start = s["start"]
    assert start == 3 and s["dice"] == 2 and s["income"] == [0, 0, 0, 2, 0]
    assert (s["spent"], s["bank_out"], s["bank_in"], s["left"]) == (3, 2, 1, start + 2 - 3 - 2 + 1)
    assert (s["settlements"], s["cities"], s["vp_cards"], s["score"]) == (2, 1, 1, 4)
    assert g["check"].get("dice", 0) == g["check"].get("count", 0) == g["check"].get("score", 0) == g["check"].get("hidden", 0) == 0
    assert g["vp_log"] == [[2, 2, 2, 2], [3, 2, 2, 2]] and g["hidden_log"] == [0, 1] and ag.my_vp(g, 1) == 4
