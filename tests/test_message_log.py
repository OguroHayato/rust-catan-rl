"""JSettlers との対局のメッセージの記録（pycatan/jsettlers/message_log.py、--save_messages）のテスト。

実際の SmartBot との対局は、試運転で確かめる：
    python script/run_parallel_experiment.py --workers 1 --games 2 --cpu --id msgcheck --save_messages --trade
"""

import socket

import pytest

pytest.importorskip("pycatan")
pytest.importorskip("onnxruntime")
from pycatan.jsettlers import jsettlers_bot  # noqa: E402
from pycatan.jsettlers.jsettler_utils import read_java_utf, write_java_utf  # noqa: E402
from pycatan.jsettlers.message_log import MessageLog, read_message_log  # noqa: E402

GAME_OVER = "1061|g1,10,3,4,5,false,false,false,false"


def make_bot(path):
    """サーバーの代わりのソケットにつないだボット"""
    server, client = socket.socketpair()
    server.settimeout(5)
    client.settimeout(5)
    bot = jsettlers_bot.JSettlersBot("localhost", 0, "MyBot_1", "cookie", agent=None, message_log=path)
    bot.sock = client
    bot.requested_seat_num = 2
    bot.player_id = -1
    bot.seated_players = set()
    return bot, server


def play(bot, server, incoming):
    """サーバーから incoming が届いたときに、ボットが送ったメッセージを返す"""
    bot.create_game("g1")
    for m in incoming:
        write_java_utf(server, m)
        bot.handle_message(bot._recv())
    bot.sock.close()
    sent = []
    while True:
        try:
            sent.append(read_java_utf(server))
        except ConnectionError:
            return sent


def test_games_are_appended_and_read_back(tmp_path):
    path = str(tmp_path / "m.jsonl.zst")
    log = MessageLog(path)
    log.add("<", "対局の外のメッセージは残さない")
    log.start("g1", "MyBot_1", 0)
    log.add("<", "1026|g1,0,15")
    log.add(">", "1031|g1")
    log.finish()
    log.start("g2", "MyBot_1", 1)
    log.add("<", "1010|g2\x00-\x00日本語")
    log.start("g3", "MyBot_1", 2)  # g2 は終わらないまま次の対局へ
    log.finish()
    log.finish()  # 記録中の対局がなければ何も書かない
    games = list(read_message_log(path))
    assert [(g["game_name"], g["seat"], g["finished"]) for g in games] == [("g1", 0, True), ("g2", 1, False), ("g3", 2, True)]
    assert [m[1:] for m in games[0]["messages"]] == [["<", "1026|g1,0,15"], [">", "1031|g1"]]
    assert games[1]["messages"][0][2] == "1010|g2\x00-\x00日本語"


def test_bot_records_everything_before_reporting_the_winner(tmp_path, monkeypatch):
    """受信と送信が順番どおりに全部残る。親は RESULT: WINNER を読むとボットを止めることがあるので、
    その行を出す前に書き終えていること"""
    path = tmp_path / "m.jsonl.zst"
    written_at_result = []
    monkeypatch.setattr(jsettlers_bot, "print", lambda *a, **k: (
        written_at_result.append(path.exists()) if "RESULT: WINNER" in str(a[0]) else None), raising=False)
    bot, server = make_bot(str(path))
    incoming = ["1013|MyBot_1,-,-,g1", "1012|g1,robot 1,0,true", "1009|g1,0,1,139", "1028|g1,8", GAME_OVER]
    sent = play(bot, server, incoming)
    assert written_at_result == [True]
    (game,) = read_message_log(path)
    assert (game["game_name"], game["nickname"], game["seat"], game["finished"]) == ("g1", "MyBot_1", 2, True)
    assert [m for _, d, m in game["messages"] if d == "<"] == incoming
    # 勝者が決まったあとの LEAVEGAME（1011）だけは、書き終えたあとなので入らない
    assert [m for _, d, m in game["messages"] if d == ">"] == sent[:-1] and sent[-1] == "1011|g1"
    # 1013 を受け取ったら座る（1012 を送る）。届いた順に並ぶ
    assert [d for _, d, _ in game["messages"]] == [">", "<", ">", "<", "<", "<", "<"]
    times = [t for t, _, _ in game["messages"]]
    assert times == sorted(times)


def test_reconnect_messages_do_not_leak_into_an_unfinished_game(tmp_path, monkeypatch):
    path = str(tmp_path / "m.jsonl.zst")
    bot, server = make_bot(path)
    monkeypatch.setattr(jsettlers_bot.time, "sleep", lambda s: None)
    bot.create_game("g1")
    pairs = []

    def connect():
        pairs.append(socket.socketpair())
        bot.sock = pairs[-1][1]

    monkeypatch.setattr(bot, "connect", connect)
    bot.handle_command("CREATE g2 3")
    bot.message_log.finish()
    g1, g2 = read_message_log(path)
    assert (g1["game_name"], g1["finished"]) == ("g1", False) and (g2["game_name"], g2["seat"]) == ("g2", 3)
    for g in (g1, g2):
        assert [m[2].split("|")[0] for m in g["messages"]] == ["1013"]  # 認証（9998・1022）は残さない


def test_no_log_by_default(tmp_path, monkeypatch):
    """--save_messages を付けなければ、ファイルを開かず、送る内容も同じ"""
    monkeypatch.chdir(tmp_path)
    incoming = ["1013|MyBot_1,-,-,g1", "1012|g1,robot 1,0,true", GAME_OVER]
    without = play(*make_bot(None), incoming)
    assert list(tmp_path.iterdir()) == []
    assert without == play(*make_bot("m.jsonl.zst"), incoming)
