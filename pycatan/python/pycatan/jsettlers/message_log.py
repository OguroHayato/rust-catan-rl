"""JSettlers との対局で、自分のボットが送受信したメッセージを全部残す（評価のあとの分析用）。

結果の JSON（results_<id>_all.json）には、勝敗と自分の交易しか残らない。ここでは、ターン、サイコロ、配置、建設、
盗賊、開発カード、相手どうしの交易も含めて、サーバーから届いたものと自分が送ったものを、届いた順に残す。
見えるのは自分の席に届く情報だけで、相手が引いた開発カードの種類などの隠れた情報は入らない。

ファイルは .jsonl.zst。1局が1行で、1局ごとに独立した zstd のフレームとして追記する（途中で止まっても、
それまでの局は読める）。1行の中身：
    game_name, nickname, seat（頼んだ席）, finished（勝者が決まるまで残せたか）,
    messages: [[対局を作ってからの経過ミリ秒, "<"（受信）か ">"（送信）, メッセージ], ...]
"""

import io
import json
import time

import zstandard


class MessageLog:
    """path が None なら何もしない"""

    def __init__(self, path=None):
        self.path = path
        self._game = None

    def start(self, game_name, nickname, seat):
        """新しい対局の記録を始める。前の対局が終わっていなければ（時間切れなど）、finished=False で残す"""
        self.finish(finished=False)
        if self.path is None:
            return
        self._t0 = time.monotonic()
        self._game = {"game_name": game_name, "nickname": nickname, "seat": seat, "finished": False, "messages": []}

    def add(self, direction, message):
        if self._game is not None:
            self._game["messages"].append([round((time.monotonic() - self._t0) * 1000), direction, message])

    def finish(self, finished=True):
        """今の対局をファイルに書く。記録中の対局がなければ何もしない"""
        if self._game is None:
            return
        game, self._game = self._game, None
        game["finished"] = finished
        line = json.dumps(game, ensure_ascii=False, separators=(",", ":")) + "\n"
        with open(self.path, "ab") as f:
            f.write(zstandard.ZstdCompressor(level=10).compress(line.encode("utf-8")))


def read_message_log(path):
    """記録を1局ずつ返す（辞書。中身はこのファイルの先頭の説明）"""
    with open(path, "rb") as f:
        reader = zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True)
        for line in io.TextIOWrapper(reader, encoding="utf-8"):
            yield json.loads(line)
