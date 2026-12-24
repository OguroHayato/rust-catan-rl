"""GT（Graph Transformer）のモデル（CLAUDE.md 段階4）。

入出力の約束は docs/gt_model_spec.md、設計の理由は docs/graph_obs_design.md。
テストは tests/test_gt_model.py。

全体の流れ
---------
    tokens [B, 150, 33]（Rust の graph_observation.rs が作る整数の行列を float32 にしたもの）
      │  _embed：トークンの種類ごとに d 次元へ埋め込む
      ▼
    x [B, 150, d]
      │  エンコーダ：Pre-LN の Transformer を L 層。
      │  注意のスコア = q·k/√d_head + rel_bias[R] + dist_bias[D]（ヘッドごと）
      ▼
    h [B, 150, d]（最後の LayerNorm のあと）＝ encode(tokens)
      │  heads：行動ごとに対応するトークンから出す
      ▼
    logits [B, 19n+298]、win_probs [B, n]

トークンの行の並び（行動の番号の並びと同じ）
    0..19 タイル、19..73 頂点、73..145 辺、145..149 席（自分から見た相対順、0＝自分）、149 全体

参考：席をトークンにして所有を関係で表す考え方と、各席の勝率を価値にする考え方は
mcrco/catanrl-v2（DESIGN.md 1.2・1.4）を参考にした。同リポジトリはライセンスが無いので、コードは見ていない。
関係・距離を注意のバイアスとして足す形は Graphormer（Ying et al., NeurIPS 2021）。
"""

import math
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F

import pycatan

# ------------------------------------------------------------------ 定数
_TOPO = pycatan.graph_topology()
N_TOKENS = _TOPO["n_tokens"]  # 150
N_FEATURES = _TOPO["n_features"]  # 33
N_TILES, N_VERTICES, N_EDGES, MAX_SEATS = _TOPO["n_tiles"], _TOPO["n_vertices"], _TOPO["n_edges"], _TOPO["max_seats"]
T0, V0, E0, S0, G0 = (_TOPO[k] for k in ("tile_offset", "vertex_offset", "edge_offset", "seat_offset", "global_offset"))
N_BOARD = N_TILES + N_VERTICES + N_EDGES  # 145
N_OTHER_ACTIONS = 118  # 盤面に対応しない行動（サイコロ、ターン終了、銀行交易、開発カード、捨て札、交易）

# 関係 R の種類（docs/gt_model_spec.md 5節）
REL_NONE = 0
REL_TILE_VERTEX, REL_VERTEX_TILE = 1, 2
REL_VERTEX_EDGE, REL_EDGE_VERTEX = 3, 4
REL_VERTEX_VERTEX, REL_EDGE_EDGE = 5, 6
REL_VERTEX_OWNER_SETTLEMENT, REL_OWNER_VERTEX_SETTLEMENT = 7, 8
REL_VERTEX_OWNER_CITY, REL_OWNER_VERTEX_CITY = 9, 10
REL_EDGE_OWNER_ROAD, REL_OWNER_EDGE_ROAD = 11, 12
REL_NEXT_SEAT, REL_PREV_SEAT = 13, 14
REL_GLOBAL = 15
N_RELATIONS = 16

# 距離 D の番号
DIST_FAR = 10  # 盤面上で距離 10 以上
DIST_SEAT_BOARD, DIST_SEAT_SEAT, DIST_GLOBAL = 11, 12, 13
N_DISTANCES = 14

# 大きさの組（docs/graph_obs_design.md 3-3）
SIZES = {
    "base": dict(d_model=64, n_heads=4, n_layers=4, ffn_mult=4),  # 既定。Xdim とほぼ同じパラメータ数
    "large": dict(d_model=128, n_heads=4, n_layers=4, ffn_mult=4),
}

# 席の行（列 1..32）の正規化の定数。だいたい 0〜1 に収まるように、各量のふつうの最大値で割る
# （列の意味は graph_observation.rs の col と docs/graph_obs_design.md 2節）
_SEAT_SCALE = (
    [1.0]  # 1 自分か
    + [10.0]  # 2 公開の勝利点
    + [20.0]  # 3 資源の合計
    + [14.0]  # 4 使った騎士の数（騎士のカードは14枚）
    + [15.0, 5.0, 4.0]  # 5..7 残りの駒（道・開拓地・都市）
    + [1.0, 1.0]  # 8..9 最長交易路・最大騎士力を持っているか
    + [25.0]  # 10 持っている開発カードの枚数
    + [10.0]  # 11 勝利点カードを含めた勝利点
    + [10.0] * 5  # 12..16 資源の内訳
    + [5.0] * 5  # 17..21 使える開発カードの内訳
    + [5.0] * 5  # 22..26 今のターンに買った開発カードの内訳
    + [1.0] * 6  # 27..32 使える港
)
# 全体の行（列 0..4）：サイコロの前か、開発カードを使えるか、街道建設の残り、山札の残り、人数
_GLOBAL_SCALE = [1.0, 1.0, 2.0, 25.0, 4.0]
N_GLOBAL_FEATURES = len(_GLOBAL_SCALE)
# 交易あり（gt_trade、GT-B。docs/trade_two_stage.md）のときだけ読む全体の行の列（graph_observation.rs の col::GLOBAL_TRADE_*）：
#   5..9  申し込まれた交易の資源の増減（値は −2〜2）→ 全体のトークンの埋め込みに入れる
#   10..12 申し込んだ人の相対の席（one-hot）→ 全体ではなく、その人の席のトークンに「申し込んだ人」の印を足す
#          （どの相手かを席の番号の特徴量にしない。所有と同じ考え方で、相手の並べ替えに対して同じ扱いになる）
#   13    交易を提案できるか → 全体のトークンの埋め込みに入れる
G_TRADE_OFFER, G_TRADE_PROPOSER, G_TRADE_ALLOWED = 5, 10, 13
_GLOBAL_TRADE_COLS = list(range(G_TRADE_OFFER, G_TRADE_OFFER + 5)) + [G_TRADE_ALLOWED]
_GLOBAL_TRADE_SCALE = [2.0] * 5 + [1.0]
N_TRADE_RECIPES = 120  # 交換の組み合わせ（1対1 20、2対1 60、1対2 40）。get_trade_table の (人数−1) 行ごとに1つ
# 「その他」の行動（最後の 118 個）のうち、交易に関わる3つの位置（末尾から）
OTHER_ACCEPT, OTHER_DECLINE, OTHER_PROPOSE = -3, -2, -1


# ------------------------------------------------------------------ R・D の固定部分
def build_distance_matrix():
    """D [150, 150]。盤面のトークン同士は「タイル–頂点」「頂点–辺」だけをつないだグラフでの最短距離。"""
    adj = [[] for _ in range(N_BOARD)]
    for t, v in _TOPO["tile_vertex"]:
        adj[T0 + t].append(V0 + v)
        adj[V0 + v].append(T0 + t)
    for v, e in _TOPO["vertex_edge"]:
        adj[V0 + v].append(E0 + e)
        adj[E0 + e].append(V0 + v)
    d = torch.zeros(N_TOKENS, N_TOKENS, dtype=torch.long)
    for s in range(N_BOARD):
        dist = [-1] * N_BOARD
        dist[s] = 0
        queue = deque([s])
        while queue:
            u = queue.popleft()
            for w in adj[u]:
                if dist[w] < 0:
                    dist[w] = dist[u] + 1
                    queue.append(w)
        d[s, :N_BOARD] = torch.tensor(dist).clamp(max=DIST_FAR)
    d[S0:G0, :N_BOARD] = DIST_SEAT_BOARD
    d[:N_BOARD, S0:G0] = DIST_SEAT_BOARD
    d[S0:G0, S0:G0] = DIST_SEAT_SEAT
    d[G0, :] = DIST_GLOBAL
    d[:, G0] = DIST_GLOBAL
    d.fill_diagonal_(0)
    return d


def build_static_relations(num_players):
    """R の固定部分 [150, 150]：盤面の隣接（1〜6）、手番の前後（13・14）、全体（15）。"""
    r = torch.zeros(N_TOKENS, N_TOKENS, dtype=torch.long)
    for t, v in _TOPO["tile_vertex"]:
        r[T0 + t, V0 + v] = REL_TILE_VERTEX
        r[V0 + v, T0 + t] = REL_VERTEX_TILE
    for v, e in _TOPO["vertex_edge"]:
        r[V0 + v, E0 + e] = REL_VERTEX_EDGE
        r[E0 + e, V0 + v] = REL_EDGE_VERTEX
    for a, b in _TOPO["vertex_vertex"]:
        r[V0 + a, V0 + b] = r[V0 + b, V0 + a] = REL_VERTEX_VERTEX
    for a, b in _TOPO["edge_edge"]:
        r[E0 + a, E0 + b] = r[E0 + b, E0 + a] = REL_EDGE_EDGE
    for k in range(num_players):
        r[S0 + k, S0 + (k - 1) % num_players] = REL_PREV_SEAT
        r[S0 + k, S0 + (k + 1) % num_players] = REL_NEXT_SEAT  # 2人戦で次と前が同じなら「次」
    r[G0, :] = REL_GLOBAL
    r[:, G0] = REL_GLOBAL
    r.fill_diagonal_(REL_NONE)
    return r


# ------------------------------------------------------------------ 部品
class ModulationHook(nn.Module):
    """各層に差し込む変調（FiLM など）の場所（CLAUDE.md 5.4）。今は何もしない（恒等）。

    将来、人数や卓の状況 `context`（全体のトークンの表現など）から、各トークンの表現を
    x * (1 + γ(context)) + β(context) のように変える。その中身はここに書く。
    """

    def forward(self, x, context):
        return x


class GTLayer(nn.Module):
    """Pre-LN の Transformer の1層。注意のバイアス（R・D・空きの席のマスク）は外から受け取る。"""

    def __init__(self, d_model, n_heads, ffn_mult):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.ln_attn = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.ln_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_mult * d_model),
            nn.GELU(),
            nn.Linear(ffn_mult * d_model, d_model),
        )
        self.modulation = ModulationHook()

    def forward(self, x, attn_bias, context):
        B, L, D = x.shape
        H = self.n_heads
        # [B, L, 3, H, D/H] → q, k, v それぞれ [B, H, L, D/H]
        q, k, v = self.qkv(self.ln_attn(x)).view(B, L, 3, H, D // H).permute(2, 0, 3, 1, 4).unbind(0)
        # スコア = q·k/√d_head + attn_bias。attn_bias は [B, H, L, L]（足し算のマスクとして渡す）
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        x = x + self.out(a.transpose(1, 2).reshape(B, L, D))
        x = x + self.ffn(self.ln_ffn(x))
        return self.modulation(x, context)


# ------------------------------------------------------------------ 注意の速い計算（fp16）
# fp16 の autocast の中では、注意のバイアスを q と同じ fp16 にし、トークンの数を 8 の倍数（150 → 152）に
# 埋めると、SDPA が速い計算（EFFICIENT_ATTENTION）を選べる。そうしないと遅い計算（MATH）になる
# （2080 Ti で注意1層の順伝播＋逆伝播が 20.4 → 8.1 ms、script/check_sdpa.py）。埋めたトークンはキーとして隠し、
# 最後に取り除くので、出力は埋めないときと（fp16 の丸めの範囲で）同じ。fp32 では MATH のほうが速いので何もしない。
ATTN_PAD_MULTIPLE = 8
_MASK = -1e9  # 隠すキーに足す値（fp16 にすると -inf になる。各行に隠さないキーが必ずあるので NaN にはならない）


def attention_layout(device):
    """(バイアスの dtype, 足すトークンの数)。fp16・bf16 の autocast（CUDA）のときだけ (その dtype, 2)、他は (None, 0)。"""
    if device.type == "cuda" and torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
        if dtype in (torch.float16, torch.bfloat16):
            return dtype, -N_TOKENS % ATTN_PAD_MULTIPLE
    return None, 0


def fit_attention_bias(bias, dtype, pad):
    """バイアス [.., L, L]（または [.., 1, L]）を、埋めたトークンの分だけ広げ、dtype にする。
    埋めたトークンはキーとして隠す（列に _MASK）。埋めたトークンの行（クエリ）は 0 で埋める（出力は捨てる）。

    dtype を指定したときは、メモリの並びも素直な順（最後の軸が連続）にする。_attention_bias の結果は
    [H, L, L] を permute して作るので、ヘッドの軸がいちばん内側の並び（channels-last と同じ。stride が
    (L*L*H, 1, L*H, H)）になっていて、そのままだと EFFICIENT_ATTENTION が使えない（最後の軸の stride が 1 でない）。
    fp32 では並びを変えない（EFFICIENT は fp32 では MATH より遅いので、今までどおり MATH で動かす）。"""
    if pad:
        bias = F.pad(bias, (0, pad), value=_MASK)
        if bias.shape[-2] > 1:
            bias = F.pad(bias, (0, 0, 0, pad), value=0.0)
    return bias if dtype is None else bias.to(dtype, memory_format=torch.contiguous_format)


# ------------------------------------------------------------------ モデル
class CatanGTModel(nn.Module):
    """GT のモデル。config のキーは docs/gt_model_spec.md 2節。

    forward(tokens) -> (logits [B, 19n+298], values, None)

    values は config["gt_value"] で変わる：
    - "winprob"（既定）：各席の勝率 [B, n]（シグモイド、初期値 1/n。docs/graph_obs_design.md 5節）
    - "tanh"：Xdim と同じ形の価値 [B, 1]（自分の席の表現から 2層の MLP と tanh で −1〜1。
      Xdim の value_head と同じ作り・同じパラメータ数）。価値の出し方まで Xdim とそろえて比べるため（2026-12-03）
    """

    def __init__(self, config):
        super().__init__()
        n = int(config["num_players"])
        assert 2 <= n <= MAX_SEATS
        size = dict(SIZES[config.get("gt_size", "base")])
        for key in size:  # 個別に上書きもできる（gt_d_model など）
            size[key] = config.get(f"gt_{key}", size[key])
        d, H, L = size["d_model"], size["n_heads"], size["n_layers"]
        bias_mode = config.get("gt_bias", "shared")
        assert bias_mode in ("shared", "per_layer")
        self.value_mode = config.get("gt_value", "winprob")
        assert self.value_mode in ("winprob", "tanh")
        # 交易あり（GT-B）：2段目の頭（交換 × 相手を指す）と、受ける・断るの頭を足し、全体の行の交易の列も読む。
        # 交易なしのモデルは今までと同じ作り（同じパラメータ）のまま
        self.trade = bool(config.get("gt_trade", False))
        # GT＋Flat（--trade_head flat）：GT-B と同じ部品のまま、通常の手（「提案する」を除く）と交易を1つに並べて
        # logits に出す（論文の Flat PPO と同じ形、4人戦で 733）。「提案する」の1枠は使わない
        self.trade_flat = self.trade and config.get("trade_head", "two_stage") == "flat"

        self.num_players = n
        self.d_model = d
        self.n_heads = H
        self.shared_bias = bias_mode == "shared"

        # --- 埋め込み（種類ごとに別の層、同じ d 次元へ） ---
        # 種類を表す値（資源・数字・建物・港）は埋め込み表で引き、足し合わせる
        self.tile_resource = nn.Embedding(6, d)  # 0..4 資源、5 砂漠
        self.tile_number = nn.Embedding(13, d)  # 0（砂漠）、2..12
        self.tile_thief = nn.Embedding(2, d)
        # 持ち主は「なし／自分／相手」の3通りだけを特徴量にする（どの相手かは関係 R で表す）。
        # 相手の番号を特徴量に入れると、相手の席の並べ替えに対して同じ扱いにならない
        self.vertex_owner = nn.Embedding(3, d)
        self.vertex_building = nn.Embedding(3, d)  # なし、開拓地、都市
        self.vertex_harbor = nn.Embedding(7, d)  # なし、2:1 ×5、3:1
        self.edge_owner = nn.Embedding(3, d)
        # 席と全体は数の特徴量なので、正規化して線形で埋め込む。席の線形層は全席で共有
        self.seat_embed = nn.Linear(N_FEATURES - 1, d)
        global_cols = list(range(N_GLOBAL_FEATURES)) + (_GLOBAL_TRADE_COLS if self.trade else [])
        global_scale = _GLOBAL_SCALE + (_GLOBAL_TRADE_SCALE if self.trade else [])
        self.global_embed = nn.Linear(len(global_cols), d)
        self.register_buffer("seat_scale", torch.tensor(_SEAT_SCALE), persistent=False)
        self.register_buffer("global_cols", torch.tensor(global_cols), persistent=False)
        self.register_buffer("global_scale", torch.tensor(global_scale), persistent=False)
        if self.trade:
            self.proposer_embed = nn.Parameter(torch.randn(d) * 0.02)  # 申し込んだ人の席のトークンに足す

        # --- 関係・距離のバイアス（ヘッドごと、初期値0） ---
        n_bias = 1 if self.shared_bias else L
        self.rel_bias = nn.ModuleList([nn.Embedding(N_RELATIONS, H) for _ in range(n_bias)])
        self.dist_bias = nn.ModuleList([nn.Embedding(N_DISTANCES, H) for _ in range(n_bias)])
        for emb in list(self.rel_bias) + list(self.dist_bias):
            nn.init.zeros_(emb.weight)
        self.register_buffer("distance", build_distance_matrix())
        self.register_buffer("static_relations", build_static_relations(n))

        # --- エンコーダ ---
        self.layers = nn.ModuleList([GTLayer(d, H, size["ffn_mult"]) for _ in range(L)])
        self.final_ln = nn.LayerNorm(d)

        # --- 出力の頭（docs/gt_model_spec.md 4節） ---
        self.vertex_head = nn.Linear(d, 2)  # 開拓地・都市
        self.edge_head = nn.Linear(d, 1)  # 道
        self.thief_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))  # [タイル, 奪う相手の席]
        self.other_head = nn.Sequential(nn.Linear(4 * d, d), nn.GELU(), nn.Linear(d, N_OTHER_ACTIONS))
        if self.value_mode == "winprob":
            # 価値：各席の勝率。初期値が 1/n になるようにする（重み0、バイアス logit(1/n)）
            self.value_head = nn.Linear(d, 1)
            nn.init.zeros_(self.value_head.weight)
            nn.init.constant_(self.value_head.bias, math.log(1.0 / (n - 1)))
        else:
            # Xdim（model.py の CatanXDimModel.value_head）と同じ作り：線形 d→d、ReLU、線形 d→1、tanh。
            # Xdim はスカラーの流れ（64次元）から出す。GT では自分の席のトークン（64次元）から出す
            self.value_head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))

        if self.trade:
            # 2段目：交換 r を相手の席 k に申し込むロジット = MLP([自分の席, 相手の席 k, 交換 r の埋め込み])。
            # 最初の線形層は入力ごとに分けて計算し、足してから広げる（120×(n−1) 組で共有、相手の並べ替えに対して同じ扱い）
            table = torch.tensor(pycatan.get_trade_table(n), dtype=torch.float32)
            recipes = table[::n - 1, :5]  # [120, 5] 自分から見た資源の増減
            assert recipes.shape[0] == N_TRADE_RECIPES and table.shape[0] == N_TRADE_RECIPES * (n - 1)
            self.register_buffer("trade_recipes", recipes / 2.0, persistent=False)
            self.recipe_embed = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
            self.trade_self = nn.Linear(d, d)
            self.trade_opp = nn.Linear(d, d, bias=False)
            self.trade_out = nn.Linear(d, 1)
            # 受ける・断る：[自分の席, 申し込んだ人の席, 全体] → 2。申し込みの中身は全体の行に入っている
            self.respond_head = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 2))

    # ---------------------------------------------------------------- R
    def owner_relations(self, tokens):
        """R のうち局面ごとに変わる部分：頂点・辺と席の間の所有の関係（7〜12）。

        (to_seat [B, 126, 4], from_seat [B, 4, 126])。行・列は R の [V0:S0, S0:G0] と [S0:G0, V0:S0]
        （頂点 54 → 辺 72 の順）。持ち主でない組は 0（なし）。R のそれ以外の部分は static_relations で固定。
        """
        seats = torch.arange(MAX_SEATS, device=tokens.device)
        # 頂点 v の持ち主が席 s なら、(v→s) を開拓地 7／都市 9、(s→v) を 8／10 にする
        v_owns = tokens[:, V0:E0, 0].long().unsqueeze(-1) == seats  # [B, 54, 4]、持ち主なしは -1
        is_city = (tokens[:, V0:E0, 1].long() == 2).unsqueeze(-1)
        v_to_s = torch.where(v_owns, torch.where(is_city, REL_VERTEX_OWNER_CITY, REL_VERTEX_OWNER_SETTLEMENT), REL_NONE)
        s_to_v = torch.where(v_owns, torch.where(is_city, REL_OWNER_VERTEX_CITY, REL_OWNER_VERTEX_SETTLEMENT), REL_NONE)
        # 辺 e の持ち主が席 s なら、(e→s) を 11、(s→e) を 12 にする
        e_owns = tokens[:, E0:S0, 0].long().unsqueeze(-1) == seats  # [B, 72, 4]
        e_to_s = torch.where(e_owns, REL_EDGE_OWNER_ROAD, REL_NONE)
        s_to_e = torch.where(e_owns, REL_OWNER_EDGE_ROAD, REL_NONE)
        to_seat = torch.cat([v_to_s, e_to_s], dim=1)  # [B, 126, 4]
        from_seat = torch.cat([s_to_v, s_to_e], dim=1).transpose(1, 2)  # [B, 4, 126]
        return to_seat, from_seat

    def relation_matrix(self, tokens):
        """R [B, 150, 150]（確認・テスト用）。固定部分に、所有の関係（owner_relations）を重ねる。
        学習と推論では R 全体は作らない（_attention_bias を参照）。"""
        B = tokens.shape[0]
        r = self.static_relations.unsqueeze(0).repeat(B, 1, 1)
        to_seat, from_seat = self.owner_relations(tokens)
        r[:, V0:S0, S0:G0] = to_seat
        r[:, S0:G0, V0:S0] = from_seat
        return r

    # ---------------------------------------------------------------- エンコーダ
    def _embed(self, tokens):
        t = tokens

        def owner_class(owner):  # -1 → 0（なし）、0 → 1（自分）、それ以外 → 2（相手）
            owner = owner.long()
            return torch.where(owner < 0, 0, torch.where(owner == 0, 1, 2))

        tiles = t[:, T0:V0]
        x_tile = (self.tile_resource(tiles[..., 0].long()) + self.tile_number(tiles[..., 1].long())
                  + self.tile_thief(tiles[..., 2].long()))
        verts = t[:, V0:E0]
        x_vertex = (self.vertex_owner(owner_class(verts[..., 0])) + self.vertex_building(verts[..., 1].long())
                    + self.vertex_harbor(verts[..., 2].long()))
        x_edge = self.edge_owner(owner_class(t[:, E0:S0, 0]))
        x_seat = self.seat_embed(t[:, S0:G0, 1:] / self.seat_scale)  # 列0（有効の印）はマスクに使う
        if self.trade:
            proposer = t[:, G0, G_TRADE_PROPOSER:G_TRADE_PROPOSER + MAX_SEATS - 1].to(x_seat.dtype)  # 席 1..3
            x_seat = torch.cat([x_seat[:, :1], x_seat[:, 1:] + proposer.unsqueeze(-1) * self.proposer_embed], dim=1)
        x_global = self.global_embed(t[:, G0:G0 + 1, self.global_cols] / self.global_scale)
        return torch.cat([x_tile, x_vertex, x_edge, x_seat, x_global], dim=1)

    def _attention_bias(self, index, owner, key_mask, dtype=None, pad=0):
        """[B, H, 150+pad, 150+pad] = rel_bias[R] + dist_bias[D] + 空きの席のマスク（dtype と pad は attention_layout）。

        R の大部分（盤面の隣接、手番の前後、全体）と D は全局面で同じなので、その部分のバイアス [H, L, L] は
        1回だけ表から引いて全局面で共有し、局面ごとに変わる所有の部分（[B, H, 126, 4] と [B, H, 4, 126]）だけを
        引いて上書きする。値は _attention_bias_reference（R 全体を表から引く素直な作り）と同じ。
        R 全体 [B, 150, 150] を表から引くと、その逆伝播（表の勾配を足し集める処理）が学習の時間の大半を占めたため
        （docs/graph_obs_design.md 8節、script/profile_gt.py）。

        埋め（pad）と型（dtype）は、局面ごとに広げる前の小さな [H, L, L] のうちに済ませ、[B, H, L, L] は
        最初から最後の軸が連続した並びで1回だけ作る。以前は [B, H, L, L] を fp32・ヘッドが最内の並びで作ってから
        埋め・型・並びを直していて、その変換（copy_）が fp16 の学習の1回の約18%を占めた（2026-12-03）。
        key_mask [B, 1, 1, L] は席の列（S0:G0）だけが 0 でない（空きの席）ので、その列にだけ足す。
        """
        to_seat, from_seat = owner
        emb_r, emb_d = self.rel_bias[index], self.dist_bias[index]
        dist = emb_d(self.distance)  # [L, L, H]
        shared = (emb_r(self.static_relations) + dist).permute(2, 0, 1)  # [H, L, L]
        shared = fit_attention_bias(shared, dtype, pad)  # [H, L+pad, L+pad]
        bias = shared.unsqueeze(0).expand(to_seat.shape[0], -1, -1, -1).contiguous()  # [B, H, L+pad, L+pad]
        bias[:, :, V0:S0, S0:G0] = (emb_r(to_seat) + dist[V0:S0, S0:G0]).permute(0, 3, 1, 2)
        bias[:, :, S0:G0, V0:S0] = (emb_r(from_seat) + dist[S0:G0, V0:S0]).permute(0, 3, 1, 2)
        bias[..., S0:G0] += key_mask[..., S0:G0]  # fp16 では -1e9 が -inf になる（以前と同じ）
        return bias

    def _attention_bias_reference(self, index, relations, key_mask):
        """素直な作り（テストで _attention_bias と比べる用）。relations は relation_matrix の R [B, 150, 150]。"""
        rel = self.rel_bias[index](relations).permute(0, 3, 1, 2)  # [B, H, L, L]
        dist = self.dist_bias[index](self.distance).permute(2, 0, 1).unsqueeze(0)  # [1, H, L, L]
        return rel + dist + key_mask

    def encode(self, tokens):
        """h [B, 150, d]（最後の LayerNorm のあと）"""
        x = self._embed(tokens)
        # 空きの席はキーとしてマスクする（-inf ではなく大きな負の数。全部マスクされて NaN になるのを避ける）
        valid = torch.ones(tokens.shape[0], N_TOKENS, dtype=torch.bool, device=tokens.device)
        valid[:, S0:G0] = tokens[:, S0:G0, 0] > 0
        key_mask = torch.zeros(valid.shape, dtype=x.dtype, device=x.device).masked_fill(~valid, _MASK)
        key_mask = key_mask[:, None, None, :]  # [B, 1, 1, L]
        owner = self.owner_relations(tokens)

        # fp16 のときは、バイアスを1回だけ fp16 にし、トークンを 152 に埋める（上の attention_layout）
        dtype, pad = attention_layout(tokens.device)
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        shared = self._attention_bias(0, owner, key_mask, dtype, pad) if self.shared_bias else None
        for i, layer in enumerate(self.layers):
            bias = shared if self.shared_bias else self._attention_bias(i, owner, key_mask, dtype, pad)
            context = x[:, G0]  # 変調のフックに渡す（今は使わない）
            x = layer(x, bias, context)
        return self.final_ln(x[:, :N_TOKENS])

    # ---------------------------------------------------------------- 出力の頭
    def heads(self, h, tokens):
        """(logits [B, 19n+298], values, trade_logits)。values は winprob なら [B, n]、tanh なら [B, 1]（クラスの説明）。
        行動の並びは docs/graph_obs_design.md 4節。trade_logits は交易あり（gt_trade）のときだけ（trade_heads）、なければ None。
        GT＋Flat（trade_flat）では、交易も logits の末尾に並べて [B, 19n+297 + 120(n−1)] にし、trade_logits は None。"""
        n = self.num_players
        B = h.shape[0]
        h_tile, h_vertex, h_edge = h[:, T0:V0], h[:, V0:E0], h[:, E0:S0]
        h_seat, h_global = h[:, S0:S0 + n], h[:, G0]

        # 盗賊：タイル t × 奪う相手の席 s（s=0 は自分＝誰からも奪わない）。番号は t*n + s
        pair = torch.cat([h_tile.unsqueeze(2).expand(B, N_TILES, n, -1),
                          h_seat.unsqueeze(1).expand(B, N_TILES, n, -1)], dim=-1)
        thief = self.thief_head(pair).reshape(B, N_TILES * n)
        road = self.edge_head(h_edge).squeeze(-1)  # [B, 72]
        build = self.vertex_head(h_vertex).reshape(B, 2 * N_VERTICES)  # 頂点ごとに開拓地・都市

        # 全体の表現 g = [自分の席, 全体, 他の席の平均, 他の席の最大]。空きの席は除く
        h_opp = h_seat[:, 1:]
        opp_valid = (tokens[:, S0 + 1:S0 + n, 0] > 0).unsqueeze(-1)
        opp_mean = (h_opp * opp_valid).sum(dim=1) / opp_valid.sum(dim=1).clamp(min=1)
        opp_max = h_opp.masked_fill(~opp_valid, -1e9).amax(dim=1)
        g = torch.cat([h_seat[:, 0], h_global, opp_mean, opp_max], dim=-1)
        other = self.other_head(g)

        trade_logits = None
        if self.trade:
            trade_logits, respond = self.trade_heads(h_seat, h_global, tokens)
            other = torch.cat([other[:, :OTHER_ACCEPT], respond, other[:, OTHER_PROPOSE:]], dim=1)

        logits = torch.cat([thief, road, build, other], dim=1)
        if self.trade_flat:
            logits = torch.cat([logits[:, :OTHER_PROPOSE], trade_logits.to(logits.dtype)], dim=1)
            trade_logits = None
        if self.value_mode == "winprob":
            values = torch.sigmoid(self.value_head(h_seat).squeeze(-1))  # [B, n]
        else:
            values = torch.tanh(self.value_head(h_seat[:, 0]))  # [B, 1]
        return logits, values, trade_logits

    def trade_heads(self, h_seat, h_global, tokens):
        """(trade_logits [B, 120(n−1)], respond [B, 2])。

        trade_logits の並びは get_trade_table と同じ：j = 交換 r ×(n−1) ＋ (相手の相対の席 k − 1)。
        「提案する」の1段目のロジットは other の最後の列（全体の表現 g から）。2段の合成は two_stage.py。
        respond は受ける・断るのロジット（other の末尾から3・2番目を置き換える）。
        """
        n = self.num_players
        B = h_seat.shape[0]
        e = self.recipe_embed(self.trade_recipes.to(h_seat.dtype))  # [120, d]
        hidden = (self.trade_self(h_seat[:, 0])[:, None, None, :]  # [B, 1, 1, d]
                  + self.trade_opp(h_seat[:, 1:])[:, None, :, :]  # [B, 1, n−1, d]
                  + e[None, :, None, :])  # [1, 120, 1, d]
        trade_logits = self.trade_out(F.gelu(hidden)).reshape(B, N_TRADE_RECIPES * (n - 1))

        # 申し込んだ人の席の表現（申し込まれていない局面では 0。そのとき受ける・断るは合法でない）
        proposer = tokens[:, G0, G_TRADE_PROPOSER:G_TRADE_PROPOSER + n - 1].to(h_seat.dtype)  # [B, n−1]
        h_proposer = (proposer.unsqueeze(-1) * h_seat[:, 1:]).sum(dim=1)
        respond = self.respond_head(torch.cat([h_seat[:, 0], h_proposer, h_global], dim=-1))
        return trade_logits, respond

    def forward(self, tokens):
        # 交易なしでは trade_logits は None（docs/graph_obs_design.md 4節の T2）
        return self.heads(self.encode(tokens), tokens)


class GTExportWrapper(nn.Module):
    """ONNX の書き出し用。交易なしと GT＋Flat では (logits, win_probs)、GT-B では (logits, win_probs, trade_logits)。"""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens):
        logits, win_probs, trade_logits = self.model(tokens)
        if trade_logits is None:
            return logits, win_probs
        return logits, win_probs, trade_logits


def export_onnx(model, filename, opset_version=17):
    """入力名 tokens（バッチの軸は dynamic）、出力名 logits と、win_probs（gt_value=winprob）か value（tanh）で書き出す。"""
    model = model.eval()
    device = next(model.parameters()).device
    dummy = torch.zeros(2, N_TOKENS, N_FEATURES, device=device)
    dummy[:, S0:S0 + model.num_players, 0] = 1  # 有効な席
    value_name = "win_probs" if model.value_mode == "winprob" else "value"
    outputs = ["logits", value_name] + (["trade_logits"] if model.trade and not model.trade_flat else [])
    torch.onnx.export(
        GTExportWrapper(model), (dummy,), filename,
        input_names=["tokens"], output_names=outputs,
        dynamic_axes={"tokens": {0: "batch"}, **{name: {0: "batch"} for name in outputs}},
        opset_version=opset_version,
    )


class CatanGTPolicy(nn.Module):
    """script/train.py の学習の仕組みに GT をつなぐための包み（CLAUDE.md 段階5）。

    train.py は Xdim のモデルと同じく model(boards, flats) -> (logits, value, trade_logits) で呼ぶ。
    - boards：トークンの行列 [B, 150, 33]（obs_format="graph" のとき current_boards に入るもの）
    - flats：使わない（Xdim と同じ受け渡しの形を保つために受け取るだけ）
    - value [B, 1]：gt_value=winprob（既定）なら自分の席（席0）の勝率。GAE と価値の MSE に、Xdim の価値の
      代わりに使う（docs/graph_obs_design.md 5-1）。他の席の勝率は今は学習に使わない（5-2、補助の損失は未実装）。
      gt_value=tanh なら Xdim と同じ形の価値（−1〜1）
    - trade_logits：交易なしでは None（4節の T2）。交易あり（GT-B、gt_trade）では2段目のロジット [B, 120(n−1)]。
      logits の「提案する」（最後の列）と合わせて、two_stage.py で平らな行動の確率に組み立てる。
      GT＋Flat（--trade_head flat）では None で、交易は logits の末尾に並ぶ
    """

    def __init__(self, config):
        super().__init__()
        self.gt = CatanGTModel(config)

    def forward(self, boards, flats=None):
        logits, values, trade_logits = self.gt(boards)
        return logits, values[:, :1], trade_logits
