//! GT（Graph Transformer）用の観測：トークンの行列と盤面の隣接表。
//!
//! 設計は docs/graph_obs_design.md（論点1・2、6節）。要点：
//! - 1手ごとに `int8[N_TOKENS, N_FEATURES]` の行列を1つ作る。行の並びは
//!   タイル 0..19、頂点 19..73、辺 73..145、席 145..149（手番の人から見た相対順）、全体 149
//! - タイル・頂点・辺の並びは `layout` の `hexes`・`intersections`・`paths` の順
//!   （行動の番号の並びと同じ。`generate_possible_actions_without_state`）
//! - 値は整数のまま。正規化と、関係の行列 R・距離の行列 D は Python 側で作る
//! - 入れる情報は Xdim の観測（py_catan_observation.rs）と同じ
//!
//! 席の考え方（各席のトークン、所有を関係で表すこと）は mcrco/catanrl-v2 の DESIGN.md 1.2 を参考にした。
//! コードは参照していない（同リポジトリはライセンスが無い）。

use ndarray::Array2;
use numpy::IntoPyArray;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use catan::board::utils::topology::Topology;
use catan::board::Layout;
use catan::game::{DevelopmentPhase, Phase, TurnPhase};
use catan::player::relative;
use catan::state::{PlayerId, State};
use catan::utils::{Coord, DevelopmentCard, Harbor, Hex, LandHex, Resource};

pub const N_TILES: usize = 19;
pub const N_VERTICES: usize = 54;
pub const N_EDGES: usize = 72;
pub const MAX_SEATS: usize = 4;

pub const TILE_OFFSET: usize = 0;
pub const VERTEX_OFFSET: usize = TILE_OFFSET + N_TILES; // 19
pub const EDGE_OFFSET: usize = VERTEX_OFFSET + N_VERTICES; // 73
pub const SEAT_OFFSET: usize = EDGE_OFFSET + N_EDGES; // 145
pub const GLOBAL_OFFSET: usize = SEAT_OFFSET + MAX_SEATS; // 149
pub const N_TOKENS: usize = GLOBAL_OFFSET + 1; // 150

/// 列の数（最も多い席の行に合わせる）
pub const N_FEATURES: usize = 33;

/// 持ち主がいないときの値
pub const NO_OWNER: i8 = -1;

// --- 各行の列（docs/graph_obs_design.md 2節の表と同じ） ---
pub mod col {
    // タイル
    pub const TILE_RESOURCE: usize = 0; // Resource の番号 0..4、砂漠 5
    pub const TILE_NUMBER: usize = 1; // 2..12、砂漠 0
    pub const TILE_THIEF: usize = 2; // 0/1
    // 頂点
    pub const VERTEX_OWNER: usize = 0; // 相対の席、なし -1
    pub const VERTEX_BUILDING: usize = 1; // 0 なし、1 開拓地、2 都市
    pub const VERTEX_HARBOR: usize = 2; // 0 なし、1..5 その資源の2:1（Resource の番号+1）、6 3:1
    // 辺
    pub const EDGE_OWNER: usize = 0; // 相対の席、なし -1
    // 席
    pub const SEAT_VALID: usize = 0;
    pub const SEAT_IS_SELF: usize = 1;
    pub const SEAT_PUBLIC_VP: usize = 2;
    pub const SEAT_RESOURCE_TOTAL: usize = 3;
    pub const SEAT_KNIGHTS: usize = 4;
    pub const SEAT_ROAD_PIECES: usize = 5;
    pub const SEAT_SETTLEMENT_PIECES: usize = 6;
    pub const SEAT_CITY_PIECES: usize = 7;
    pub const SEAT_LONGEST_ROAD: usize = 8;
    pub const SEAT_LARGEST_ARMY: usize = 9;
    pub const SEAT_DEV_TOTAL: usize = 10;
    pub const SEAT_TOTAL_VP: usize = 11; // 自分だけ
    pub const SEAT_RESOURCES: usize = 12; // 自分だけ、5列（Resource の番号順）
    pub const SEAT_DEV: usize = 17; // 自分だけ、5列（DevelopmentCard の番号順）
    pub const SEAT_NEW_DEV: usize = 22; // 自分だけ、5列
    pub const SEAT_HARBORS: usize = 27; // 自分だけ、6列（Harbor::to_usize の順：資源0..4、3:1 が 5）
    // 全体
    pub const GLOBAL_PREROLL: usize = 0;
    pub const GLOBAL_DEV_READY: usize = 1;
    pub const GLOBAL_ROAD_BUILDING: usize = 2; // 0、残り1本 1、残り2本 2
    pub const GLOBAL_DEV_DECK: usize = 3;
    pub const GLOBAL_PLAYER_COUNT: usize = 4;
    // 交易（GT-B、docs/trade_two_stage.md）。交易なしの対局ではすべて0のまま
    pub const GLOBAL_TRADE_OFFER: usize = 5; // 5列。申し込まれた側から見た資源の増減（Xdim のベクトルの交易の5列と同じ）
    pub const GLOBAL_TRADE_PROPOSER: usize = 10; // MAX_SEATS-1 列。申し込んだ人の相対の席 k を列 10+k-1 に1
    pub const GLOBAL_TRADE_ALLOWED: usize = 13; // このターンにまだ交易を提案できるか（Xdim の trade allowed と同じ）
    pub const GLOBAL_USED: usize = 14; // 全体の行で使っている列の数
}

fn harbor_code(harbor: Harbor) -> i8 {
    match harbor {
        Harbor::None => 0,
        Harbor::Special(res) => res as i8 + 1,
        Harbor::Generic => 6,
    }
}

/// 手番の人 `player` から見たトークンの行列を作る
pub fn generate_tokens(player: PlayerId, state: &State, phase: &Phase, trade_allowed: bool) -> Array2<i8> {
    let player_count = state.player_count();
    let layout = state.get_layout();
    let mut t = Array2::<i8>::zeros((N_TOKENS, N_FEATURES));
    let rel = |p: PlayerId| relative::player_id_to_relative(player, p, player_count).to_u8() as i8;

    // ## タイル
    let thief = state.get_thief_hex();
    for (i, coord) in layout.hexes.iter().enumerate() {
        let row = TILE_OFFSET + i;
        if let Ok(Hex::Land(land)) = state.get_static_hex(*coord) {
            match land {
                LandHex::Desert => {
                    t[(row, col::TILE_RESOURCE)] = 5;
                }
                LandHex::Prod(res, num) => {
                    t[(row, col::TILE_RESOURCE)] = res as i8;
                    t[(row, col::TILE_NUMBER)] = num as i8;
                }
            }
        }
        if *coord == thief {
            t[(row, col::TILE_THIEF)] = 1;
        }
    }

    // ## 頂点
    for (i, coord) in layout.intersections.iter().enumerate() {
        let row = VERTEX_OFFSET + i;
        t[(row, col::VERTEX_OWNER)] = NO_OWNER;
        if let Ok(Some((p, is_city))) = state.get_dynamic_intersection(*coord) {
            t[(row, col::VERTEX_OWNER)] = rel(p);
            t[(row, col::VERTEX_BUILDING)] = if is_city { 2 } else { 1 };
        }
        if let Ok(harbor) = state.get_static_harbor(*coord) {
            t[(row, col::VERTEX_HARBOR)] = harbor_code(harbor);
        }
    }

    // ## 辺
    for (i, coord) in layout.paths.iter().enumerate() {
        let row = EDGE_OFFSET + i;
        t[(row, col::EDGE_OWNER)] = NO_OWNER;
        if let Ok(Some(p)) = state.get_dynamic_path(*coord) {
            t[(row, col::EDGE_OWNER)] = rel(p);
        }
    }

    // ## 席（相対の席 k ＝ 自分の k 人後。空きの席は0のまま）
    let longest_road = state.get_longest_road().map(|(p, _)| p);
    let largest_army = state.get_largest_army().map(|(p, _)| p);
    for k in 0..player_count {
        let row = SEAT_OFFSET + k as usize;
        let p = relative::offset_to_player_id(player, k, player_count);
        let hand = state.get_player_hand(p);
        t[(row, col::SEAT_VALID)] = 1;
        t[(row, col::SEAT_IS_SELF)] = if k == 0 { 1 } else { 0 };
        t[(row, col::SEAT_PUBLIC_VP)] = state.get_player_public_vp(p) as i8;
        t[(row, col::SEAT_RESOURCE_TOTAL)] = hand.resources.total() as i8;
        t[(row, col::SEAT_KNIGHTS)] = hand.knights as i8;
        t[(row, col::SEAT_ROAD_PIECES)] = hand.road_pieces as i8;
        t[(row, col::SEAT_SETTLEMENT_PIECES)] = hand.settlement_pieces as i8;
        t[(row, col::SEAT_CITY_PIECES)] = hand.city_pieces as i8;
        t[(row, col::SEAT_LONGEST_ROAD)] = if longest_road == Some(p) { 1 } else { 0 };
        t[(row, col::SEAT_LARGEST_ARMY)] = if largest_army == Some(p) { 1 } else { 0 };
        // 持っている開発カードの枚数（買ったばかりのものも含む。買ったことは公開情報）。
        // Xdim の相手の枚数は development_cards だけだが、相手が観測を受ける場面では通常同じ値になる
        t[(row, col::SEAT_DEV_TOTAL)] =
            (hand.development_cards.total() + hand.new_development_cards.total()) as i8;
        if k == 0 {
            t[(row, col::SEAT_TOTAL_VP)] = state.get_player_total_vp(p) as i8;
            for r in 0..Resource::COUNT {
                t[(row, col::SEAT_RESOURCES + r)] = hand.resources[r] as i8;
            }
            for d in DevelopmentCard::ALL.iter() {
                t[(row, col::SEAT_DEV + d.to_usize())] = hand.development_cards[*d] as i8;
                t[(row, col::SEAT_NEW_DEV + d.to_usize())] = hand.new_development_cards[*d] as i8;
            }
            for h in 0..Harbor::COUNT {
                t[(row, col::SEAT_HARBORS + h)] = if hand.harbor[h] { 1 } else { 0 };
            }
        }
    }

    // ## 全体
    let g = GLOBAL_OFFSET;
    if let Phase::Turn { player: _, turn_phase, development_phase } = phase {
        t[(g, col::GLOBAL_PREROLL)] = if let TurnPhase::PreRoll = turn_phase { 1 } else { 0 };
        t[(g, col::GLOBAL_DEV_READY)] = if let DevelopmentPhase::Ready = development_phase { 1 } else { 0 };
        t[(g, col::GLOBAL_ROAD_BUILDING)] = match development_phase {
            DevelopmentPhase::RoadBuildingActive { two_left } => if *two_left { 2 } else { 1 },
            _ => 0,
        };
    }
    t[(g, col::GLOBAL_DEV_DECK)] = state.get_development_cards().total() as i8;
    t[(g, col::GLOBAL_PLAYER_COUNT)] = player_count as i8;
    // 申し込まれた交易（観測を受けるのは申し込まれた本人だけ）。PyCatanObservation::generate_flat と同じ中身
    if let Phase::Turn { player: _, turn_phase: TurnPhase::TradeSupposed(partner), development_phase: _ } = phase {
        let diff = state.get_trade_offer() - state.get_trade_wanted();
        for r in 0..Resource::COUNT {
            t[(g, col::GLOBAL_TRADE_OFFER + r)] = diff[r] as i8;
        }
        let k = relative::player_id_to_relative(*partner, state.get_trade_supposer(), player_count).to_usize();
        t[(g, col::GLOBAL_TRADE_PROPOSER + k - 1)] = 1; // 申し込んだ人は申し込まれた人と別なので k >= 1
    }
    if trade_allowed {
        t[(g, col::GLOBAL_TRADE_ALLOWED)] = 1;
    }

    t
}

/// 盤面の隣接表。番号はタイル・頂点・辺それぞれの中での番号（トークンの行の番号ではない）。
/// 無向の組は小さい番号を先にして1回だけ入れる
pub struct GraphTopology {
    /// (タイル, 頂点) 114組
    pub tile_vertex: Vec<(usize, usize)>,
    /// (頂点, 辺) 144組
    pub vertex_edge: Vec<(usize, usize)>,
    /// (頂点, 頂点) 辺でつながる組 72組
    pub vertex_vertex: Vec<(usize, usize)>,
    /// (辺, 辺) 頂点を共有する組 126組
    pub edge_edge: Vec<(usize, usize)>,
}

fn index_of(list: &[Coord], coord: Coord) -> Option<usize> {
    list.iter().position(|c| *c == coord)
}

/// 近傍の関数は盤面の外の座標も返すことがある（`contains_coord` は盤面を囲む範囲の判定）ので、
/// layout の一覧に含まれるものだけを残す
pub fn graph_topology(layout: &Layout) -> GraphTopology {
    let topo = Coord::TOPOLOGY;
    let mut tile_vertex = Vec::new();
    for (t, hex) in layout.hexes.iter().enumerate() {
        for v in topo.hex_intersection_neighbours(*hex).unwrap() {
            if let Some(vi) = index_of(&layout.intersections, v) {
                tile_vertex.push((t, vi));
            }
        }
    }
    let mut vertex_edge = Vec::new();
    let mut vertex_vertex = Vec::new();
    for (vi, v) in layout.intersections.iter().enumerate() {
        for e in topo.intersection_path_neighbours(*v).unwrap() {
            if let Some(ei) = index_of(&layout.paths, e) {
                vertex_edge.push((vi, ei));
            }
        }
        for w in topo.intersection_intersection_neighbours(*v).unwrap() {
            if let Some(wi) = index_of(&layout.intersections, w) {
                if vi < wi {
                    vertex_vertex.push((vi, wi));
                }
            }
        }
    }
    let mut edge_edge = Vec::new();
    for (ei, e) in layout.paths.iter().enumerate() {
        for f in topo.path_path_neighbours(*e).unwrap() {
            if let Some(fi) = index_of(&layout.paths, f) {
                if ei < fi {
                    edge_edge.push((ei, fi));
                }
            }
        }
    }
    GraphTopology { tile_vertex, vertex_edge, vertex_vertex, edge_edge }
}

/// Python から呼ぶ：盤面の隣接表と、トークンの行の並びの定数を返す（学習の最初に1回だけ）。
/// 隣接表は (組の数, 2) の int64 の配列。番号はタイル・頂点・辺それぞれの中での番号
#[pyfunction]
#[pyo3(name = "graph_topology")]
pub fn graph_topology_py(py: Python) -> PyResult<PyObject> {
    let topo = graph_topology(&catan::board::layout::DEFAULT);
    let to_array = |pairs: &Vec<(usize, usize)>| {
        let mut a = Array2::<i64>::zeros((pairs.len(), 2));
        for (i, &(x, y)) in pairs.iter().enumerate() {
            a[(i, 0)] = x as i64;
            a[(i, 1)] = y as i64;
        }
        a
    };
    let d = PyDict::new(py);
    d.set_item("tile_vertex", to_array(&topo.tile_vertex).into_pyarray(py))?;
    d.set_item("vertex_edge", to_array(&topo.vertex_edge).into_pyarray(py))?;
    d.set_item("vertex_vertex", to_array(&topo.vertex_vertex).into_pyarray(py))?;
    d.set_item("edge_edge", to_array(&topo.edge_edge).into_pyarray(py))?;
    d.set_item("n_tiles", N_TILES)?;
    d.set_item("n_vertices", N_VERTICES)?;
    d.set_item("n_edges", N_EDGES)?;
    d.set_item("max_seats", MAX_SEATS)?;
    d.set_item("tile_offset", TILE_OFFSET)?;
    d.set_item("vertex_offset", VERTEX_OFFSET)?;
    d.set_item("edge_offset", EDGE_OFFSET)?;
    d.set_item("seat_offset", SEAT_OFFSET)?;
    d.set_item("global_offset", GLOBAL_OFFSET)?;
    d.set_item("n_tokens", N_TOKENS)?;
    d.set_item("n_features", N_FEATURES)?;
    Ok(d.into_any().unbind())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};

    use catan::board::layout;
    use catan::game::{legal, Action, Error, Game, Notification};
    use catan::player::{generate_possible_actions, init_global_possible_actions, CatanPlayer};

    use crate::{PyCatanObservation, PyObservationFormat};

    #[test]
    fn token_layout_constants() {
        assert_eq!(N_TOKENS, 150);
        assert_eq!((VERTEX_OFFSET, EDGE_OFFSET, SEAT_OFFSET, GLOBAL_OFFSET), (19, 73, 145, 149));
        let l = &*layout::DEFAULT;
        assert_eq!((l.hexes.len(), l.intersections.len(), l.paths.len()), (N_TILES, N_VERTICES, N_EDGES));
    }

    #[test]
    fn topology_counts() {
        let topo = graph_topology(&layout::DEFAULT);
        // タイル→頂点：全タイルが6
        assert_eq!(topo.tile_vertex.len(), 114);
        let mut per_tile = vec![0; N_TILES];
        let mut per_vertex_tiles = vec![0; N_VERTICES];
        for &(t, v) in &topo.tile_vertex {
            per_tile[t] += 1;
            per_vertex_tiles[v] += 1;
        }
        assert!(per_tile.iter().all(|&n| n == 6));
        // 頂点に接するタイルは1〜3（3つ：24、2つ：12、1つ：18）
        let count = |xs: &Vec<usize>, k: usize| xs.iter().filter(|&&n| n == k).count();
        assert_eq!((count(&per_vertex_tiles, 1), count(&per_vertex_tiles, 2), count(&per_vertex_tiles, 3)), (18, 12, 24));
        // 頂点→辺：辺はどれも2つの頂点、頂点は2本か3本の辺
        assert_eq!(topo.vertex_edge.len(), 144);
        let mut per_edge = vec![0; N_EDGES];
        let mut per_vertex_edges = vec![0; N_VERTICES];
        for &(v, e) in &topo.vertex_edge {
            per_edge[e] += 1;
            per_vertex_edges[v] += 1;
        }
        assert!(per_edge.iter().all(|&n| n == 2));
        assert_eq!((count(&per_vertex_edges, 2), count(&per_vertex_edges, 3)), (18, 36));
        // 頂点–頂点：辺1本でつながる組と同じ（72組）
        assert_eq!(topo.vertex_vertex.len(), 72);
        let mut via_edges: Vec<(usize, usize)> = (0..N_EDGES)
            .map(|e| {
                let vs: Vec<usize> = topo.vertex_edge.iter().filter(|&&(_, f)| f == e).map(|&(v, _)| v).collect();
                (vs[0].min(vs[1]), vs[0].max(vs[1]))
            })
            .collect();
        via_edges.sort();
        let mut vv = topo.vertex_vertex.clone();
        vv.sort();
        assert_eq!(vv, via_edges);
        // 辺–辺：頂点を共有する組と同じ（126組）
        assert_eq!(topo.edge_edge.len(), 126);
        let mut share: Vec<(usize, usize)> = Vec::new();
        for v in 0..N_VERTICES {
            let es: Vec<usize> = topo.vertex_edge.iter().filter(|&&(w, _)| w == v).map(|&(_, e)| e).collect();
            for a in 0..es.len() {
                for b in (a + 1)..es.len() {
                    share.push((es[a].min(es[b]), es[a].max(es[b])));
                }
            }
        }
        share.sort();
        share.dedup();
        let mut ee = topo.edge_edge.clone();
        ee.sort();
        assert_eq!(ee, share);
    }

    /// 毎手、トークンの行列を Xdim の観測（盤面・ベクトル）と突き合わせるランダムなプレイヤー
    struct CheckingPlayer {
        position: PlayerId,
        rng: SmallRng,
        picks: usize,
        stats: Rc<RefCell<Stats>>,
        /// プレイヤー間の交易を使うか。使うときは1ターンに1回まで提案する（学習の --trade_limit 1 と同じ）
        trades: bool,
        proposed_this_turn: bool,
    }

    #[derive(Default)]
    struct Stats {
        checked: usize,
        cities: usize,
        thief_moved: usize,
        opponent_new_dev: usize,
        trade_offers_seen: usize,
    }

    fn check(player: PlayerId, state: &State, phase: &Phase, trade_allowed: bool, stats: &mut Stats) {
        let format = PyObservationFormat::default();
        let tokens = generate_tokens(player, state, phase, trade_allowed);
        let board = PyCatanObservation::generate_board(format, player, state);
        let flat = PyCatanObservation::generate_flat(player, state, phase, trade_allowed);
        let n = state.player_count() as usize;
        let layout = state.get_layout();
        assert_eq!(tokens.dim(), (N_TOKENS, N_FEATURES));

        // タイル（Xdim の盤面 0..5：資源ごとに数字、5：砂漠、6：盗賊）
        for (i, coord) in layout.hexes.iter().enumerate() {
            let (x, y) = format.map(*coord);
            let row = tokens.row(TILE_OFFSET + i);
            let res = row[col::TILE_RESOURCE] as usize;
            if res == 5 {
                assert_eq!(board[(x, y, 5)], 1);
                assert_eq!(row[col::TILE_NUMBER], 0);
            } else {
                assert_eq!(board[(x, y, res)], row[col::TILE_NUMBER]);
                assert!((2..=12).contains(&row[col::TILE_NUMBER]));
            }
            assert_eq!(board[(x, y, 6)], row[col::TILE_THIEF]);
        }
        // 頂点（港 7+n..13+n、建物 13+n+相対の席）
        let c_harbor = 7 + n;
        let c_buildings = c_harbor + 6;
        for (i, coord) in layout.intersections.iter().enumerate() {
            let (x, y) = format.map(*coord);
            let row = tokens.row(VERTEX_OFFSET + i);
            let h = row[col::VERTEX_HARBOR];
            for k in 0..6 {
                let expected = match h {
                    0 => 0,
                    6 => if k == 5 { 1 } else { 0 },
                    r => if k == (r - 1) as usize { 1 } else { 0 },
                };
                assert_eq!(board[(x, y, c_harbor + k)], expected, "harbor at vertex {}", i);
            }
            for s in 0..n {
                let expected = if row[col::VERTEX_OWNER] == s as i8 { row[col::VERTEX_BUILDING] } else { 0 };
                assert_eq!(board[(x, y, c_buildings + s)], expected, "building at vertex {} seat {}", i, s);
            }
            assert_eq!(row[col::VERTEX_OWNER] == NO_OWNER, row[col::VERTEX_BUILDING] == 0);
            if row[col::VERTEX_BUILDING] == 2 {
                stats.cities += 1;
            }
        }
        // 辺（道 7+相対の席）
        for (i, coord) in layout.paths.iter().enumerate() {
            let (x, y) = format.map(*coord);
            let owner = tokens[(EDGE_OFFSET + i, col::EDGE_OWNER)];
            for s in 0..n {
                assert_eq!(board[(x, y, 7 + s)], if owner == s as i8 { 1 } else { 0 }, "road at edge {} seat {}", i, s);
            }
        }
        // 自分の席（Xdim のベクトル 0..29）
        let me = tokens.row(SEAT_OFFSET);
        assert_eq!((me[col::SEAT_VALID], me[col::SEAT_IS_SELF]), (1, 1));
        for r in 0..5 {
            assert_eq!(me[col::SEAT_RESOURCES + r], flat[r]);
        }
        assert_eq!(me[col::SEAT_RESOURCE_TOTAL], (0..5).map(|r| flat[r]).sum::<i8>());
        assert_eq!(
            (me[col::SEAT_ROAD_PIECES], me[col::SEAT_SETTLEMENT_PIECES], me[col::SEAT_CITY_PIECES], me[col::SEAT_KNIGHTS]),
            (flat[5], flat[6], flat[7], flat[8])
        );
        for d in 0..5 {
            assert_eq!(me[col::SEAT_DEV + d], flat[9 + d]);
            assert_eq!(me[col::SEAT_NEW_DEV + d], flat[14 + d]);
        }
        assert_eq!(me[col::SEAT_DEV_TOTAL], (9..19).map(|j| flat[j]).sum::<i8>());
        for h in 0..6 {
            assert_eq!(me[col::SEAT_HARBORS + h], flat[19 + h]);
        }
        assert_eq!(
            (me[col::SEAT_LONGEST_ROAD], me[col::SEAT_LARGEST_ARMY], me[col::SEAT_PUBLIC_VP], me[col::SEAT_TOTAL_VP]),
            (flat[25], flat[26], flat[27], flat[28])
        );
        // 相手の席（Xdim のベクトル 20+k*9..）。自分だけの列は0
        for k in 1..n {
            let row = tokens.row(SEAT_OFFSET + k);
            let o = 20 + k * 9;
            assert_eq!((row[col::SEAT_VALID], row[col::SEAT_IS_SELF]), (1, 0));
            assert_eq!(
                (row[col::SEAT_RESOURCE_TOTAL], row[col::SEAT_ROAD_PIECES], row[col::SEAT_SETTLEMENT_PIECES], row[col::SEAT_CITY_PIECES], row[col::SEAT_KNIGHTS]),
                (flat[o], flat[o + 1], flat[o + 2], flat[o + 3], flat[o + 4])
            );
            // 開発カードの枚数：Xdim は買ったばかりのカードを含まない
            let p = relative::offset_to_player_id(player, k as u8, n as u8);
            let new_dev = state.get_player_hand(p).new_development_cards.total() as i8;
            if new_dev > 0 {
                stats.opponent_new_dev += 1;
            }
            assert_eq!(row[col::SEAT_DEV_TOTAL], flat[o + 5] + new_dev);
            assert_eq!((row[col::SEAT_LONGEST_ROAD], row[col::SEAT_LARGEST_ARMY], row[col::SEAT_PUBLIC_VP]), (flat[o + 6], flat[o + 7], flat[o + 8]));
            assert!(row.iter().skip(col::SEAT_TOTAL_VP).all(|&v| v == 0), "hidden columns of seat {}", k);
        }
        // 空きの席はすべて0
        for k in n..MAX_SEATS {
            assert!(tokens.row(SEAT_OFFSET + k).iter().all(|&v| v == 0));
        }
        // 全体（Xdim のベクトル：山札の残り、局面の段階3つ）
        let c_state = 20 + n * 9;
        let g = tokens.row(GLOBAL_OFFSET);
        assert_eq!(g[col::GLOBAL_DEV_DECK], flat[c_state]);
        assert_eq!(
            (g[col::GLOBAL_PREROLL], g[col::GLOBAL_DEV_READY], g[col::GLOBAL_ROAD_BUILDING]),
            (flat[c_state + 1], flat[c_state + 2], flat[c_state + 3])
        );
        assert_eq!(g[col::GLOBAL_PLAYER_COUNT], n as i8);
        // 使わない列は0
        for r in 0..N_TILES {
            assert!(tokens.row(TILE_OFFSET + r).iter().skip(3).all(|&v| v == 0));
        }
        for r in 0..N_VERTICES {
            assert!(tokens.row(VERTEX_OFFSET + r).iter().skip(3).all(|&v| v == 0));
        }
        for r in 0..N_EDGES {
            assert!(tokens.row(EDGE_OFFSET + r).iter().skip(1).all(|&v| v == 0));
        }
        // 交易の列（Xdim のベクトルの交易の列：申し込みの5、申し込んだ人 n-1、交易してよいか1）
        let c_trade = c_state + 4;
        for r in 0..5 {
            assert_eq!(g[col::GLOBAL_TRADE_OFFER + r], flat[c_trade + r]);
        }
        for k in 1..MAX_SEATS {
            let expected = if k < n { flat[c_trade + 5 + k - 1] } else { 0 };
            assert_eq!(g[col::GLOBAL_TRADE_PROPOSER + k - 1], expected);
        }
        assert_eq!(g[col::GLOBAL_TRADE_ALLOWED], flat[c_trade + 5 + n - 1]);
        if (0..MAX_SEATS - 1).any(|k| g[col::GLOBAL_TRADE_PROPOSER + k] != 0) {
            stats.trade_offers_seen += 1;
        }
        assert!(g.iter().skip(col::GLOBAL_USED).all(|&v| v == 0));
        stats.checked += 1;
    }

    impl CatanPlayer for CheckingPlayer {
        fn new_game(&mut self, position: PlayerId, _state: &State) {
            self.position = position;
            self.picks = 0;
            self.proposed_this_turn = false;
        }
        fn pick_action(&mut self, phase: &Phase, state: &State) -> Action {
            self.picks += 1;
            if self.picks > 1500 {
                return Action::Exit;
            }
            let trade_allowed = self.trades && !self.proposed_this_turn;
            check(self.position, state, phase, trade_allowed, &mut self.stats.borrow_mut());
            let mut possible = Vec::new();
            generate_possible_actions(&mut possible, self.position, state, self.trades, true);
            let legal: Vec<Action> = possible.into_iter().filter(|a| legal::legal(phase, state, *a, trade_allowed).is_ok()).collect();
            let action = legal[self.rng.random_range(0..legal.len())];
            match action {
                Action::TradePlayers { .. } => self.proposed_this_turn = true,
                Action::EndTurn => self.proposed_this_turn = false,
                _ => {}
            }
            if let Action::MoveThief { .. } = action {
                self.stats.borrow_mut().thief_moved += 1;
            }
            action
        }
        fn bad_action(&mut self, error: Error) {
            panic!("legal action rejected: {:?}", error);
        }
        fn notify(&mut self, _notification: &Notification) {}
        fn results(&mut self, _state: &State, _winner: PlayerId) {}
    }

    fn play_checking_games(players: usize, trades: bool, seed: u64) -> Rc<RefCell<Stats>> {
        let stats = Rc::new(RefCell::new(Stats::default()));
        let mut game = Game::with_seed(seed + players as u64);
        for i in 0..players {
            game.add_player(Box::new(CheckingPlayer {
                position: PlayerId::NONE,
                rng: SmallRng::seed_from_u64(1000 * players as u64 + i as u64 + seed),
                picks: 0,
                stats: stats.clone(),
                trades,
                proposed_this_turn: false,
            }));
        }
        for _ in 0..3 {
            let _ = game.setup_and_play();
        }
        stats
    }

    #[test]
    fn tokens_match_xdim_observation_with_player_trades() {
        // 交易ありの対局で、全体のトークンの交易の列が Xdim のベクトルの交易の列と一致する
        init_global_possible_actions(4);
        for players in 2..=4usize {
            let stats = play_checking_games(players, true, 200);
            let s = stats.borrow();
            println!("players={} checked={} trade_offers_seen={}", players, s.checked, s.trade_offers_seen);
            assert!(s.checked > 1000 && s.trade_offers_seen > 0, "players={}", players);
        }
    }

    #[test]
    fn tokens_match_xdim_observation_in_random_games() {
        init_global_possible_actions(4);
        for players in 2..=4usize {
            let stats = play_checking_games(players, false, 100);
            let s = stats.borrow();
            println!(
                "players={} checked={} cities_seen={} thief_moves={} opponent_new_dev_seen={}",
                players, s.checked, s.cities, s.thief_moved, s.opponent_new_dev
            );
            // 終盤の局面（都市・盗賊の移動）まで確かめたことを確認する
            assert!(s.checked > 1000 && s.cities > 0 && s.thief_moved > 0, "players={}", players);
        }
    }
}
