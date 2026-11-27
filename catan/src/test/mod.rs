use crate::game::{Game, GameResult};
use crate::player::Randomy;
use crate::state::PlayerId;

#[test]
fn play_random_game() {
      // Initialize global possible actions before creating players (for DetailedIdGameHistory)
   crate::player::init_global_possible_actions(4);

   let mut game = Game::new();
   game.add_player(Box::new(Randomy::new_player(false)));
   game.add_player(Box::new(Randomy::new_player(false)));
   game.add_player(Box::new(Randomy::new_player(false)));
   game.add_player(Box::new(Randomy::new_player(false)));

   let (history, result) = game.setup_and_play();
   match result {
      GameResult::Finished { winner } => {
         assert_ne!(winner, PlayerId::NONE);
         // Winner should be one of the 4 players
         assert!(winner.to_u8() < 4);
      },
      _ => panic!("Game should finish with a winner"),
   }
   drop(history);

   // trade_activated = trueの場合もテスト
   let mut game = Game::new();
   game.add_player(Box::new(Randomy::new_player(true)));
   game.add_player(Box::new(Randomy::new_player(true)));
   game.add_player(Box::new(Randomy::new_player(true)));
   game.add_player(Box::new(Randomy::new_player(true)));
   let (history, result) = game.setup_and_play();
   match result {
      GameResult::Finished { winner } => {
         assert_ne!(winner, PlayerId::NONE);
         // Winner should be one of the 4 players
         assert!(winner.to_u8() < 4);
      },
      _ => panic!("Game should finish with a winner"),
   }
   drop(history);
}

#[test]
fn test_game_initialization() {
   let game = Game::new();
   assert_eq!(game.players.len(), 0);
}

#[test]
fn test_game_add_players() {
   // Initialize global possible actions
   crate::player::init_global_possible_actions(4);

   let mut game = Game::new();
   game.add_player(Box::new(Randomy::new_player(false)));
   assert_eq!(game.players.len(), 1);

   game.add_player(Box::new(Randomy::new_player(false)));
   assert_eq!(game.players.len(), 2);
}

#[test]
fn test_game_coherence_check() {
   use crate::state::TricellState;
   use crate::board::setup;
   use rand::SeedableRng;
   use rand::rngs::SmallRng;

   let seed = 12345u64;
   let mut rng = SmallRng::seed_from_u64(seed);
   let state = setup::random_default::<TricellState, SmallRng>(&mut rng, 4);

   // Verify basic state properties
   assert_eq!(state.player_count(), 4);

   // Check that resources in bank are reasonable
   use crate::utils::Resource;
   let bank = state.get_bank_resources();
   for res in Resource::ALL.iter() {
      let val = bank[*res];
      assert!(val >= 0 && val <= 19, "Bank resource {} should be between 0 and 19, got {}", res, val);
   }
}

#[test]
fn test_multiple_games_sequential() {
    // Initialize global possible actions once
   crate::player::init_global_possible_actions(4);

    // Play multiple games sequentially to ensure state cleanup works
    for _ in 0..2 {
        let mut game = Game::new();
        game.add_player(Box::new(Randomy::new_player(false)));
        game.add_player(Box::new(Randomy::new_player(false)));
        game.add_player(Box::new(Randomy::new_player(false)));
        game.add_player(Box::new(Randomy::new_player(false)));

        let (_, result) = game.setup_and_play();

        match result {
            GameResult::Finished { winner: _ } => (),
            _ => panic!("Game should finish with a winner"),
        }
    }
}
// ---------------------------------------------------------------------------
// 種の再現性（Game::with_seed）

/// 合法手のうち、手番ごとに決まった規則で選ぶ（エンジン側の乱数以外に乱数を使わない）プレイヤー。
/// 選んだ手を記録し、max_picks 回で対局を打ち切る
struct DeterministicPlayer {
   position: PlayerId,
   picks: std::rc::Rc<std::cell::RefCell<Vec<crate::game::Action>>>,
   max_picks: usize,
}

impl crate::player::CatanPlayer for DeterministicPlayer {
   fn new_game(&mut self, position: PlayerId, _state: &crate::state::State) {
      self.position = position;
   }
   fn pick_action(&mut self, phase: &crate::game::Phase, state: &crate::state::State) -> crate::game::Action {
      if self.picks.borrow().len() >= self.max_picks {
         return crate::game::Action::Exit;
      }
      let mut possible = Vec::new();
      crate::player::generate_possible_actions(&mut possible, self.position, state, false, false);
      let legal: Vec<_> = possible.into_iter()
         .filter(|a| crate::game::legal::legal(phase, state, *a, true).is_ok())
         .collect();
      // 手数に応じて選ぶ位置をずらす（いつも先頭だと同じ手を繰り返しやすいため）
      let n = self.picks.borrow().len();
      let action = legal[(n * 7 + 3) % legal.len()];
      self.picks.borrow_mut().push(action);
      action
   }
   fn bad_action(&mut self, error: crate::game::Error) { panic!("legal action rejected: {:?}", error); }
   fn notify(&mut self, _notification: &crate::game::Notification) {}
   fn results(&mut self, _state: &crate::state::State, _winner: PlayerId) {}
}

fn play_seeded(seed: Option<u64>, players: usize, games: usize) -> Vec<Vec<crate::game::Action>> {
   crate::player::init_global_possible_actions(4);
   let mut game = match seed { Some(s) => Game::with_seed(s), None => Game::new() };
   let picks = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
   for _ in 0..players {
      game.add_player(Box::new(DeterministicPlayer { position: PlayerId::NONE, picks: picks.clone(), max_picks: 400 }));
   }
   let mut all = Vec::new();
   for _ in 0..games {
      picks.borrow_mut().clear();
      let _ = game.setup_and_play();
      all.push(picks.borrow().clone());
   }
   all
}

#[test]
fn seeded_games_are_reproducible() {
   for players in 2..=4 {
      // 同じ種なら、続けて回した各局（盤面・手番の順・ダイス）がすべて一致する
      let a = play_seeded(Some(42), players, 3);
      let b = play_seeded(Some(42), players, 3);
      assert_eq!(a, b, "players={}", players);
      // 同じ Game の中でも局ごとに盤面が変わる（種の列が進む）
      assert_ne!(a[0], a[1], "players={}", players);
      // 種が違えば別の対局になる
      let c = play_seeded(Some(43), players, 3);
      assert_ne!(a, c, "players={}", players);
   }
}
