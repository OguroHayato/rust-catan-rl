import argparse
from pycatan import PyObservationFormat, SingleEnvironment
from .agents import WithTradeAgent, NoTradeAgent, GTNoTradeAgent, TwoStageTradeAgent, FlatTradeAgent
from .jsettlers_bot import JSettlersBot

def run_bot():
    parser = argparse.ArgumentParser(description='JSettlers Python Bot')
    parser.add_argument('host', help='Server Host')
    parser.add_argument('port', type=int, help='Server Port')
    parser.add_argument('nickname', help='Bot Nickname')
    parser.add_argument('cookie', help='Auth Cookie (dummy)')
    parser.add_argument('--enable_trade', action='store_true', help='Enable trade actions in the agent')
    parser.add_argument('--main_model', default='None', help='Path to the main model (if using a custom one, .onnx format)')
    parser.add_argument('--trade_model', default='None', help='Path to the trade model (if using a custom one, .onnx format)')
    parser.add_argument('--model_type', default='xdim', choices=['xdim', 'gt'],
                        help='xdim: Xdim/HTA の ONNX（入力 board・flat）、gt: GT の ONNX（入力 tokens）')
    parser.add_argument('--two_stage', action='store_true',
                        help='交易を PPO の手として2段で選ぶモデル（Xdim-B・GT-B）。--enable_trade と一緒に使う（docs/trade_two_stage.md）')
    
    parser.add_argument('--flat_trade', action='store_true',
                        help='交易も通常の手と1つに並べて選ぶモデル（GT＋Flat）。--enable_trade と一緒に使う（docs/trade_two_stage.md）')
    parser.add_argument('--create', action='store_true', help='Create a new game instead of joining')
    parser.add_argument('--reset', action='store_true', help='Reset the game')
    parser.add_argument('--interactive', action='store_true', help='Run in interactive mode (controlled via stdin)')
    parser.add_argument('--game', default='pycatan_game', help='Game name to join (if not creating)')
    
    parser.add_argument('--seat', type=int, default=0, help='Seat number to request (0-3)')
    parser.add_argument('--wait_time', type=float, default=0.0, help='Seconds to wait before selecting an action (for better GUI visibility)')

    parser.add_argument('--message_log', default=None,
                        help='送受信したメッセージを1局ごとに残すファイル（.jsonl.zst、message_log.py）。指定しなければ残さない')

    args = parser.parse_args()
    device = "cpu"
    fmt = PyObservationFormat()
    dummy_env = SingleEnvironment.new(
        format=fmt,
        opponents=3,
        trade_activated=True,
    )
    player_id, board, flat, legal_mask, trade_mask, position, done = dummy_env.start()
    dummy_env.close()
    args.action_dim = legal_mask.shape[0]
    args.trade_action_dim = trade_mask.shape[0]
    config = vars(args)
    config["num_players"] = 4
    config["trade_info_dim"] = 5 + (config["num_players"] - 1)
    config["trade_pruning_k"] = 50

    # ボット作成
    if (args.two_stage or args.flat_trade) and not args.enable_trade:
        parser.error("--two_stage・--flat_trade は --enable_trade と一緒に使う")
    if args.two_stage and args.flat_trade:
        parser.error("--two_stage と --flat_trade は、モデルに合うほうだけを付ける")
    if args.flat_trade:
        agent = FlatTradeAgent(config, device, model_type=args.model_type)
    elif args.two_stage:
        agent = TwoStageTradeAgent(config, device, model_type=args.model_type)
    elif args.model_type == "gt":
        if args.enable_trade:
            parser.error("交易なしの GT は --enable_trade とは使えない（交易ありの GT-B は --two_stage、GT＋Flat は --flat_trade も付ける）")
        agent = GTNoTradeAgent(config, device)
    elif args.enable_trade:
        agent = WithTradeAgent(config, device)
    else:
        agent = NoTradeAgent(config, device)

    bot = JSettlersBot(args.host, args.port, args.nickname, args.cookie, agent, device=device, create=args.create,
                       message_log=args.message_log)
    
    bot.connect()
    bot.authenticate() 

    # 実行モードの指定

    if args.interactive:
        # print(f"🎮 Mode: INTERACTIVE")
        bot.run_interactive()
        return

    if args.create:
        # print(f"🛠️  Mode: CREATOR")
         # 作成モード: CPUボットの数も渡す
        bot.run(mode="create", game_name=args.game, seat_num=args.seat)
        
    elif args.game:
        # print(f"👉 Mode: JOINER (Joining '{args.game}')")
        # 参加モード: 既存ゲームに入るだけ
        bot.run(mode="join", game_name=args.game, seat_num=args.seat)
        
    else:
        # デフォルト動作（ランダム作成、CPU3体）
        bot.run(mode="create", num_robots=3)

if __name__ == "__main__":
    run_bot()