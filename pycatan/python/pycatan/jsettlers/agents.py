import numpy as np
import time
from pycatan.utils import TradeDecisionHandler_onnx
from pycatan.inference import OnnxInfer, OnnxInfer_TradeExpector
from importlib import resources

# バッチサイズ1での動作を想定
class BaseAgent:
    graph = False  # True なら JSettlers の局面を GT 用のトークンの行列で受け取る（jsettlers_bot.make_decision）

    def __init__(self, config, device):
        self.config = config
        self.device = device
        pkg_root = resources.files("pycatan")
        if config["main_model"] != "None":
            self.main_model_path = config["main_model"]
        else:
            self.main_model_path = str(pkg_root / "main_model.onnx")
        if config["trade_model"] != "None":
            self.trade_model_path = config["trade_model"]
        else:
            self.trade_model_path = str(pkg_root / "trade_model.onnx")
            
        self.policy_model = OnnxInfer(self.main_model_path, device)
        self.trade_model = OnnxInfer_TradeExpector(self.trade_model_path, device)

        self.config["trade_pruning_k"] = 50  # 対戦時は大きめに, 全部読んでもいいかも, gumbel noiseはいれない
        self.trade_handler = TradeDecisionHandler_onnx(
            self.config, self.device
        )
        self.wait_time = config.get("wait_time", 0.0)

    def act(self, board, flat, normal_mask, trade_mask=None):
        raise NotImplementedError

class NoTradeAgent(BaseAgent): # 提案しないし, 受諾もしない

    def __init__(self, config, device):
        super().__init__(config, device)
        self.TRADE_ACCEPT_ID = self.config["action_dim"] - 3  # 取引受諾アクションID
        self.TRADE_REJECT_ID = self.config["action_dim"] - 2  # 取引拒否アクションID
        self.TRADE_PROPOSE_ID = self.config["action_dim"] - 1 # 取引提案アクションID

    def act(self, board, flat, normal_mask, trade_mask=None):
        # wait_timeが指定されていれば、行動選択前に待機する
        if self.wait_time > 0:
            time.sleep(self.wait_time)
        # 先頭にバッチ次元を追加
        board = board[np.newaxis, ...]  # (w, h, c) -> (1, w, h, c)
        flat = flat[np.newaxis, ...]   # (scalar_dim,) -> (1, scalar_dim)
        normal_mask = normal_mask[np.newaxis, ...]  # (action_dim,) -> (1, action_dim)

        board = np.transpose(board, (0, 3, 2, 1)) # (w, h, c) -> (c, h, w)

        policy_out = self.policy_model.infer_naive(board, flat)
        logits = policy_out[0]  # (action_dim,)
        masked_logits = np.where(normal_mask, logits, -np.inf)
        masked_logits[:, self.TRADE_PROPOSE_ID] = -np.inf
        masked_logits[:, self.TRADE_ACCEPT_ID] = -np.inf
        action = np.argmax(masked_logits, axis=1)

        return action.item()

class GTNoTradeAgent: # GT（Graph Transformer）のモデル。交易の頭を持たないので、提案しないし受諾もしない
    """GT の ONNX（pycatan.train.gt_model.export_onnx、入力 tokens）で手を選ぶ。

    手の選び方は NoTradeAgent と同じ：合法手のうち確率が一番高い手。交易の提案と承諾は選ばない
    （SmartBot から提案されたら必ず断る）。銀行・港との交易は通常の手なので使う。
    """
    graph = True

    def __init__(self, config, device):
        import onnxruntime as ort
        if config["main_model"] == "None":
            raise ValueError("GT には --main_model で GT の ONNX を指定する（公開モデルは Xdim）")
        self.config = config
        self.session = ort.InferenceSession(config["main_model"], providers=["CPUExecutionProvider"])
        names = [i.name for i in self.session.get_inputs()]
        if names != ["tokens"]:
            raise ValueError(f"{config['main_model']} は GT の ONNX ではない（入力 {names}）")
        self.TRADE_ACCEPT_ID = self.config["action_dim"] - 3
        self.TRADE_PROPOSE_ID = self.config["action_dim"] - 1
        self.wait_time = config.get("wait_time", 0.0)

    def act(self, tokens, flat, normal_mask, trade_mask=None):
        if self.wait_time > 0:
            time.sleep(self.wait_time)
        logits = self.session.run(None, {"tokens": tokens[np.newaxis].astype(np.float32)})[0]
        masked_logits = np.where(normal_mask[np.newaxis], logits, -np.inf)
        masked_logits[:, self.TRADE_PROPOSE_ID] = -np.inf
        masked_logits[:, self.TRADE_ACCEPT_ID] = -np.inf
        return np.argmax(masked_logits, axis=1).item()


class TwoStageTradeAgent:
    """交易を PPO の手として2段で選ぶモデル（Xdim-B・GT-B）。docs/trade_two_stage.md。

    ONNX の出力の1つ目が1段目（通常の手 ＋ 「提案する」、4人戦で 374）、最後が2段目（交換 × 相手、360）。
    - Xdim-B：入力 board・flat、出力 move・value・aux（aux が2段目）
    - GT-B：入力 tokens、出力 logits・value・trade_logits
    学習と同じ合成（two_stage_log_probs_np）で平らな行動（373 ＋ 360）の確率にし、合法手のうち確率が一番高い手を選ぶ
    （NoTradeAgent・GTNoTradeAgent と同じく貪欲）。平らな番号は JSettlers の局面の行動の一覧と同じ並び
    （373 以上が交易。番号 373+j は交易の表の j 行目＝交換 j//3 を相対の席 j%3+1 に申し込む）。
    """

    def __init__(self, config, device, model_type="xdim"):
        import onnxruntime as ort
        if config["main_model"] == "None":
            raise ValueError("2段の交易のエージェントには --main_model で Xdim-B か GT-B の ONNX を指定する")
        self.config = config
        self.graph = model_type == "gt"
        self.session = ort.InferenceSession(config["main_model"], providers=["CPUExecutionProvider"])
        names = [i.name for i in self.session.get_inputs()]
        expected = ["tokens"] if self.graph else ["board", "flat"]
        if names != expected:
            raise ValueError(f"{config['main_model']} の入力 {names} が --model_type {model_type} と合わない（{expected}）")
        self._check_outputs(self.session.get_outputs())
        self.wait_time = config.get("wait_time", 0.0)

    def _check_outputs(self, outputs):
        if len(outputs) < 3:
            raise ValueError(f"{self.config['main_model']} に2段目の交易の出力がない（交易なしか Flat のモデル？）")
        self.num_main = outputs[0].shape[-1]  # 374
        self.num_trade = outputs[-1].shape[-1]  # 360

    def _run(self, board, flat):
        if self.graph:
            return self.session.run(None, {"tokens": board[np.newaxis].astype(np.float32)})
        b = np.transpose(board[np.newaxis], (0, 3, 2, 1)).astype(np.float32)  # (w, h, c) -> (c, h, w)
        return self.session.run(None, {"board": b, "flat": flat[np.newaxis].astype(np.float32)})

    def flat_log_probs(self, board, flat, normal_mask, trade_mask):
        """[1, 733] の対数確率（合法でない手は −1e9）"""
        from pycatan.train.two_stage import two_stage_log_probs_np
        out = self._run(board, flat)
        main, trade = out[0], out[-1]
        assert main.shape[-1] == normal_mask.shape[0] and trade.shape[-1] == trade_mask.shape[0], (
            main.shape, trade.shape, normal_mask.shape, trade_mask.shape)
        flat_mask = np.concatenate([normal_mask[:-1], trade_mask]).astype(bool)[np.newaxis]
        return two_stage_log_probs_np(main, trade, flat_mask)

    def act(self, board, flat, normal_mask, trade_mask=None):
        if self.wait_time > 0:
            time.sleep(self.wait_time)
        return int(np.argmax(self.flat_log_probs(board, flat, normal_mask, trade_mask), axis=1)[0])


class FlatTradeAgent(TwoStageTradeAgent):
    """交易も通常の手と1つに並べて選ぶモデル（GT＋Flat、論文の Flat PPO と同じ形）。docs/trade_two_stage.md。

    ONNX の1つ目の出力が平らな行動のロジット（4人戦で 733＝通常の手 373 ＋ 交易 360）。番号の並びと手の選び方
    （合法手のうち確率が一番高い手）は TwoStageTradeAgent と同じ。
    """

    def _check_outputs(self, outputs):
        expected = self.config["action_dim"] - 1 + self.config["trade_action_dim"]  # 「提案する」の1枠を除く
        if outputs[0].shape[-1] != expected:
            raise ValueError(f"{self.config['main_model']} は交易を平らに並べたモデルではない"
                             f"（ロジットが {outputs[0].shape[-1]}、必要なのは {expected}）")

    def flat_log_probs(self, board, flat, normal_mask, trade_mask):
        logits = self._run(board, flat)[0].astype(np.float64)
        mask = np.concatenate([normal_mask[:-1], trade_mask]).astype(bool)[np.newaxis]
        assert logits.shape == mask.shape, (logits.shape, mask.shape)
        x = np.where(mask, logits, -1e9)
        x = x - x.max(axis=1, keepdims=True)
        x = x - np.log(np.exp(x).sum(axis=1, keepdims=True))
        return np.where(mask, x, -1e9).astype(np.float32)


class WithTradeAgent(BaseAgent): # 一手読みで取引を行うエージェント

    def act(self, board, flat, normal_mask, trade_mask):
        # wait_timeが指定されていれば、行動選択前に待機する
        if self.wait_time > 0:
            time.sleep(self.wait_time)
        # バッチ次元の追加
        board = board[np.newaxis, ...]  # (w, h, c) -> (1, w, h, c)
        flat = flat[np.newaxis, ...]   # (scalar_dim,) -> (1, scalar_dim)
        normal_mask = normal_mask[np.newaxis, ...]  # (action_dim,) -> (1, action_dim)
        trade_mask = trade_mask[np.newaxis, ...]  # (trade_action_dim,) -> (1, trade_action_dim)

        board = np.transpose(board, (0, 3, 2, 1)) # (w, h, c) -> (c, h, w)

        policy_out = self.policy_model.infer_naive(board, flat)
        logits = policy_out[0]  # (action_dim,)
        masked_logits = np.where(normal_mask, logits, -np.inf)
        initial_action = np.argmax(masked_logits, axis=1)

        final_actions, _ = self.trade_handler.execute_lookahead(
            policy_model=self.policy_model,
            trade_model=self.trade_model,
            board_batch=board,
            flat_batch=flat,
            original_actions=initial_action, # Tensor shape (1,)
            v_curr=policy_out[1].reshape(-1),       # Tensor shape (1,)
            trade_masks=trade_mask,
            trade_logits=policy_out[2],
        )
            
        return final_actions.item()

