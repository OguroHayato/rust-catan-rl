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

