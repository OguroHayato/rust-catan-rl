"""学習・推論の数値精度の切り替え（--precision {fp32,bf16,fp16}）。

- fp32: autocast なし（既定）。RTX 2080 Ti（Turing）は bf16 に非対応のため
- bf16: CUDA のときだけ bfloat16 の autocast（以前の train.py の挙動）
- fp16: CUDA のときだけ float16 の autocast。勾配のアンダーフローを防ぐため
        学習側では GradScaler を有効にする

CPU や MPS では、どの値を指定しても autocast は無効（以前と同じく CUDA だけで使う）。
"""

import torch

PRECISIONS = ("fp32", "bf16", "fp16")

_DTYPES = {
    "fp32": None,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


class Precision:
    def __init__(self, precision: str, device: torch.device):
        if precision not in _DTYPES:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
        self.precision = precision
        self.device = torch.device(device)
        dtype = _DTYPES[precision]
        # autocast は CUDA のときだけ使う
        self.enabled = dtype is not None and self.device.type == "cuda"
        # 無効のときも autocast に渡す dtype は必要なので、何か入れておく
        self.dtype = dtype if dtype is not None else torch.bfloat16

    @property
    def use_grad_scaler(self) -> bool:
        """fp16 のときだけ GradScaler を使う（bf16 は指数部が fp32 と同じなので不要）。"""
        return self.enabled and self.precision == "fp16"

    def autocast(self):
        return torch.amp.autocast(device_type=self.device.type, enabled=self.enabled, dtype=self.dtype)

    def grad_scaler(self) -> torch.amp.GradScaler:
        device_type = self.device.type if self.device.type == "cuda" else "cpu"
        return torch.amp.GradScaler(device_type, enabled=self.use_grad_scaler)

    def __repr__(self):
        return f"Precision({self.precision}, device={self.device.type}, autocast={'on ' + str(self.dtype) if self.enabled else 'off'})"
