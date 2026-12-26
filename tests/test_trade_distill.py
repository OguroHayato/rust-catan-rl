"""HTA の提案の頭の損失（trade_distill_loss）が、--precision のどの型でも計算できるか"""
import pytest
import torch
import torch.nn.functional as F

from pycatan.train.utils import trade_distill_loss


def case(dtype):
    torch.manual_seed(0)
    logits = (torch.randn(8, 120) * 4).to(dtype)
    mask = torch.rand(8, 120) < 0.4
    mask[:, 7] = True
    return logits, mask, torch.full((8,), 7)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_finite_loss_and_gradient(dtype):
    logits, mask, targets = case(dtype)
    logits.requires_grad_()
    loss = trade_distill_loss(logits, mask, targets)
    loss.backward()
    assert loss.dtype == torch.float32 and torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert (logits.grad[~mask] == 0).all()  # 合法でない交換は学習されない


def test_fp32_is_unchanged():
    logits, mask, targets = case(torch.float32)
    before = F.cross_entropy(logits.masked_fill(~mask, -1e9), targets)  # 2026-12-26 より前の train.py の式
    assert torch.equal(trade_distill_loss(logits, mask, targets), before)
