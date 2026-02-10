from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .model import Transformer


def subsequent_mask(size: int, device: torch.device | None = None) -> Tensor:
    mask = torch.ones((1, 1, size, size), dtype=torch.bool, device=device)
    return torch.tril(mask)


def make_src_mask(src_tokens: Tensor, pad_idx: int) -> Tensor:
    return (src_tokens != pad_idx).unsqueeze(1).unsqueeze(2)


def make_tgt_mask(tgt_tokens: Tensor, pad_idx: int) -> Tensor:
    pad_mask = (tgt_tokens != pad_idx).unsqueeze(1).unsqueeze(2)
    causal_mask = subsequent_mask(tgt_tokens.size(1), device=tgt_tokens.device)
    return pad_mask & causal_mask


class LabelSmoothingLoss(nn.Module):
    def __init__(self, vocab_size: int, padding_idx: int, smoothing: float = 0.1) -> None:
        super().__init__()
        if not 0.0 <= smoothing < 1.0:
            raise ValueError("smoothing must be in [0, 1).")
        if vocab_size <= 2:
            raise ValueError("vocab_size must be greater than 2 for label smoothing.")

        self.vocab_size = vocab_size
        self.padding_idx = padding_idx
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        if logits.dim() == 3:
            logits = logits.reshape(-1, logits.size(-1))
            target = target.reshape(-1)

        log_probs = F.log_softmax(logits, dim=-1)

        true_dist = torch.full_like(log_probs, self.smoothing / (self.vocab_size - 2))
        true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
        true_dist[:, self.padding_idx] = 0.0

        pad_positions = target.eq(self.padding_idx)
        true_dist[pad_positions] = 0.0

        loss = F.kl_div(log_probs, true_dist, reduction="sum")
        non_pad_tokens = (~pad_positions).sum().clamp(min=1)
        return loss / non_pad_tokens


class NoamScheduler:
    """Optimizer wrapper using the original Transformer learning-rate schedule."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        model_size: int,
        factor: float = 1.0,
        warmup_steps: int = 4000,
    ) -> None:
        if warmup_steps <= 0:
            raise ValueError("warmup_steps must be > 0.")
        self.optimizer = optimizer
        self.model_size = model_size
        self.factor = factor
        self.warmup_steps = warmup_steps
        self.step_num = 0
        self.current_lr = 0.0

    def _rate(self, step: int) -> float:
        step = max(step, 1)
        return self.factor * (
            self.model_size ** (-0.5) * min(step ** (-0.5), step * (self.warmup_steps ** (-1.5)))
        )

    def step(self) -> float:
        self.step_num += 1
        lr = self._rate(self.step_num)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        self.current_lr = lr
        return lr

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:
        return {
            "model_size": self.model_size,
            "factor": self.factor,
            "warmup_steps": self.warmup_steps,
            "step_num": self.step_num,
            "current_lr": self.current_lr,
            "optimizer": self.optimizer.state_dict(),
        }

    def load_state_dict(self, state_dict: dict) -> None:
        self.model_size = state_dict["model_size"]
        self.factor = state_dict["factor"]
        self.warmup_steps = state_dict["warmup_steps"]
        self.step_num = state_dict["step_num"]
        self.current_lr = state_dict["current_lr"]
        self.optimizer.load_state_dict(state_dict["optimizer"])


@dataclass
class TrainStepResult:
    loss: float
    tokens: int
    learning_rate: float


def train_step(
    model: Transformer,
    src_tokens: Tensor,
    tgt_input_tokens: Tensor,
    tgt_output_tokens: Tensor,
    pad_idx: int,
    criterion: nn.Module,
    optimizer: NoamScheduler,
    clip_grad_norm: float | None = 1.0,
) -> TrainStepResult:
    model.train()
    src_mask = make_src_mask(src_tokens, pad_idx)
    tgt_mask = make_tgt_mask(tgt_input_tokens, pad_idx)

    optimizer.zero_grad()
    logits = model(src_tokens, tgt_input_tokens, src_mask, tgt_mask)
    loss = criterion(logits, tgt_output_tokens)
    loss.backward()

    if clip_grad_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)

    learning_rate = optimizer.step()
    non_pad_tokens = int((tgt_output_tokens != pad_idx).sum().item())
    return TrainStepResult(loss=float(loss.item()), tokens=non_pad_tokens, learning_rate=learning_rate)


@torch.no_grad()
def greedy_decode(
    model: Transformer,
    src_tokens: Tensor,
    src_mask: Tensor,
    max_len: int,
    start_symbol: int,
    pad_idx: int,
    end_symbol: int | None = None,
) -> Tensor:
    model.eval()
    memory = model.encode(src_tokens, src_mask)
    ys = torch.full((src_tokens.size(0), 1), start_symbol, dtype=torch.long, device=src_tokens.device)

    for _ in range(max_len - 1):
        tgt_mask = make_tgt_mask(ys, pad_idx)
        decoder_output = model.decode(memory, src_mask, ys, tgt_mask)
        logits = model.generator(decoder_output[:, -1])
        next_word = torch.argmax(logits, dim=-1, keepdim=True)
        ys = torch.cat([ys, next_word], dim=1)

        if end_symbol is not None and torch.all(next_word.squeeze(1).eq(end_symbol)):
            break

    return ys
