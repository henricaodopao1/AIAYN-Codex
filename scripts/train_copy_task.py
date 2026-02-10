from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from transformer_paper.model import TransformerConfig, build_transformer
from transformer_paper.training import LabelSmoothingLoss, NoamScheduler, greedy_decode, make_src_mask, train_step


def generate_copy_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    bos_idx: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    src = torch.randint(low=2, high=vocab_size, size=(batch_size, seq_len), device=device)
    tgt_output = src.clone()
    bos = torch.full((batch_size, 1), bos_idx, dtype=torch.long, device=device)
    tgt_input = torch.cat([bos, tgt_output[:, :-1]], dim=1)
    return src, tgt_input, tgt_output


def evaluate_copy_accuracy(
    model: torch.nn.Module,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    bos_idx: int,
    pad_idx: int,
    device: torch.device,
) -> float:
    src, _, _ = generate_copy_batch(batch_size, seq_len, vocab_size, bos_idx, device)
    src_mask = make_src_mask(src, pad_idx)
    decoded = greedy_decode(
        model=model,
        src_tokens=src,
        src_mask=src_mask,
        max_len=seq_len + 1,
        start_symbol=bos_idx,
        pad_idx=pad_idx,
    )
    predicted = decoded[:, 1 : seq_len + 1]
    return float((predicted == src).float().mean().item())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Transformer on a synthetic copy task.")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=10)
    parser.add_argument("--vocab-size", type=int, default=32)
    parser.add_argument("--pad-idx", type=int, default=0)
    parser.add_argument("--bos-idx", type=int, default=1)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--d-ff", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=400)
    parser.add_argument("--lr-factor", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--save-path", type=Path, default=None)
    return parser.parse_args()


def resolve_device(choice: str) -> torch.device:
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)

    config = TransformerConfig(
        src_vocab_size=args.vocab_size,
        tgt_vocab_size=args.vocab_size,
        num_layers=args.layers,
        d_model=args.d_model,
        d_ff=args.d_ff,
        num_heads=args.heads,
        dropout=args.dropout,
        max_len=max(512, args.seq_len + 4),
        tie_target_embedding_and_generator=True,
        tie_source_and_target_embeddings=True,
    )
    model = build_transformer(config).to(device)

    criterion = LabelSmoothingLoss(
        vocab_size=args.vocab_size,
        padding_idx=args.pad_idx,
        smoothing=args.label_smoothing,
    )
    base_optimizer = torch.optim.Adam(model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9)
    optimizer = NoamScheduler(
        optimizer=base_optimizer,
        model_size=args.d_model,
        factor=args.lr_factor,
        warmup_steps=args.warmup_steps,
    )

    print(f"Training on {device} for {args.steps} steps.")
    for step in range(1, args.steps + 1):
        src, tgt_input, tgt_output = generate_copy_batch(
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            vocab_size=args.vocab_size,
            bos_idx=args.bos_idx,
            device=device,
        )

        result = train_step(
            model=model,
            src_tokens=src,
            tgt_input_tokens=tgt_input,
            tgt_output_tokens=tgt_output,
            pad_idx=args.pad_idx,
            criterion=criterion,
            optimizer=optimizer,
            clip_grad_norm=args.grad_clip,
        )

        if step % args.log_every == 0 or step == 1:
            print(
                f"[step {step:04d}] loss={result.loss:.4f} lr={result.learning_rate:.6f} "
                f"tokens={result.tokens}"
            )

        if step % args.eval_every == 0 or step == args.steps:
            accuracy = evaluate_copy_accuracy(
                model=model,
                batch_size=min(args.batch_size, 128),
                seq_len=args.seq_len,
                vocab_size=args.vocab_size,
                bos_idx=args.bos_idx,
                pad_idx=args.pad_idx,
                device=device,
            )
            print(f"  eval copy-token-accuracy={accuracy * 100:.2f}%")

    if args.save_path is not None:
        args.save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config.__dict__,
                "args": vars(args),
            },
            args.save_path,
        )
        print(f"Saved checkpoint to {args.save_path}")


if __name__ == "__main__":
    main()
