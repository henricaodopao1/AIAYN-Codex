from __future__ import annotations

import unittest

import torch

from transformer_paper.model import TransformerConfig, build_transformer
from transformer_paper.training import make_src_mask, make_tgt_mask, subsequent_mask


class TransformerTestCase(unittest.TestCase):
    def test_forward_shape(self) -> None:
        config = TransformerConfig(
            src_vocab_size=20,
            tgt_vocab_size=20,
            num_layers=2,
            d_model=32,
            d_ff=64,
            num_heads=4,
            dropout=0.0,
            max_len=32,
            tie_source_and_target_embeddings=True,
        )
        model = build_transformer(config)
        src = torch.tensor([[3, 4, 5, 0], [6, 7, 0, 0]], dtype=torch.long)
        tgt = torch.tensor([[1, 3, 4, 5], [1, 6, 7, 0]], dtype=torch.long)

        src_mask = make_src_mask(src, pad_idx=0)
        tgt_mask = make_tgt_mask(tgt, pad_idx=0)
        logits = model(src, tgt, src_mask, tgt_mask)

        self.assertEqual(logits.shape, (2, 4, 20))

    def test_subsequent_mask_is_causal(self) -> None:
        mask = subsequent_mask(4)[0, 0]
        expected = torch.tensor(
            [
                [1, 0, 0, 0],
                [1, 1, 0, 0],
                [1, 1, 1, 0],
                [1, 1, 1, 1],
            ],
            dtype=torch.bool,
        )
        self.assertTrue(torch.equal(mask, expected))


if __name__ == "__main__":
    unittest.main()
