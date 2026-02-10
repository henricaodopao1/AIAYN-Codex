from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor, nn


def _clone_module(module: nn.Module, count: int) -> nn.ModuleList:
    return nn.ModuleList([copy.deepcopy(module) for _ in range(count)])


class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            if mask.dtype != torch.bool:
                mask = mask.to(dtype=torch.bool)
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

        attention = torch.softmax(scores, dim=-1)
        attention = self.dropout(attention)
        return torch.matmul(attention, value), attention


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads.")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attention = ScaledDotProductAttention(dropout=dropout)
        self.last_attention: Tensor | None = None

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        batch_size = query.size(0)

        query = self.q_proj(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        key = self.k_proj(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        value = self.v_proj(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        if mask is not None and mask.dim() == 3:
            mask = mask.unsqueeze(1)

        x, self.last_attention = self.attention(query, key, value, mask=mask)
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.out_proj(x)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.w_2(self.dropout(torch.relu(self.w_1(x))))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        if x.size(1) > self.pe.size(1):
            raise ValueError(f"Sequence length {x.size(1)} exceeds max_len {self.pe.size(1)}.")
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.scale = math.sqrt(d_model)

    def forward(self, x: Tensor) -> Tensor:
        return self.embedding(x) * self.scale


class ResidualConnection(nn.Module):
    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, sublayer: Callable[[Tensor], Tensor]) -> Tensor:
        return self.norm(x + self.dropout(sublayer(x)))


class EncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        self_attention: MultiHeadAttention,
        feed_forward: PositionwiseFeedForward,
        dropout: float,
    ) -> None:
        super().__init__()
        self.self_attention = self_attention
        self.feed_forward = feed_forward
        self.sublayer = _clone_module(ResidualConnection(d_model, dropout), 2)

    def forward(self, x: Tensor, src_mask: Tensor | None) -> Tensor:
        x = self.sublayer[0](x, lambda input_x: self.self_attention(input_x, input_x, input_x, src_mask))
        return self.sublayer[1](x, self.feed_forward)


class DecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        self_attention: MultiHeadAttention,
        src_attention: MultiHeadAttention,
        feed_forward: PositionwiseFeedForward,
        dropout: float,
    ) -> None:
        super().__init__()
        self.self_attention = self_attention
        self.src_attention = src_attention
        self.feed_forward = feed_forward
        self.sublayer = _clone_module(ResidualConnection(d_model, dropout), 3)

    def forward(
        self,
        x: Tensor,
        memory: Tensor,
        src_mask: Tensor | None,
        tgt_mask: Tensor | None,
    ) -> Tensor:
        x = self.sublayer[0](x, lambda input_x: self.self_attention(input_x, input_x, input_x, tgt_mask))
        x = self.sublayer[1](x, lambda input_x: self.src_attention(input_x, memory, memory, src_mask))
        return self.sublayer[2](x, self.feed_forward)


class Encoder(nn.Module):
    def __init__(self, layer: EncoderLayer, num_layers: int) -> None:
        super().__init__()
        self.layers = _clone_module(layer, num_layers)

    def forward(self, x: Tensor, src_mask: Tensor | None) -> Tensor:
        for layer in self.layers:
            x = layer(x, src_mask)
        return x


class Decoder(nn.Module):
    def __init__(self, layer: DecoderLayer, num_layers: int) -> None:
        super().__init__()
        self.layers = _clone_module(layer, num_layers)

    def forward(self, x: Tensor, memory: Tensor, src_mask: Tensor | None, tgt_mask: Tensor | None) -> Tensor:
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return x


class Generator(nn.Module):
    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


class Transformer(nn.Module):
    def __init__(
        self,
        encoder: Encoder,
        decoder: Decoder,
        src_embed: nn.Module,
        tgt_embed: nn.Module,
        generator: Generator,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator

    def encode(self, src_tokens: Tensor, src_mask: Tensor | None) -> Tensor:
        return self.encoder(self.src_embed(src_tokens), src_mask)

    def decode(self, memory: Tensor, src_mask: Tensor | None, tgt_tokens: Tensor, tgt_mask: Tensor | None) -> Tensor:
        return self.decoder(self.tgt_embed(tgt_tokens), memory, src_mask, tgt_mask)

    def forward(self, src_tokens: Tensor, tgt_tokens: Tensor, src_mask: Tensor | None, tgt_mask: Tensor | None) -> Tensor:
        decoded = self.decode(self.encode(src_tokens, src_mask), src_mask, tgt_tokens, tgt_mask)
        return self.generator(decoded)


@dataclass
class TransformerConfig:
    src_vocab_size: int
    tgt_vocab_size: int
    num_layers: int = 6
    d_model: int = 512
    d_ff: int = 2048
    num_heads: int = 8
    dropout: float = 0.1
    max_len: int = 5000
    tie_target_embedding_and_generator: bool = True
    tie_source_and_target_embeddings: bool = False


def build_transformer(config: TransformerConfig) -> Transformer:
    self_attention = MultiHeadAttention(config.d_model, config.num_heads, dropout=config.dropout)
    src_attention = MultiHeadAttention(config.d_model, config.num_heads, dropout=config.dropout)
    feed_forward = PositionwiseFeedForward(config.d_model, config.d_ff, dropout=config.dropout)
    positional_encoding = PositionalEncoding(config.d_model, dropout=config.dropout, max_len=config.max_len)

    encoder_layer = EncoderLayer(
        d_model=config.d_model,
        self_attention=self_attention,
        feed_forward=feed_forward,
        dropout=config.dropout,
    )
    decoder_layer = DecoderLayer(
        d_model=config.d_model,
        self_attention=copy.deepcopy(self_attention),
        src_attention=src_attention,
        feed_forward=copy.deepcopy(feed_forward),
        dropout=config.dropout,
    )

    src_embed = nn.Sequential(
        TokenEmbedding(config.src_vocab_size, config.d_model),
        copy.deepcopy(positional_encoding),
    )
    tgt_embed = nn.Sequential(
        TokenEmbedding(config.tgt_vocab_size, config.d_model),
        copy.deepcopy(positional_encoding),
    )

    model = Transformer(
        encoder=Encoder(encoder_layer, config.num_layers),
        decoder=Decoder(decoder_layer, config.num_layers),
        src_embed=src_embed,
        tgt_embed=tgt_embed,
        generator=Generator(config.d_model, config.tgt_vocab_size),
    )

    for parameter in model.parameters():
        if parameter.dim() > 1:
            nn.init.xavier_uniform_(parameter)

    if config.tie_source_and_target_embeddings:
        if config.src_vocab_size != config.tgt_vocab_size:
            raise ValueError("Cannot tie source and target embeddings with different vocabulary sizes.")
        shared_weight = model.src_embed[0].embedding.weight
        model.tgt_embed[0].embedding.weight = shared_weight
        if config.tie_target_embedding_and_generator:
            model.generator.proj.weight = shared_weight
    elif config.tie_target_embedding_and_generator:
        model.generator.proj.weight = model.tgt_embed[0].embedding.weight

    return model
