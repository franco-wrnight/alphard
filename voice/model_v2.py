"""La voz de Alphard, versión 2: el mismo GPT con la arquitectura que usan hoy los modelos pequeños.

Cambios respecto de model.py (la línea base), tomados de modded-nanogpt y nanochat:
  - RoPE: la posición rota q y k en vez de sumarse a la entrada (no hay embedding de posición).
  - QK-norm: q y k se normalizan antes del producto punto; el softmax no se satura.
  - RMSNorm sin parámetros en vez de LayerNorm, y ninguna capa con sesgo.
  - ReLU² en el MLP en vez de GELU.
  - Embedding de entrada y cabeza de salida separadas (mismo cómputo por token).
  - Softcap de los logits: 15·tanh(logits/15) evita logits enormes.
  - Proyecciones de salida inicializadas en cero: cada bloque empieza siendo la identidad.
q, k y v son capas separadas para que Muon ortogonalice cada matriz por su cuenta.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 16384
    ctx: int = 512
    n_layer: int = 6
    n_head: int = 8
    d_model: int = 512
    softcap: float = 15.0
    rope_base: float = 10000.0


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


def rope_tables(ctx, head_dim, base):
    half = head_dim // 2
    freq = 1.0 / (base ** (torch.arange(half, dtype=torch.float32) / half))
    angle = torch.outer(torch.arange(ctx, dtype=torch.float32), freq)  # (ctx, half)
    return angle.cos(), angle.sin()


def apply_rope(x, cos, sin):
    # x: (B, cabezas, T, head_dim). Cada par (x1, x2) gira según su posición, como en la
    # codificación sinusoidal de src/attention.hpp, pero sobre q y k en vez de la entrada.
    half = x.size(-1) // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos + x2 * sin, -x1 * sin + x2 * cos], dim=-1)


class SelfAttention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        assert c.d_model % c.n_head == 0 and (c.d_model // c.n_head) % 2 == 0
        self.n_head = c.n_head
        self.q = nn.Linear(c.d_model, c.d_model, bias=False)
        self.k = nn.Linear(c.d_model, c.d_model, bias=False)
        self.v = nn.Linear(c.d_model, c.d_model, bias=False)
        self.proj = nn.Linear(c.d_model, c.d_model, bias=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        shape = (B, T, self.n_head, C // self.n_head)
        q, k, v = (layer(x).view(shape).transpose(1, 2) for layer in (self.q, self.k, self.v))
        q, k = apply_rope(norm(q), cos, sin), apply_rope(norm(k), cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.fc = nn.Linear(c.d_model, 4 * c.d_model, bias=False)
        self.proj = nn.Linear(4 * c.d_model, c.d_model, bias=False)

    def forward(self, x):
        return self.proj(F.relu(self.fc(x)).square())


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.attn = SelfAttention(c)
        self.mlp = MLP(c)

    def forward(self, x, cos, sin):
        x = x + self.attn(norm(x), cos, sin)
        return x + self.mlp(norm(x))


class GPT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.config = c
        self.tok = nn.Embedding(c.vocab_size, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        cos, sin = rope_tables(c.ctx, c.d_model // c.n_head, c.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        nn.init.normal_(self.tok.weight, 0.0, 1.0)     # la entrada se normaliza: la escala la da Adam
        nn.init.normal_(self.head.weight, 0.0, 0.001)  # empieza casi uniforme: loss ≈ ln(vocabulario)
        for block in self.blocks:
            for layer in (block.attn.q, block.attn.k, block.attn.v, block.mlp.fc):
                nn.init.normal_(layer.weight, 0.0, 1.0 / math.sqrt(layer.in_features))
            nn.init.zeros_(block.attn.proj.weight)
            nn.init.zeros_(block.mlp.proj.weight)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def matrix_params(self):
        """Las matrices internas: las optimiza Muon. El resto (embedding y cabeza) va con AdamW."""
        return [p for p in self.blocks.parameters() if p.dim() == 2]

    def forward(self, idx, targets=None):
        T = idx.shape[1]
        assert T <= self.config.ctx, f"secuencia de {T} > contexto {self.config.ctx}"
        cos, sin = self.cos[None, None, :T], self.sin[None, None, :T]
        x = norm(self.tok(idx))
        for block in self.blocks:
            x = block(x, cos, sin)
        logits = self.head(norm(x)).float()
        cap = self.config.softcap
        logits = cap * torch.tanh(logits / cap)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new, temperature=0.8, top_k=50, stop=None):
        for _ in range(max_new):
            logits, _ = self(idx[:, -self.config.ctx:])
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1, None]
                logits[logits < kth] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat([idx, nxt], dim=1)
            if stop is not None and nxt.item() == stop:
                break
        return idx
