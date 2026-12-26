"""Muon: momentum y después ortogonalización del paso con Newton-Schulz.

Para cada matriz W, el gradiente con momentum G se reemplaza por la matriz ortogonal más
cercana (U·Vᵀ de su SVD, aproximada con 5 iteraciones de Newton-Schulz). Así el paso mueve
todas las direcciones de W por igual, en vez de dejar que unas pocas dominen.
Solo sirve para matrices 2D internas; embeddings y cabeza se optimizan con AdamW.
Basado en modded-nanogpt (Keller Jordan) y nanochat (Karpathy).
"""

import torch


def orthogonalize(G, steps=5, eps=1e-7):
    # Coeficientes del polinomio quíntico de modded-nanogpt: llevan los valores singulares cerca de 1.
    a, b, c = 3.4445, -4.7750, 2.0315
    dtype = torch.bfloat16 if G.is_cuda and torch.cuda.is_bf16_supported() else torch.float32
    X = G.to(dtype)
    X = X / (X.norm() + eps)
    tall = X.size(0) > X.size(1)
    if tall:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tall else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, steps=steps))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                buf = self.state[p].setdefault("momentum", torch.zeros_like(g))
                buf.lerp_(g, 1 - group["momentum"])
                g = g.lerp(buf, group["momentum"]) if group["nesterov"] else buf
                update = orthogonalize(g, group["steps"])
                # Matrices más altas que anchas reciben un paso algo mayor (como en modded-nanogpt).
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.add_(update.to(p.dtype), alpha=-group["lr"] * scale)
