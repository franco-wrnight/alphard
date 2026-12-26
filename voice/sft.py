"""Ajuste de instrucciones (SFT) de la voz de Alphard, desde un checkpoint de train_v2.py.

Misma receta de optimización que el preentrenamiento (Muon + AdamW), con la tasa reducida
(--lr-frac) y bajada lineal a 0. La loss cuenta solo en las respuestas (máscara de prepare_sft.py).

Mide además los bits por byte (bpb) de las respuestas de validación: la loss por token no se puede
comparar entre modelos con tokenizadores distintos, los bits por byte de UTF-8 sí. lora_baseline.py
reporta lo mismo para Qwen.

Uso:
  python sft.py --data DATA --sft SFT --base RUN2 --out RUN2_SFT
  python sft.py --data /tmp/voz --sft /tmp/sft --base /tmp/run --out /tmp/run-sft --tiny
"""

import argparse
import csv
import json
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from chat_voice import reply
from model_v2 import GPT, Config
from muon import Muon

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_PROMPTS = os.path.join(HERE, "..", "data", "eval_instrucciones.txt")


def load_split(sft, name):
    return dict(tokens=np.fromfile(os.path.join(sft, f"{name}.bin"), np.uint16),
                mask=np.fromfile(os.path.join(sft, f"{name}.mask"), np.uint8),
                starts=np.fromfile(os.path.join(sft, f"{name}.idx"), np.int64))


def byte_lengths(tok):
    """Bytes UTF-8 de cada token. En el BPE byte-level cada carácter del token es un byte."""
    special = set(tok.get_vocab(with_added_tokens=True)) - set(tok.get_vocab(with_added_tokens=False))
    out = np.zeros(tok.get_vocab_size(), np.int64)
    for piece, i in tok.get_vocab(with_added_tokens=True).items():
        out[i] = 0 if piece in special else len(piece)
    return torch.from_numpy(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="carpeta de prepare_data.py (tokenizer.json)")
    p.add_argument("--sft", required=True, help="carpeta de prepare_sft.py")
    p.add_argument("--base", required=True, help="carpeta con el ckpt.pt de train_v2.py")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr-frac", type=float, default=0.1, help="fracción de las tasas del preentrenamiento")
    p.add_argument("--matrix-lr", type=float, default=0.02)
    p.add_argument("--embed-lr", type=float, default=0.2)
    p.add_argument("--head-lr", type=float, default=0.004)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--tiny", action="store_true", help="prueba: 30 pasos en CPU")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        dtype = torch.float32
    autocast = torch.autocast(device, dtype=dtype) if device == "cuda" else nullcontext()

    base = torch.load(os.path.join(a.base, "ckpt.pt"), map_location=device)
    if base.get("version") != 2:
        raise SystemExit("sft.py necesita un checkpoint de train_v2.py (versión 2)")
    config = Config(**base["config"])
    model = GPT(config).to(device)
    model.load_state_dict(base["model"])
    ctx = config.ctx
    print(f"base: paso {base['iter']}, val {base['best_val']:.3f}, contexto {ctx}")

    tok = Tokenizer.from_file(os.path.join(a.data, "tokenizer.json"))
    nbytes = byte_lengths(tok).to(device)
    data = {s: load_split(a.sft, s) for s in ("train", "val")}
    loss_tokens = int(data["train"]["mask"].sum())
    steps = 30 if a.tiny else max(1, int(a.epochs * len(data["train"]["tokens"]) / (a.batch * ctx)))
    if a.tiny:
        a.batch, a.eval_every, a.warmup = 4, 15, 5
    print(f"train: {len(data['train']['starts'])} conversaciones, {loss_tokens / 1e6:.1f} M tokens con loss · {steps} pasos")

    def window(d, start):
        """ctx+1 tokens desde el inicio de una conversación; lo que sobra es la siguiente o relleno."""
        t = d["tokens"][start:start + ctx + 1].astype(np.int64)
        m = d["mask"][start:start + ctx + 1].astype(np.int64)
        if len(t) < ctx + 1:
            pad = ctx + 1 - len(t)
            t, m = np.pad(t, (0, pad)), np.pad(m, (0, pad))
        return t, m

    def batch(split, starts):
        d = data[split]
        rows = [window(d, s) for s in starts]
        t = torch.from_numpy(np.stack([r[0] for r in rows]))
        m = torch.from_numpy(np.stack([r[1] for r in rows]))
        x, y, w = t[:, :-1], t[:, 1:], m[:, 1:]
        return x.to(device), y.to(device), w.to(device)

    def masked_loss(logits, y, w):
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
        w = w.reshape(-1).float()
        return (nll * w).sum() / w.sum().clamp(min=1), nll, w

    adam_scale = (config.d_model / 768) ** -0.5
    adam = torch.optim.AdamW(
        [dict(params=[model.tok.weight], lr=a.embed_lr * a.lr_frac * adam_scale),
         dict(params=[model.head.weight], lr=a.head_lr * a.lr_frac * adam_scale)],
        betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0)
    muon = Muon(model.matrix_params(), lr=a.matrix_lr * a.lr_frac, momentum=0.95)
    optimizers = (adam, muon)
    for opt in optimizers:
        for g in opt.param_groups:
            g["base_lr"] = g["lr"]
    scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)
    run = model if a.no_compile or device != "cuda" else torch.compile(model)

    def lr_factor(i):
        return (i + 1) / a.warmup if i < a.warmup else max(0.0, (steps - i) / (steps - a.warmup))

    @torch.no_grad()
    def evaluate():
        """Loss por token de respuesta y bits por byte, sobre todas las conversaciones de validación."""
        model.eval()
        d, total_nll, total_tok, total_bytes = data["val"], 0.0, 0, 0
        starts = d["starts"]
        for i in range(0, len(starts), a.batch):
            # Cada conversación sola: se corta en el inicio de la siguiente.
            x, y, w = batch("val", starts[i:i + a.batch])
            ends = list(starts[i + 1:i + a.batch + 1]) + [len(d["tokens"])] * a.batch
            for r, s in enumerate(starts[i:i + a.batch]):
                w[r, max(0, ends[r] - s - 1):] = 0
            with autocast:
                logits, _ = run(x)
            _, nll, wf = masked_loss(logits, y, w)
            total_nll += (nll * wf).sum().item()
            total_tok += wf.sum().item()
            total_bytes += (nbytes[y.reshape(-1)] * wf.long()).sum().item()
        model.train()
        return total_nll / max(total_tok, 1), total_nll / math.log(2) / max(total_bytes, 1)

    def samples(step, val_loss, bpb):
        prompts = [l.strip() for l in open(EVAL_PROMPTS, encoding="utf-8") if l.strip()]
        model.eval()
        with open(os.path.join(a.out, "samples.md"), "a", encoding="utf-8") as f:
            f.write(f"\n## Paso {step} · val {val_loss:.3f} · {bpb:.3f} bpb\n\n")
            for q in prompts[:4] if a.tiny else prompts:
                with autocast:
                    ans = reply(model, tok, [(q, None)], max_new=40 if a.tiny else 200, device=device)
                f.write(f"**{q}**\n\n{ans}\n\n")
        model.train()

    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, "log.csv")
    new_log = not os.path.exists(log_path)
    with open(log_path, "a", newline="") as f:
        if new_log:
            csv.writer(f).writerow(["iter", "train_loss", "val_loss", "val_bpb", "lr_factor"])

    def save(it, best):
        ck = dict(version=2, sft=True, model=model.state_dict(), iter=it, best_val=best,
                  config=config.__dict__, base_iter=base["iter"])
        torch.save(ck, os.path.join(a.out, "ckpt.pt.tmp"))
        os.replace(os.path.join(a.out, "ckpt.pt.tmp"), os.path.join(a.out, "ckpt.pt"))

    val_loss, bpb = evaluate()
    print(f"antes del ajuste: val {val_loss:.3f} · {bpb:.3f} bpb")
    samples(0, val_loss, bpb)
    best, t0 = float("inf"), time.time()
    rng = np.random.default_rng(1)
    starts = data["train"]["starts"]
    for it in range(1, steps + 1):
        factor = lr_factor(it - 1)
        for opt in optimizers:
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * factor
        x, y, w = batch("train", rng.choice(starts, a.batch))
        with autocast:
            logits, _ = run(x)
            loss, _, _ = masked_loss(logits, y, w)
        scaler.scale(loss).backward()
        for opt in optimizers:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in optimizers:
            scaler.step(opt)
        scaler.update()
        model.zero_grad(set_to_none=True)
        if it % 10 == 0:
            print(f"paso {it:5d}/{steps} · loss {loss.item():.3f} · {time.time() - t0:.0f} s")
        if it % a.eval_every == 0 or it == steps:
            val_loss, bpb = evaluate()
            best = min(best, val_loss)
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([it, f"{loss.item():.4f}", f"{val_loss:.4f}", f"{bpb:.4f}", f"{factor:.3f}"])
            samples(it, val_loss, bpb)
            save(it, best)
            print(f"== paso {it}: val {val_loss:.3f} · {bpb:.3f} bpb · guardado")
    json.dump(dict(val_loss=val_loss, val_bpb=bpb, steps=steps, base=a.base), open(os.path.join(a.out, "result.json"), "w"))


if __name__ == "__main__":
    main()
