"""Entrena la versión 2 de la voz: model_v2.py, Muon + AdamW y calendario WSD.

Comparable con train.py (la línea base): mismos datos, mismo tamaño interno (6 capas, 512),
mismos tokens por paso y mismos pasos. Cambia la receta, no el presupuesto.

  - Muon para las matrices internas; AdamW para el embedding y la cabeza.
  - WSD: calentamiento corto, tasa constante y bajada lineal a 0 en el último 20 %.
    Las comparaciones con la línea base valen al final: a mitad de camino WSD aún no bajó.
  - torch.compile activado en GPU.
  - log.csv se abre y se cierra en cada escritura, para que Drive lo suba al momento.

Uso:
  python train_v2.py --data DATA --out RUN2 --max-hours 3.5
  python train_v2.py --data DATA --out RUN2 --tiny       # prueba rápida en CPU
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

from model_v2 import GPT, Config
from muon import Muon

PROMPTS = ["La historia de", "Había una vez", "El fútbol es", "Hoy me siento", "La música"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="carpeta de prepare_data.py")
    p.add_argument("--out", required=True)
    p.add_argument("--n-layer", type=int, default=6)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--ctx", type=int, default=512)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--matrix-lr", type=float, default=0.02, help="Muon")
    p.add_argument("--embed-lr", type=float, default=0.2, help="AdamW, embedding de entrada")
    p.add_argument("--head-lr", type=float, default=0.004, help="AdamW, cabeza de salida")
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--warmdown", type=float, default=0.2, help="fracción final con bajada lineal a 0")
    p.add_argument("--max-iters", type=int, default=None, help="por defecto 10000, igual que la línea base")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=40)
    p.add_argument("--max-hours", type=float, default=0, help="0 = sin límite")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--tiny", action="store_true", help="prueba: modelo diminuto, pocos pasos, CPU")
    a = p.parse_args()
    if a.tiny:
        a.n_layer, a.n_head, a.d_model, a.ctx = 2, 4, 64, 64
        a.batch, a.accum, a.warmup, a.eval_every, a.eval_batches = 8, 1, 10, 20, 4
    if a.max_iters is None:
        a.max_iters = 60 if a.tiny else 10000

    os.makedirs(a.out, exist_ok=True)
    meta_path = os.path.join(a.data, "meta.json")
    if not os.path.exists(meta_path):
        raise SystemExit(f"No encuentro {meta_path}: el paso 1 (prepare_data.py) no terminó. Córrelo de nuevo.")
    meta = json.load(open(meta_path))
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(a.data, "tokenizer.json"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("GPU:", torch.cuda.get_device_name(0), "·", dtype)
    else:
        dtype = torch.float32
        print("CPU (solo sirve para probar)")
    autocast = torch.autocast(device, dtype=dtype) if device == "cuda" else nullcontext()

    data = {s: np.memmap(os.path.join(a.data, f"{s}.bin"), dtype=np.uint16, mode="r") for s in ("train", "val")}
    print(f"tokens: train {len(data['train']) / 1e6:.1f} M · val {len(data['val']) / 1e6:.2f} M")

    def batch(split, gen=None):
        d = data[split]
        ix = torch.randint(len(d) - a.ctx - 1, (a.batch,), generator=gen)
        x = torch.stack([torch.from_numpy(d[i:i + a.ctx].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(d[i + 1:i + 1 + a.ctx].astype(np.int64)) for i in ix])
        if device == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x, y

    config = Config(vocab_size=meta["vocab_size"], ctx=a.ctx, n_layer=a.n_layer, n_head=a.n_head, d_model=a.d_model)
    model = GPT(config).to(device)
    n_matrix = sum(p.numel() for p in model.matrix_params())
    print(f"parámetros: {model.num_params() / 1e6:.1f} M ({n_matrix / 1e6:.1f} M en matrices internas)")

    # Las tasas de AdamW se ajustan al ancho como en nanochat: ∝ 1/√(d_model/768).
    adam_scale = (a.d_model / 768) ** -0.5
    adam = torch.optim.AdamW(
        [dict(params=[model.tok.weight], lr=a.embed_lr * adam_scale),
         dict(params=[model.head.weight], lr=a.head_lr * adam_scale)],
        betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0, fused=device == "cuda")
    muon = Muon(model.matrix_params(), lr=a.matrix_lr, momentum=0.95)
    optimizers = (adam, muon)
    for opt in optimizers:
        for g in opt.param_groups:
            g["base_lr"] = g["lr"]
    scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)

    ckpt_path = os.path.join(a.out, "ckpt.pt")
    it, best_val = 0, float("inf")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        if ck.get("version") != 2 or ck["config"] != config.__dict__:
            raise SystemExit(f"{ckpt_path} es de otra versión o configuración. Usa otro --out.")
        model.load_state_dict(ck["model"])
        adam.load_state_dict(ck["adam"])
        muon.load_state_dict(ck["muon"])
        scaler.load_state_dict(ck["scaler"])
        it, best_val = ck["iter"], ck["best_val"]
        print(f"reanudo desde el paso {it} (mejor val {best_val:.3f})")
    run = model if a.no_compile or device != "cuda" else torch.compile(model)

    def lr_factor(i):  # WSD: calentamiento, constante, bajada lineal a 0
        if i < a.warmup:
            return (i + 1) / a.warmup
        decay_start = a.max_iters * (1 - a.warmdown)
        if i < decay_start:
            return 1.0
        return max(0.0, (a.max_iters - i) / (a.max_iters - decay_start))

    def muon_momentum(i):  # de 0,85 a 0,95 en los primeros 300 pasos, como nanochat
        return 0.85 + 0.10 * min(1.0, i / 300)

    @torch.no_grad()
    def evaluate():
        model.eval()
        out = {}
        for split in ("train", "val"):
            gen = torch.Generator().manual_seed(1234)  # siempre las mismas ventanas: curvas comparables
            losses = []
            for _ in range(a.eval_batches):
                x, y = batch(split, gen)
                with autocast:
                    losses.append(run(x, y)[1].item())
            out[split] = sum(losses) / len(losses)
        model.train()
        return out

    @torch.no_grad()
    def samples():
        model.eval()
        texts = []
        for prompt in PROMPTS:
            idx = torch.tensor([tok.encode(prompt).ids], device=device)
            with autocast:
                gen = model.generate(idx, 80, temperature=0.8, top_k=50, stop=meta["eot_id"])
            texts.append(tok.decode(gen[0].tolist()).replace("\n", " "))
        model.train()
        return texts

    def save():
        ck = dict(version=2, model=model.state_dict(), adam=adam.state_dict(), muon=muon.state_dict(),
                  scaler=scaler.state_dict(), iter=it, best_val=best_val, config=config.__dict__)
        torch.save(ck, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    log_path = os.path.join(a.out, "log.csv")

    def log_row(row):
        new = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as f:  # cerrar en cada fila: Drive lo sube al momento
            w = csv.writer(f)
            if new:
                w.writerow(["iter", "train_loss", "val_loss", "lr_factor", "tokens_per_s"])
            w.writerow(row)

    t_start = t_last = time.time()
    last_tps = 0.0
    tokens_per_iter = a.batch * a.ctx * a.accum
    print(f"{tokens_per_iter} tokens por paso · {a.max_iters} pasos · ~{tokens_per_iter * a.max_iters / 1e6:.0f} M tokens")
    x, y = batch("train")
    while it < a.max_iters:
        factor = lr_factor(it)
        for opt in optimizers:
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * factor
        for g in muon.param_groups:
            g["momentum"] = muon_momentum(it)

        for _ in range(a.accum):
            with autocast:
                loss = run(x, y)[1] / a.accum
            x, y = batch("train")
            scaler.scale(loss).backward()
        for opt in optimizers:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in optimizers:
            scaler.step(opt)
        scaler.update()
        model.zero_grad(set_to_none=True)
        it += 1

        if it % 10 == 0:
            last_tps = 10 * tokens_per_iter / (time.time() - t_last)
            t_last = time.time()
            print(f"paso {it:6d} · loss {loss.item() * a.accum:.3f} · {last_tps:,.0f} tok/s")

        out_of_time = a.max_hours and time.time() - t_start > a.max_hours * 3600
        if it % a.eval_every == 0 or it == a.max_iters or out_of_time:
            losses = evaluate()
            best_val = min(best_val, losses["val"])
            log_row([it, f"{losses['train']:.4f}", f"{losses['val']:.4f}", f"{factor:.3f}", f"{last_tps:.0f}"])
            with open(os.path.join(a.out, "samples.md"), "a", encoding="utf-8") as f:
                f.write(f"\n## Paso {it} · val {losses['val']:.3f}\n\n")
                for text in samples():
                    f.write(f"- {text}\n")
            save()
            print(f"== paso {it}: train {losses['train']:.3f} · val {losses['val']:.3f} · guardado")
            t_last = time.time()
            if out_of_time:
                print(f"se acabaron las {a.max_hours} h: vuelve a correr la celda para seguir")
                break


if __name__ == "__main__":
    main()
