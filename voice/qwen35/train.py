"""El ciclo de entrenamiento de la LoRA. Guarda en cada evaluación y, si Colab corta, sigue desde ahí."""

import csv
import json
import os
import shutil
import time

import torch

from . import model as qmodel
from .data import batches, encode, load_mix, read_jsonl, read_thought

EVAL_PROMPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data",
                            "eval_instrucciones.txt")
LOG_HEADER = ["iter", "train_loss", "val_loss", "val_bpb", "lr", "seconds"]


def linear_warmup_decay(steps):
    """Sube durante el primer 1/30 de los pasos y baja en línea recta hasta cero."""
    warmup = max(1, steps // 30)
    return lambda i: (i + 1) / warmup if i < warmup else max(0.0, (steps - i) / max(1, steps - warmup))


class Checkpoint:
    """La LoRA y el estado del optimizador en RUN/lora, escritos sin dejar nunca un guardado a medias."""

    def __init__(self, out):
        self.dir = os.path.join(out, "lora")
        self.state = os.path.join(self.dir, "estado.pt")

    def exists(self):
        return os.path.exists(self.state)

    def save(self, voice, step, steps, opt, sched, scaler):
        tmp, old = self.dir + ".tmp", self.dir + ".old"
        shutil.rmtree(tmp, ignore_errors=True)
        voice.model.save_pretrained(tmp)
        torch.save(dict(step=step, steps=steps, opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict()), os.path.join(tmp, "estado.pt"))
        shutil.rmtree(old, ignore_errors=True)
        if os.path.exists(self.dir):
            os.rename(self.dir, old)
        os.rename(tmp, self.dir)
        shutil.rmtree(old, ignore_errors=True)

    def load(self, voice, steps, opt, sched, scaler):
        """El paso desde el que seguir."""
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        set_peft_model_state_dict(voice.model, load_file(os.path.join(self.dir, "adapter_model.safetensors")))
        qmodel.lora_params_to_fp32(voice.model)
        st = torch.load(self.state, map_location=voice.device, weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        if st["steps"] != steps:
            print(f"ojo: el guardado era de {st['steps']} pasos y ahora son {steps}")
        return st["step"]


class Samples:
    """Respuestas a data/eval_instrucciones.txt en RUN/samples.md, para leer cómo va la voz."""

    def __init__(self, out, thought, limit, max_new_tokens):
        self.path = os.path.join(out, "samples.md")
        self.thought, self.max_new_tokens = thought, max_new_tokens
        prompts = [l.strip() for l in open(EVAL_PROMPTS, encoding="utf-8") if l.strip()]
        self.prompts = prompts[:limit] if limit else prompts

    def write(self, voice, step, loss, bpb):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(f"\n## Paso {step} · val {loss:.3f} · {bpb:.3f} bpb\n\n")
            for q in self.prompts:
                content = f"{self.thought}\n\n{q}" if self.thought else q
                f.write(f"**{q}**\n\n{voice.reply(content, self.max_new_tokens)}\n\n")


def log_row(path, row, header=False):
    with open(path, "w" if header else "a", newline="") as f:
        writer = csv.writer(f)
        if header:
            writer.writerow(LOG_HEADER)
        writer.writerow(row)


def train(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.tiny:
        a.batch, a.accum, a.eval_every, a.max_val, a.gen_tokens = 2, 1, 3, 8, 16
        a.max_steps = a.max_steps or 6
    os.makedirs(a.out, exist_ok=True)

    tok, base = qmodel.load(a.model, a.four_bit, device)
    torch.manual_seed(a.seed)  # la misma LoRA inicial en cada corrida
    voice = qmodel.Voice(qmodel.add_lora(base, a.rank, a.alpha or 2 * a.rank, a.dropout), tok, device)

    examples, pools, dropped = load_mix(tok, a.data, a.max_len, a.thought_as)
    val = [e for r in read_jsonl(a.val) if (e := encode(tok, r, a.max_len, a.thought_as))][:a.max_val] if a.val else []
    mix = sum(len(idx) * w for idx, w in pools)
    steps = a.max_steps or max(1, round(a.epochs * mix / (a.batch * a.accum)))
    print(f"train {len(examples)} ({dropped} no caben en {a.max_len} tokens) · mezcla {mix:.0f} por época"
          f" · val {len(val)} · {steps} pasos")

    params = [p for p in voice.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, linear_warmup_decay(steps))
    scaler = torch.amp.GradScaler(enabled=voice.amp)
    ckpt = Checkpoint(a.out)
    samples = Samples(a.out, read_thought(a.sample_thought) if a.sample_thought else None,
                      2 if a.tiny else 0, a.gen_tokens)
    log_path = os.path.join(a.out, "log.csv")
    nan = float("nan")

    if ckpt.exists():
        start = ckpt.load(voice, steps, opt, sched, scaler)
        print(f"sigo desde el paso {start}")
    else:
        start = 0
        loss0, bpb0 = voice.evaluate(val, a.batch) if val else (nan, nan)
        print(f"sin ajustar: val {loss0:.3f} · {bpb0:.3f} bpb")
        samples.write(voice, 0, loss0, bpb0)
        log_row(log_path, [0, "", f"{loss0:.4f}", f"{bpb0:.4f}", "", 0], header=True)

    gen = batches(a.seed, examples, pools, a.batch)
    for _ in range(start * a.accum):  # los lotes ya vistos
        next(gen)

    voice.model.train()
    t0 = last = time.time()
    skipped, vl, bpb, seen = 0, nan, nan, 0
    for it in range(start + 1, steps + 1):
        micro = [[examples[i] for i in next(gen)] for _ in range(a.accum)]
        n_all = sum(sum(e.mask) for m in micro for e in m)  # tokens con loss en todo el paso
        seen += sum(len(e.ids) for m in micro for e in m)
        total, ntok = 0.0, 0
        for m in micro:
            per_tok = voice.nll(m)
            scaler.scale(per_tok.sum() / max(n_all, 1)).backward()
            total += per_tok.sum().item()
            ntok += per_tok.numel()
        scaler.unscale_(opt)
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(params, 1.0)):
            skipped += 1  # fp16 se desbordó: el GradScaler salta el paso y baja la escala
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        train_loss = total / max(ntok, 1)

        every = 1 if a.tiny else 10
        if it % every == 0:
            note = f" · {skipped} saltados por fp16" if skipped else ""
            # Input tokens per second (padding excluded) and peak VRAM since the last print.
            vram = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
            print(f"paso {it:5d}/{steps} · loss {train_loss:.3f} · {(time.time() - last) / every:.1f} s/paso"
                  f" · {seen / (time.time() - last):.0f} tok/s · {vram:.1f} GB{note}", flush=True)
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            last, seen = time.time(), 0

        out_of_time = a.max_hours and time.time() - t0 > a.max_hours * 3600
        if it % a.eval_every == 0 or it == steps or out_of_time:
            if val:
                vl, bpb = voice.evaluate(val, a.batch)
            log_row(log_path, [it, f"{train_loss:.4f}", f"{vl:.4f}", f"{bpb:.4f}",
                               f"{sched.get_last_lr()[0]:.2e}", round(time.time() - t0)])
            if not out_of_time:
                samples.write(voice, it, vl, bpb)
            ckpt.save(voice, it, steps, opt, sched, scaler)
            print(f"== paso {it}: val {vl:.3f} · {bpb:.3f} bpb · guardado", flush=True)
        if out_of_time and it < steps:
            print(f"se acabó el tiempo (--max-hours {a.max_hours}): vuelve a correr lo mismo y sigue desde el paso {it}")
            return

    with open(os.path.join(a.out, "result.json"), "w") as f:
        json.dump(dict(model=a.model, val_loss=vl, val_bpb=bpb, steps=steps, four_bit=a.four_bit, rank=a.rank), f)
    print("terminado")
