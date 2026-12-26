"""El rival: un modelo abierto preentrenado (Qwen3-0.6B-Base) ajustado con LoRA sobre los mismos datos.

Mismas conversaciones (train.jsonl de prepare_sft.py), misma validación (solo las de val.jsonl que
también caben en el contexto de la voz: val.kept.json) y la misma medida: bits por byte de las
respuestas. Así se compara un GPT de ~36 M entrenado desde cero con uno de 600 M entrenado por otros.

Formato ChatML, el que Qwen ya conoce:
  <|im_start|>user\\npregunta<|im_end|>\\n<|im_start|>assistant\\nrespuesta<|im_end|>\\n
La loss cuenta en la respuesta y en su <|im_end|>, igual que en sft.py.

Uso:
  python lora_baseline.py --sft SFT --out QWEN_LORA
  python lora_baseline.py --sft /tmp/sft --out /tmp/qwen --model trl-internal-testing/tiny-Qwen3ForCausalLM --tiny
"""

import argparse
import csv
import json
import math
import os
import random
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_PROMPTS = os.path.join(HERE, "..", "data", "eval_instrucciones.txt")


def encode(tok, messages, max_len):
    """Ids y máscara de loss, en ChatML. None si no cabe."""
    ids, mask = [], []
    for m in messages:
        head = tok.encode(f"<|im_start|>{m['role']}\n", add_special_tokens=False)
        body = tok.encode(m["content"], add_special_tokens=False)
        end = tok.encode("<|im_end|>", add_special_tokens=False)
        nl = tok.encode("\n", add_special_tokens=False)
        ids += head + body + end + nl
        learn = m["role"] == "assistant"
        mask += [0] * len(head) + [int(learn)] * (len(body) + len(end)) + [0] * len(nl)
    if len(ids) > max_len:
        return None
    return ids, mask


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sft", required=True, help="carpeta de prepare_sft.py")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--tiny", action="store_true", help="prueba: 20 pasos en CPU")
    a = p.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # La T4 no tiene bf16: pesos en fp32 y cálculo en fp16 con GradScaler.
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16 if use_bf16 else torch.float32)
    model.to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lora = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train = [e for c in read_jsonl(os.path.join(a.sft, "train.jsonl")) if (e := encode(tok, c["messages"], a.max_len))]
    val_rows = read_jsonl(os.path.join(a.sft, "val.jsonl"))
    kept_path = os.path.join(a.sft, "val.kept.json")
    if os.path.exists(kept_path):
        val_rows = [val_rows[i] for i in json.load(open(kept_path))]
    val = [(e, c) for c in val_rows if (e := encode(tok, c["messages"], a.max_len))]
    if a.tiny:
        a.batch, a.accum, a.eval_every = 2, 1, 10
    steps = 20 if a.tiny else max(1, int(a.epochs * len(train) / (a.batch * a.accum)))
    print(f"train {len(train)} · val {len(val)} conversaciones · {steps} pasos")

    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def collate(rows):
        n = max(len(ids) for ids, _ in rows)
        x = torch.full((len(rows), n), pad)
        w = torch.zeros((len(rows), n))
        att = torch.zeros((len(rows), n), dtype=torch.long)
        for r, (ids, mask) in enumerate(rows):
            x[r, :len(ids)] = torch.tensor(ids)
            w[r, :len(ids)] = torch.tensor(mask, dtype=torch.float)
            att[r, :len(ids)] = 1
        return x.to(device), w.to(device), att.to(device)

    def nll(x, w, att):
        with torch.autocast(device, dtype=amp_dtype, enabled=device == "cuda"):
            logits = model(input_ids=x, attention_mask=att).logits.float()
        per_tok = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="none")
        return per_tok, w[:, 1:].reshape(-1)

    @torch.no_grad()
    def evaluate():
        model.eval()
        total, ntok, nbytes = 0.0, 0.0, 0
        for i in range(0, len(val), a.batch):
            chunk = val[i:i + a.batch]
            per_tok, w = nll(*collate([e for e, _ in chunk]))
            total += (per_tok * w).sum().item()
            ntok += w.sum().item()
            nbytes += sum(len(m["content"].encode()) for _, c in chunk for m in c["messages"] if m["role"] == "assistant")
        model.train()
        return total / max(ntok, 1), total / math.log(2) / max(nbytes, 1)

    @torch.no_grad()
    def samples(step, loss, bpb):
        prompts = [l.strip() for l in open(EVAL_PROMPTS, encoding="utf-8") if l.strip()]
        model.eval()
        end_id = tok.convert_tokens_to_ids("<|im_end|>")
        with open(os.path.join(a.out, "samples.md"), "a", encoding="utf-8") as f:
            f.write(f"\n## Paso {step} · val {loss:.3f} · {bpb:.3f} bpb\n\n")
            for q in prompts[:2] if a.tiny else prompts:
                ids = tok.encode(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n", return_tensors="pt").to(device)
                with torch.autocast(device, dtype=amp_dtype, enabled=device == "cuda"):
                    out = model.generate(ids, max_new_tokens=20 if a.tiny else 200, do_sample=True, temperature=0.7,
                                         top_k=40, eos_token_id=end_id, pad_token_id=pad)
                f.write(f"**{q}**\n\n{tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()}\n\n")
        model.train()

    os.makedirs(a.out, exist_ok=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler(enabled=device == "cuda" and not use_bf16)
    warmup = max(1, steps // 30)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: (i + 1) / warmup if i < warmup else max(0.0, (steps - i) / (steps - warmup)))

    loss0, bpb0 = evaluate()
    print(f"sin ajustar: val {loss0:.3f} · {bpb0:.3f} bpb")
    samples(0, loss0, bpb0)
    with open(os.path.join(a.out, "log.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["iter", "train_loss", "val_loss", "val_bpb"], [0, "", f"{loss0:.4f}", f"{bpb0:.4f}"]])

    rng, t0 = random.Random(1), time.time()
    for it in range(1, steps + 1):
        for _ in range(a.accum):
            per_tok, w = nll(*collate(rng.sample(train, a.batch)))
            loss = (per_tok * w).sum() / w.sum().clamp(min=1)
            scaler.scale(loss / a.accum).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if it % 10 == 0:
            print(f"paso {it:5d}/{steps} · loss {loss.item():.3f} · {time.time() - t0:.0f} s")
        if it % a.eval_every == 0 or it == steps:
            vl, bpb = evaluate()
            with open(os.path.join(a.out, "log.csv"), "a", newline="") as f:
                csv.writer(f).writerow([it, f"{loss.item():.4f}", f"{vl:.4f}", f"{bpb:.4f}"])
            samples(it, vl, bpb)
            model.save_pretrained(os.path.join(a.out, "lora"))
            print(f"== paso {it}: val {vl:.3f} · {bpb:.3f} bpb · guardado")
    json.dump(dict(model=a.model, before_bpb=bpb0, val_loss=vl, val_bpb=bpb, steps=steps),
              open(os.path.join(a.out, "result.json"), "w"))


if __name__ == "__main__":
    main()
