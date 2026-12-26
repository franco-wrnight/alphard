"""Conversar con la voz de Alphard después del ajuste de instrucciones (sft.py).

Una conversación es <|tú|>pregunta<|él|>respuesta… : el modelo escribe hasta <|tú|> o <|endoftext|>.

Uso:
  python chat_voice.py --data DATA --out SFT_RUN
"""

import argparse
import json
import os

import torch
from tokenizers import Tokenizer

import model_v2


def special_ids(tok):
    return tok.token_to_id("<|tú|>"), tok.token_to_id("<|él|>"), tok.token_to_id("<|endoftext|>")


def prompt_ids(tok, history):
    """history: [(pregunta, respuesta), …, (pregunta, None)] -> ids que terminan en <|él|>."""
    user, bot, _ = special_ids(tok)
    ids = []
    for question, answer in history:
        ids += [user] + tok.encode(question).ids + [bot]
        if answer is not None:
            ids += tok.encode(answer).ids
    return ids


@torch.no_grad()
def reply(gpt, tok, history, max_new=200, temperature=0.7, top_k=40, device="cpu"):
    user, _, eot = special_ids(tok)
    ids = prompt_ids(tok, history)[-gpt.config.ctx:]
    idx = torch.tensor([ids], device=device)
    out = []
    for _ in range(max_new):
        logits, _ = gpt(idx[:, -gpt.config.ctx:])
        logits = logits[:, -1, :] / max(temperature, 1e-5)
        if top_k:
            kth = torch.topk(logits, top_k).values[:, -1, None]
            logits[logits < kth] = -float("inf")
        nxt = torch.multinomial(torch.softmax(logits, -1), 1)
        if nxt.item() in (user, eot):
            break
        out.append(nxt.item())
        idx = torch.cat([idx, nxt], dim=1)
    # Se decodifica sin tokens especiales: el decodificador byte-level rompe los que llevan tilde.
    return tok.decode(out).strip()


def load(data, out, device):
    tok = Tokenizer.from_file(os.path.join(data, "tokenizer.json"))
    ck = torch.load(os.path.join(out, "ckpt.pt"), map_location=device)
    gpt = model_v2.GPT(model_v2.Config(**ck["config"])).to(device)
    gpt.load_state_dict(ck["model"])
    return gpt.eval(), tok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="carpeta de prepare_data.py (tokenizer.json)")
    p.add_argument("--out", required=True, help="carpeta de sft.py (ckpt.pt)")
    p.add_argument("--temperature", type=float, default=0.7)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpt, tok = load(a.data, a.out, device)
    history = []
    print("Escribe y presiona Enter. /nuevo empieza otra conversación, /salir termina.")
    while True:
        try:
            question = input("tú> ").strip()
        except EOFError:
            break
        if question == "/salir":
            break
        if question == "/nuevo":
            history = []
            continue
        history.append((question, None))
        answer = reply(gpt, tok, history, temperature=a.temperature, device=device)
        history[-1] = (question, answer)
        print("alphard>", answer)


if __name__ == "__main__":
    main()
