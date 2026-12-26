"""Escribe con la voz de Alphard.

Uso:
  python sample.py --data DATA --out RUN "Había una vez"
  python sample.py --data DATA --out RUN --temperature 1.0 --tokens 300 "<|triste|>Hoy"
"""

import argparse
import json
import os

import torch
from tokenizers import Tokenizer

import model
import model_v2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True, help="carpeta con ckpt.pt")
    p.add_argument("--tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--n", type=int, default=3, help="cuántos textos")
    p.add_argument("prompt")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file(os.path.join(a.data, "tokenizer.json"))
    meta = json.load(open(os.path.join(a.data, "meta.json")))
    ck = torch.load(os.path.join(a.out, "ckpt.pt"), map_location=device)
    arch = model_v2 if ck.get("version") == 2 else model
    gpt = arch.GPT(arch.Config(**ck["config"])).to(device)
    gpt.load_state_dict(ck["model"])
    gpt.eval()
    print(f"(versión {ck.get('version', 1)}, paso {ck['iter']}, mejor val {ck['best_val']:.3f})\n")
    for _ in range(a.n):
        idx = torch.tensor([tok.encode(a.prompt).ids], device=device)
        out = gpt.generate(idx, a.tokens, a.temperature, a.top_k, stop=meta["eot_id"])
        print(tok.decode(out[0].tolist()), "\n---")


if __name__ == "__main__":
    main()
