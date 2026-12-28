"""La voz de Alphard: Qwen3.5-4B heretic (sin rechazos) con una LoRA, entrenada en una T4 y exportada a GGUF.

El Mind de C++ piensa (ánimo, tono, atención, asociaciones, sorpresa) y Qwen escribe la respuesta.
Ver docs/diseno/2026-12-26-alphard-piensa-qwen-habla.md; el código está en qwen35/.

Por defecto la LoRA es de 16 bits (pesos en fp16, ~8,5 GB, caben en los 16 GB de la T4): Unsloth no
recomienda QLoRA en Qwen3.5 porque la cuantización a 4 bits lo cambia más que a otros modelos.
--4bit usa QLoRA (nf4 de bitsandbytes) si falta memoria.

Uso:
  python lora_qwen35.py entrenar --data SFT/train.jsonl:0.3 sinteticos.jsonl:1 ejemplos.jsonl:5 \\
      --val SFT/val.jsonl --out RUN --max-hours 3.5
  python lora_qwen35.py exportar --out RUN --llama-cpp LLAMA_CPP            # LoRA en GGUF (--lora)
  python lora_qwen35.py exportar --out RUN --llama-cpp LLAMA_CPP --fusion   # modelo entero, Q4_K_M
Prueba en CPU, sin descargar el 4B:
  python lora_qwen35.py entrenar --model tiny-random/qwen3.5 --data /tmp/sft/train.jsonl \\
      --val /tmp/sft/val.jsonl --out /tmp/q35 --tiny
"""

import argparse

from qwen35.model import MODEL


def train_args(t):
    t.add_argument("--model", default=MODEL)
    t.add_argument("--data", nargs="+", required=True,
                   help="ruta.jsonl[:peso] …; peso 3 = cada conversación 3 veces por época")
    t.add_argument("--val", help="JSONL de validación: loss y bits por byte de las respuestas")
    t.add_argument("--out", required=True)
    t.add_argument("--max-len", type=int, default=1024, help="las conversaciones más largas se descartan")
    t.add_argument("--epochs", type=float, default=1.0)
    t.add_argument("--max-steps", type=int, default=0, help="0: según --epochs")
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--accum", type=int, default=4)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--alpha", type=int, default=0, help="0: el doble del rango")
    t.add_argument("--dropout", type=float, default=0.0)
    t.add_argument("--4bit", dest="four_bit", action=argparse.BooleanOptionalAction, default=False,
                   help="QLoRA: el modelo base en nf4 (por defecto, fp16)")
    t.add_argument("--thought-as", choices=["bloque", "sistema"], default="bloque",
                   help="el <pensamiento> antes de la pregunta (como gen_dialogos.py) o en el mensaje de sistema")
    t.add_argument("--eval-every", type=int, default=200)
    t.add_argument("--max-val", type=int, default=300, help="conversaciones de validación (la evaluación es lenta)")
    t.add_argument("--gen-tokens", type=int, default=200)
    t.add_argument("--sample-thought", help="archivo con un <pensamiento> (texto o JSON de src/think) para las muestras")
    t.add_argument("--max-hours", type=float, default=0, help="guarda y para antes de que Colab corte")
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--tiny", action="store_true", help="prueba: 6 pasos en CPU")


def export_args(e):
    e.add_argument("--out", required=True, help="la carpeta de entrenar")
    e.add_argument("--llama-cpp", required=True, help="checkout de llama.cpp")
    e.add_argument("--model", help="modelo base (por defecto, el de adapter_config.json)")
    e.add_argument("--fusion", action="store_true", help="suma la LoRA a los pesos y cuantiza el modelo entero")
    e.add_argument("--quant", default="Q4_K_M", help="tipo de llama-quantize (Q4_K_M, IQ4_NL, Q5_K_M, …)")
    e.add_argument("--imatrix", help="imatrix.dat para llama-quantize (mejora IQ4_NL)")
    e.add_argument("--name", default="alphard-qwen35-4b")
    e.add_argument("--gguf-dir", help="dónde dejar el GGUF final (por defecto, --out)")
    e.add_argument("--work", help="carpeta para los archivos grandes intermedios (por defecto, --out)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    train_args(sub.add_parser("entrenar", help="entrena la LoRA (se reanuda sola)"))
    export_args(sub.add_parser("exportar", help="la LoRA (o el modelo entero) a GGUF para llama.cpp"))
    a = p.parse_args()
    if a.cmd == "entrenar":
        from qwen35.train import train
        train(a)
    else:
        from qwen35.export import export
        export(a)


if __name__ == "__main__":
    main()
