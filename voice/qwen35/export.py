"""La LoRA a GGUF para llama.cpp: sola (para llama-server --lora) o sumada al modelo y cuantizada."""

import json
import os
import shutil
import subprocess
import sys

import torch


def run(cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def lora_only(name, lora_dir, llama_cpp, out, work):
    """Unos MB que se cargan encima del GGUF que ya tienes. Solo hace falta la config del modelo base."""
    from huggingface_hub import snapshot_download

    base = name if os.path.isdir(name) else snapshot_download(
        name, allow_patterns=["config.json", "*.jinja", "tokenizer*", "vocab.json", "merges.txt"])
    clean = os.path.join(work, "lora-gguf-input")  # la LoRA sin estado.pt
    shutil.rmtree(clean, ignore_errors=True)
    os.makedirs(clean)
    for f in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copy(os.path.join(lora_dir, f), clean)
    run([sys.executable, os.path.join(llama_cpp, "convert_lora_to_gguf.py"), clean,
         "--base", base, "--outtype", "f16", "--outfile", out])


def merged(name, lora_dir, llama_cpp, out, f16, work, quant, imatrix):
    """El modelo entero: la LoRA sumada a los pesos en fp16, a GGUF y cuantizado con llama-quantize."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    fused = os.path.join(work, "fusion")
    if not os.path.exists(os.path.join(fused, "config.json")):
        cuda = torch.cuda.is_available()
        base = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16 if cuda else torch.float32,
                                                    device_map={"": 0} if cuda else None)
        PeftModel.from_pretrained(base, lora_dir).merge_and_unload().save_pretrained(fused)
        AutoTokenizer.from_pretrained(name).save_pretrained(fused)
        del base
    if not os.path.exists(f16):
        run([sys.executable, os.path.join(llama_cpp, "convert_hf_to_gguf.py"), fused,
             "--outtype", "f16", "--outfile", f16])
    quantize = os.path.join(llama_cpp, "build", "bin", "llama-quantize")
    run([quantize] + (["--imatrix", imatrix] if imatrix else []) + [f16, out, quant])


def export(a):
    lora_dir = os.path.join(a.out, "lora")
    with open(os.path.join(lora_dir, "adapter_config.json")) as f:
        name = a.model or json.load(f)["base_model_name_or_path"]
    gguf_dir, work = a.gguf_dir or a.out, a.work or a.out
    os.makedirs(gguf_dir, exist_ok=True)
    if a.fusion:
        out = os.path.join(gguf_dir, f"{a.name}-{a.quant}.gguf")
        f16 = os.path.join(work, f"{a.name}-f16.gguf")
        merged(name, lora_dir, a.llama_cpp, out, f16, work, a.quant, a.imatrix)
    else:
        out = os.path.join(gguf_dir, f"{a.name}-lora-f16.gguf")
        lora_only(name, lora_dir, a.llama_cpp, out, work)
    print(f"listo: {out}")
