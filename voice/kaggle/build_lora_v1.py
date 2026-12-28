"""Writes lora_v1/alphard_lora_v1.ipynb: LoRA v1 on Kaggle, rank 32 on GPU 0 and rank 64 on GPU 1.

  python kaggle/build_lora_v1.py
  kaggle kernels push -p kaggle/lora_v1        # this starts the run on Kaggle

Order inside the notebook: 40-step test of both ranks, then (only if both pass) one epoch each in
the same session, then the LoRAs to GGUF and a summary in /kaggle/working/resumen.json.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from build_colab_qwen35 import CHECK_FLA, LLAMA_COMMIT  # noqa: E402

COMMIT = "48ee9e9"  # repo state the run is pinned to
OUT = os.path.join(HERE, "lora_v1")

RUNNER = r'''
import glob, json, os, subprocess, time
# Kaggle has mounted attached datasets at more than one path layout; find it by its manifest.
DATA = os.path.dirname(glob.glob('/kaggle/input/**/mezcla.json', recursive=True)[0])
print('datos en', DATA)
W = '/kaggle/working'
MIX = json.load(open(f'{DATA}/mezcla.json'))
DATA_ARGS = ' '.join(f'{DATA}/{f}:{w}' for f, w in MIX['weights'].items())
open(f'{W}/pensamiento.txt', 'w').write('<pensamiento>\nánimo: sereno\n</pensamiento>')
# alpha/r = 2 * sqrt(32 / r)
RANKS = {32: dict(gpu=0, alpha=64), 64: dict(gpu=1, alpha=91)}
import torch
if torch.cuda.device_count() < 2:
    print('una sola GPU: solo rango 32')
    RANKS = {32: RANKS[32]}
T0 = time.time()

def launch(rank, out, extra, batch=2, accum=8):
    cfg = RANKS[rank]
    cmd = (f'python lora_qwen35.py entrenar --data {DATA_ARGS} --val {DATA}/val.jsonl --out {out} '
           f'--max-len 8192 --rank {rank} --alpha {cfg["alpha"]} --batch {batch} --accum {accum} '
           f'--sample-thought {W}/pensamiento.txt {extra}')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(cfg['gpu']), PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    log = open(f'{out}.log', 'a')
    print(f'[{rank}] {cmd}')
    return subprocess.Popen(cmd, shell=True, env=env, stdout=log, stderr=subprocess.STDOUT)

def run_both(name, extra, batch=2, accum=8):
    """Both ranks in parallel; returns {rank: exit code}."""
    procs = {r: launch(r, f'{W}/{name}{r}', extra, batch, accum) for r in RANKS}
    while any(p.poll() is None for p in procs.values()):
        time.sleep(60)
        for r in RANKS:
            lines = [l for l in open(f'{W}/{name}{r}.log', errors='replace') if l.startswith(('paso', '=='))]
            if lines:
                print(f'[{r}] {lines[-1].strip()}', flush=True)
    return {r: p.returncode for r, p in procs.items()}

def oom(name, rank):
    return 'OutOfMemoryError' in open(f'{W}/{name}{rank}.log', errors='replace').read()
'''.strip()

CELLS = [
    ("markdown", """# LoRA v1 sobre Qwen3.5-4B heretic

| GPU | rango | α | escala α/r |
|---|---|---|---|
| 0 | 32 | 64 | 2,00 |
| 1 | 64 | 91 | 1,42 |

Escala de rsLoRA con el rango 32 como referencia. Datos y pesos en `alphard-lora-v1/mezcla.json`,
contexto 8192, semilla 1. Primero 40 pasos; la época solo corre si los dos terminan sin error.
Salida en `/kaggle/working`: `r32/`, `r64/`, `gguf/`, `resumen.json`."""),
    ("code", """!nvidia-smi --query-gpu=index,name,memory.total --format=csv
!nproc && free -g | head -2 && df -h /kaggle/working | tail -1"""),
    ("code", f"""import os
if not os.path.exists('/kaggle/alphard'):
    !git clone -q https://github.com/franco-wrnight/alphard.git /kaggle/alphard
!git -C /kaggle/alphard checkout -q {COMMIT} && git -C /kaggle/alphard log --oneline -1
%cd /kaggle/alphard/voice
!pip install -q "transformers==5.27.1" "peft==0.22.0" "accelerate==1.16.0" "datasets==5.2.0" "tokenizers==0.23.3"
import torch, transformers, peft
print(torch.__version__, transformers.__version__, peft.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"""),
    ("code", f"""import subprocess, sys
!pip install -q "flash-linear-attention==0.6.2"
open('/kaggle/working/check_fla.py', 'w').write('''{CHECK_FLA}''')
if subprocess.run([sys.executable, '/kaggle/working/check_fla.py']).returncode != 0:
    print('-> sin flash-linear-attention: se usa PyTorch')
    !pip uninstall -y -q flash-linear-attention fla-core
!rm -f /kaggle/working/check_fla.py"""),
    ("code", """# Download once so the two processes do not race on the HF cache.
from huggingface_hub import snapshot_download
snapshot_download('coder3101/Qwen3.5-4B-heretic', allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja'])"""),
    ("code", RUNNER),
    ("markdown", "## Prueba: 40 pasos\n\nSi la GPU se queda sin memoria con batch 2 × 8, se repite con 1 × 16."),
    ("code", """codes = run_both('prueba', '--max-steps 40 --eval-every 40 --max-val 40 --gen-tokens 64')
if any(codes.values()) and all(oom('prueba', r) for r, c in codes.items() if c):
    print('sin memoria con batch 2: repito con batch 1 × 16')
    !rm -rf /kaggle/working/prueba*
    BATCH, ACCUM = 1, 16
    codes = run_both('prueba', '--max-steps 40 --eval-every 40 --max-val 40 --gen-tokens 64', BATCH, ACCUM)
else:
    BATCH, ACCUM = 2, 8
print('códigos de salida', codes)
!grep -hE "^paso|^==|^train" /kaggle/working/prueba*.log | tail -20
assert not any(codes.values()), 'la prueba falló: ver /kaggle/working/prueba*.log'"""),
    ("markdown", "## Época\n\nAl llegar a `--max-hours` guarda LoRA y optimizador; correr de nuevo con esta salida como input sigue desde ahí."),
    ("code", """import shutil
# A previous run's output, if attached as input, holds r32/lora and r64/lora.
for r in RANKS:
    prev = glob.glob(f'/kaggle/input/**/r{r}/lora', recursive=True)
    if prev and not os.path.exists(f'{W}/r{r}'):
        shutil.copytree(os.path.dirname(prev[0]), f'{W}/r{r}')
        print(f'[{r}] sigo desde la corrida anterior')
hours = max(0.5, 11.3 - (time.time() - T0) / 3600 - 0.6)  # Kaggle stops at 12 h; 0.6 h for export
print(f'--max-hours {hours:.2f}')
codes = run_both('r', f'--epochs 1 --eval-every 100 --max-val 150 --max-hours {hours:.2f}', BATCH, ACCUM)
print('códigos de salida', codes)
!grep -hE "^==|terminado|se acabó" /kaggle/working/r*.log | tail -12"""),
    ("markdown", "## GGUF y resumen\n\nSolo la LoRA (`--lora` en llama-server), no el modelo fusionado."),
    ("code", f"""LLAMA = '/kaggle/working/llama.cpp'
if not os.path.exists(LLAMA):
    !git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp {{LLAMA}}
!git -C {{LLAMA}} checkout -q {LLAMA_COMMIT}
for r in RANKS:
    if os.path.exists(f'/kaggle/working/r{{r}}/lora'):
        !python lora_qwen35.py exportar --out /kaggle/working/r{{r}} --llama-cpp {{LLAMA}} --name alphard-v1-r{{r}} --gguf-dir /kaggle/working/gguf
!rm -rf {{LLAMA}}
!ls -la /kaggle/working/gguf"""),
    ("code", """import csv, glob, re
summary = dict(commit=MIX['commit'], data=MIX, batch=BATCH, accum=ACCUM, hours=round((time.time() - T0) / 3600, 2))
for r in RANKS:
    log = open(f'{W}/r{r}.log', errors='replace').read()
    speed = [(float(a), float(b)) for a, b in re.findall(r'· (\\d+) tok/s · ([\\d.]+) GB', log)]
    rows = list(csv.DictReader(open(f'{W}/r{r}/log.csv'))) if os.path.exists(f'{W}/r{r}/log.csv') else []
    summary[f'r{r}'] = dict(alpha=RANKS[r]['alpha'], finished='terminado' in log, evals=rows,
                            tok_s_median=sorted(s for s, _ in speed)[len(speed) // 2] if speed else None,
                            vram_peak_gb=max((v for _, v in speed), default=None))
json.dump(summary, open(f'{W}/resumen.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != 'data'}, indent=1)[:4000])"""),
]


def main():
    cells = []
    for kind, src in CELLS:
        cell = dict(cell_type=kind, metadata={}, source=src)
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    nb = dict(cells=cells, nbformat=4, nbformat_minor=4,
              metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                            language_info=dict(name="python")))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "alphard_lora_v1.ipynb"), "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    meta = dict(id="mightyws/alphard-lora-v1-train", title="alphard-lora-v1-train", code_file="alphard_lora_v1.ipynb",
                language="python", kernel_type="notebook", is_private=True, enable_gpu=True, enable_internet=True,
                machine_shape="NvidiaTeslaT4", dataset_sources=["mightyws/alphard-lora-v1"],
                competition_sources=[], kernel_sources=[])
    with open(os.path.join(OUT, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("escrito", OUT)


if __name__ == "__main__":
    main()
