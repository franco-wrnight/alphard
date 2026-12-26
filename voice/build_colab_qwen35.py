"""Escribe colab_qwen35_lora.ipynb: Qwen3.5-4B heretic + LoRA de Alphard en una T4 de Colab.

El notebook se genera desde aquí para que sea fácil de revisar y de cambiar:
  python build_colab_qwen35.py
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
LLAMA_COMMIT = "859587afd31e8dc7f8abba4ba474436350894343"  # 16-12-2026, el mismo que se probó en casa

CHECK_FLA = r'''
import sys, torch
try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
except Exception as e:
    print("no se pudo importar fla:", e); sys.exit(1)
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule as ref
torch.manual_seed(0)
B, T, HK, HV, D = 1, 512, 16, 32, 128  # las cabezas de Qwen3.5-4B: 16 de q y k, 32 de v
q = torch.randn(B, T, HK, D, device="cuda", dtype=torch.float16, requires_grad=True)
k = torch.randn(B, T, HK, D, device="cuda", dtype=torch.float16, requires_grad=True)
v = (0.5 * torch.randn(B, T, HV, D, device="cuda")).half().requires_grad_()
beta = torch.rand(B, T, HV, device="cuda").sigmoid().half()
g = -0.5 * torch.rand(B, T, HV, device="cuda")
try:
    out, _ = chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
    out.float().square().sum().backward()
except Exception as e:
    print("fla falló en esta GPU:", e); sys.exit(1)
# La referencia: la versión de PyTorch de transformers (en CPU usa siempre esa), en fp32.
exp, _ = ref(q.detach().float().cpu(), k.detach().float().cpu(), v.detach().float().cpu(),
             g=g.cpu(), beta=beta.float().cpu(), use_qk_l2norm_in_kernel=True)
err = ((out.float().cpu() - exp).abs().max() / exp.abs().max()).item()
finite = all(bool(torch.isfinite(t).all()) for t in (out, q.grad, k.grad, v.grad))
print(f"fla: error relativo {err:.1e} · gradientes finitos: {finite}")
sys.exit(0 if finite and err < 2e-2 else 1)
'''.strip()

CELLS = [
    ("markdown", """# La voz de Alphard: Qwen3.5-4B con LoRA

Ajusta [`coder3101/Qwen3.5-4B-heretic`](https://huggingface.co/coder3101/Qwen3.5-4B-heretic) (Qwen3.5-4B sin
rechazos, Apache 2.0) para que lea el `<pensamiento>` del Mind de C++ y hable como Alphard. Al final queda un
GGUF para `llama-server` en tu computador.

Todo lo importante queda en tu Google Drive (`MyDrive/alphard-qwen`). Si Colab se desconecta, vuelve a correr
las mismas celdas: el entrenamiento sigue desde el último guardado.

*Entorno de ejecución → Cambiar tipo de entorno → **T4 GPU***. En Drive necesitas ~1 GB (datos y LoRA), o
~4 GB si exportas el modelo entero."""),
    ("code", """!nvidia-smi --query-gpu=name,memory.total --format=csv
!free -g | head -2 && df -h /content | tail -1"""),
    ("markdown", "## Preparación: Drive, código y librerías"),
    ("code", """from google.colab import drive
drive.mount('/content/drive')

import os
DRIVE = '/content/drive/MyDrive/alphard-qwen'
SFT = f'{DRIVE}/sft'      # instrucciones en español (prepare_sft.py), una sola vez
RUN = f'{DRIVE}/run'      # la LoRA, log.csv y samples.md
GGUF = f'{DRIVE}/gguf'    # lo que te descargas al final
WORK = '/content/work'    # archivos grandes de paso: no van a Drive
for d in (DRIVE, GGUF, WORK):
    os.makedirs(d, exist_ok=True)"""),
    ("code", """if os.path.exists('/content/alphard'):
    !git -C /content/alphard pull -q
else:
    !git clone -q https://github.com/franco-wrnight/alphard.git /content/alphard
%cd /content/alphard/voice
# Las versiones con las que se probó lora_qwen35.py. Qwen3.5 necesita transformers 5.
!pip install -q "transformers==5.27.1" "peft==0.22.0" "accelerate==1.16.0" "bitsandbytes==0.51.0" \\
    "datasets==5.2.0" "tokenizers==0.23.3"
import torch, transformers, peft
print(torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name(0))"""),
    ("markdown", """### Kernels de la atención lineal (opcional)

3 de cada 4 capas de Qwen3.5 son de atención lineal (Gated DeltaNet). Con
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (Triton) van más rápido; sin él,
transformers usa su versión en PyTorch, que da lo mismo pero es más lenta. No está comprobado que funcione en la
T4: esta celda lo instala, lo compara con la versión de PyTorch y lo desinstala si falla o no coincide."""),
    ("code", f"""import subprocess, sys
!pip install -q "flash-linear-attention==0.6.2"
open('/content/check_fla.py', 'w').write('''{CHECK_FLA}''')
if subprocess.run([sys.executable, '/content/check_fla.py']).returncode != 0:
    print('-> sin flash-linear-attention: se usa PyTorch')
    !pip uninstall -y -q flash-linear-attention fla-core"""),
    ("markdown", """## Paso 1: datos (una sola vez, ~15–30 min)

Instrucciones en español de personas (oasst2, Aya) y traducidas (Alpaca, OpenHermes): sirven para que la LoRA
no le quite a Qwen las ganas de ayudar. Se toma solo una parte, la voz de Alphard sale de tus archivos.

Sube a `MyDrive/alphard-qwen` lo que tengas:
- `sinteticos.jsonl`: los diálogos de `gen_dialogos.py`, con su `<pensamiento>`;
- `ejemplos_alphard.jsonl`: tus ejemplos (si no está en Drive, se usa el del repositorio)."""),
    ("code", """if not os.path.exists(f'{SFT}/train.jsonl'):
    !python prepare_sft.py --out {SFT} --alpaca 8000 --hermes 12000
!cat {SFT}/stats.json | head -20"""),
    ("code", """# archivo:peso. Peso 3 = cada conversación 3 veces por época; 0,15 = un 15 % al azar.
PESOS = {f'{SFT}/train.jsonl': 0.15, 'sinteticos.jsonl': 1, 'ejemplos_alphard.jsonl': 5}
data = []
for name, w in PESOS.items():
    for path in (name, f'{DRIVE}/{name}', f'/content/alphard/data/{name}'):
        if os.path.exists(path):
            n = sum(1 for _ in open(path, encoding='utf-8'))
            print(f'{path}: {n} conversaciones × {w}')
            data.append(f'{path}:{w}')
            break
    else:
        print(f'(no está {name})')
DATA = ' '.join(data)

# Con qué <pensamiento> se escriben las muestras de samples.md
open(f'{WORK}/pensamiento.txt', 'w').write('<pensamiento>\\nánimo: sereno\\n</pensamiento>')"""),
    ("markdown", """## Paso 2: entrenar

LoRA de rango 16 en las capas lineales del texto (la torre de visión no se toca), con los pesos de Qwen en fp16
(~8,5 GB de los 16 GB de la T4). Unsloth no recomienda QLoRA (4 bits) en Qwen3.5; si te falta memoria, agrega
`--4bit` o baja `--batch`.

Cada `--eval-every` pasos mide la validación (bits por byte de las respuestas), escribe muestras en
`samples.md` y guarda la LoRA en Drive. `--max-hours` guarda y para antes de que Colab corte: vuelve a correr
esta celda y sigue desde ahí. La primera vez se descargan ~9 GB del modelo (unos minutos)."""),
    ("code", """HORAS = 3.5
!python lora_qwen35.py entrenar --data {DATA} --val {SFT}/val.jsonl --out {RUN} \\
    --epochs 1 --sample-thought {WORK}/pensamiento.txt --max-hours {HORAS}"""),
    ("code", """import pandas as pd
import matplotlib.pyplot as plt
log = pd.read_csv(f'{RUN}/log.csv')
display(log.tail(10))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
log.plot(x='iter', y=['train_loss', 'val_loss'], ax=ax[0], marker='.')
log.plot(x='iter', y='val_bpb', ax=ax[1], marker='.')
ax[1].set_ylabel('bits por byte')
plt.show()

# Las muestras del último guardado
text = open(f'{RUN}/samples.md', encoding='utf-8').read()
print(text[text.rfind('\\n## Paso'):])"""),
    ("markdown", """## Paso 3: exportar a GGUF

Dos caminos; el primero basta para probar:

1. **Solo la LoRA** (~60 MB): se carga encima del GGUF que ya usas,
   `Qwen3.5-4B-heretic-IQ4_NL-imatrix.gguf`, con `llama-server --lora`. Rápido de bajar; cuesta un poco de
   velocidad.
2. **El modelo entero** (~2,7 GB, Q4_K_M): la LoRA sumada a los pesos, a la misma velocidad que el original.
   Tarda ~20 min (compila `llama-quantize` y escribe ~17 GB de paso en `/content`).

Se usa el mismo commit de llama.cpp con el que se probó la conversión."""),
    ("code", f"""LLAMA = '/content/llama.cpp'
if not os.path.exists(LLAMA):
    !git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp {{LLAMA}}
!git -C {{LLAMA}} checkout -q {LLAMA_COMMIT}
!git -C {{LLAMA}} log --oneline -1"""),
    ("code", """# Camino 1: solo la LoRA
!python lora_qwen35.py exportar --out {RUN} --llama-cpp {LLAMA} --gguf-dir {GGUF} --work {WORK}
!ls -la {GGUF}"""),
    ("code", """# Camino 2: el modelo entero (opcional)
!cmake -S {LLAMA} -B {LLAMA}/build -DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF \\
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF > /dev/null
!cmake --build {LLAMA}/build --target llama-quantize -j 4 > /dev/null && echo llama-quantize listo
!python lora_qwen35.py exportar --out {RUN} --llama-cpp {LLAMA} --fusion --quant Q4_K_M --gguf-dir {GGUF} --work {WORK}
!ls -la {GGUF}"""),
    ("markdown", """## En tu computador

Descarga de `MyDrive/alphard-qwen/gguf` lo que exportaste. El pensamiento de Qwen (`<think>`) se apaga con
`--reasoning off`, igual que en el entrenamiento:

```bash
# Camino 1: tu GGUF de siempre + la LoRA
llama-server -m Qwen3.5-4B-heretic-IQ4_NL-imatrix.gguf --lora alphard-qwen35-4b-lora-f16.gguf \\
    -ngl 99 -c 4096 --reasoning off --port 8089

# Camino 2: el modelo entero
llama-server -m alphard-qwen35-4b-Q4_K_M.gguf -ngl 99 -c 4096 --reasoning off --port 8089
```

El `<pensamiento>` va al principio del mensaje del usuario, separado por una línea en blanco, como en
`gen_dialogos.py`. La LoRA solo calza con GGUF de Qwen3.5 que tengan `attn_qkv` y `attn_gate` separados
(como el de FadedRedStar); los convertidos con llama.cpp desde noviembre de 2026 los juntan en
`attn_qkv_gate` y `llama-server` rechaza la LoRA: usa ahí el camino 2."""),
]


def main():
    cells = []
    for kind, src in CELLS:
        cell = dict(cell_type=kind, metadata={}, source=src)
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    nb = dict(cells=cells, nbformat=4, nbformat_minor=0,
              metadata=dict(accelerator="GPU", colab=dict(provenance=[], gpuType="T4"),
                            kernelspec=dict(name="python3", display_name="Python 3"),
                            language_info=dict(name="python")))
    path = os.path.join(HERE, "colab_qwen35_lora.ipynb")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"escrito {path}: {len(cells)} celdas")


if __name__ == "__main__":
    main()
