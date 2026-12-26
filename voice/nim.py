"""Cliente de NVIDIA NIM (la API compatible con OpenAI de build.nvidia.com).

ask: solo el texto de la respuesta. chat: (razonamiento, respuesta), con el razonamiento de Nemotron
encendido o apagado. Reintenta con espera creciente ante el límite de la API gratuita (429) y los 5xx.
Requiere NVIDIA_API_KEY en el entorno; la clave no se imprime nunca.
"""

import json
import os
import random
import time
import urllib.error
import urllib.request

URL = "https://integrate.api.nvidia.com/v1/chat/completions"
WRITER = "nvidia/nemotron-3.5-super-vl-120b-a12b"
ASKER = "nvidia/nemotron-3.5-lightning-30b-a3b"
RETRY = (None, 429, 500, 502, 503, 504)


def chat(model, messages, max_tokens, temperature, thinking=False, retries=10, timeout=300):
    """(razonamiento, respuesta). Con thinking=False el razonamiento sale vacío."""
    body = json.dumps(dict(model=model, messages=messages, max_tokens=max_tokens, temperature=temperature,
                           chat_template_kwargs=dict(enable_thinking=thinking))).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json",
                                             "Authorization": "Bearer " + os.environ["NVIDIA_API_KEY"]})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                msg = json.load(r)["choices"][0]["message"]
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            return reasoning.strip(), (msg.get("content") or "").strip()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            if getattr(e, "code", None) not in RETRY or attempt == retries - 1:
                raise
            time.sleep(min(60, 2 ** attempt) + random.random())
    raise RuntimeError("sin respuesta de NIM")


def ask(model, messages, max_tokens, temperature, **kw):
    """Solo el texto de la respuesta, sin razonamiento."""
    return chat(model, messages, max_tokens, temperature, **kw)[1]
