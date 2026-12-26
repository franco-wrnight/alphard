"""Cliente de NVIDIA NIM (build.nvidia.com) y de OpenRouter, las dos con la API de OpenAI.

ask: solo el texto de la respuesta. chat: (razonamiento, respuesta), con el razonamiento encendido o
apagado. Reintenta con espera creciente ante el límite de las APIs gratuitas (429) y los 5xx.
Un modelo "openrouter:<id>" va por OpenRouter (OPENROUTER_API_KEY, o la clave de la configuración de
opencode); el resto por NIM (NVIDIA_API_KEY). Las claves no se imprimen nunca.
"""

import json
import os
import random
import time
import urllib.error
import urllib.request

URL = "https://integrate.api.nvidia.com/v1/chat/completions"
OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
WRITER = "nvidia/nemotron-3.5-super-vl-120b-a12b"
ASKER = "nvidia/nemotron-3.5-lightning-30b-a3b"
RETRY = (None, 429, 500, 502, 503, 504)


def _openrouter_key():
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key
    with open(os.path.expanduser("~/.config/opencode/opencode.json"), encoding="utf-8") as f:
        return json.load(f)["provider"]["openrouter"]["options"]["apiKey"]


def _endpoint(model):
    """(url, modelo, clave) según el proveedor."""
    if model.startswith("openrouter:"):
        return OPENROUTER, model.split(":", 1)[1], _openrouter_key()
    return URL, model, os.environ["NVIDIA_API_KEY"]


def chat(model, messages, max_tokens, temperature, thinking=False, retries=10, timeout=300):
    """(razonamiento, respuesta). Con thinking=False el razonamiento sale vacío."""
    url, name, key = _endpoint(model)
    extra = (dict(reasoning=dict(exclude=not thinking)) if url == OPENROUTER
             else dict(chat_template_kwargs=dict(enable_thinking=thinking)))
    body = json.dumps(dict(model=name, messages=messages, max_tokens=max_tokens, temperature=temperature,
                           **extra)).encode()
    req = urllib.request.Request(url, body, {"Content-Type": "application/json", "Authorization": "Bearer " + key})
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
