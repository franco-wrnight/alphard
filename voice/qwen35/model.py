"""Qwen3.5-4B con LoRA, y la loss calculada solo donde cuenta.

Qwen3.5-4B es híbrido: de cada 4 capas, 3 son de atención lineal (Gated DeltaNet) y 1 de atención
completa. El checkpoint es multimodal (Qwen3_5ForConditionalGeneration), pero AutoModelForCausalLM
carga solo el texto (Qwen3_5ForCausalLM) y deja fuera la torre de visión y la capa MTP. La LoRA va en
las capas lineales del decodificador de texto:
  atención completa   q_proj, k_proj, v_proj, o_proj
  atención lineal     in_proj_qkv, in_proj_z, out_proj    (in_proj_a y in_proj_b no: son de 32 filas)
  MLP                 gate_proj, up_proj, down_proj
"""

import math

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .data import END, render

MODEL = "coder3101/Qwen3.5-4B-heretic"
TARGETS = (r".*layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
           r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj))")


def load(name, four_bit, device):
    """(tokenizador, modelo). En la GPU los pesos van en fp16 (la T4 no tiene bf16), o en nf4 con four_bit."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kw = dict(dtype=torch.float16 if device == "cuda" else torch.float32)
    if device == "cuda":
        kw["device_map"] = {"": 0}
    if four_bit:
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    if device != "cuda":
        model.to(device)
    model.config.use_cache = False
    return tok, model


def lora_params_to_fp32(model):
    """El GradScaler de fp16 no desescala gradientes en fp16: las matrices de la LoRA van en fp32."""
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()


def add_lora(model, rank, alpha, dropout):
    from peft import LoraConfig, get_peft_model

    model.activation_checkpointing_enable(dict(use_reentrant=False))
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout,
                                             target_modules=TARGETS, task_type="CAUSAL_LM"))
    lora_params_to_fp32(model)
    model.print_trainable_parameters()
    return model


class Voice:
    """El modelo con LoRA y lo que hace falta para medirlo y hacerlo hablar."""

    def __init__(self, model, tok, device):
        self.model, self.tok, self.device = model, tok, device
        inner = model.get_base_model()
        self.decoder, self.lm_head = inner.model, inner.lm_head
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        self.amp = device == "cuda"

    def autocast(self):
        return torch.autocast(self.device, dtype=torch.float16, enabled=self.amp)

    def collate(self, examples):
        n = max(len(e.ids) for e in examples)
        x = torch.full((len(examples), n), self.pad)
        keep = torch.zeros((len(examples), n), dtype=torch.bool)
        att = torch.zeros((len(examples), n), dtype=torch.long)
        for r, e in enumerate(examples):
            x[r, :len(e.ids)] = torch.tensor(e.ids)
            keep[r, :len(e.ids)] = torch.tensor(e.mask, dtype=torch.bool)
            att[r, :len(e.ids)] = 1
        return x.to(self.device), keep.to(self.device), att.to(self.device)

    def nll(self, examples):
        """-log p de cada token que cuenta. Los logits se arman solo ahí: el vocabulario es de 248 K."""
        x, keep, att = self.collate(examples)
        with self.autocast():
            h = self.decoder(input_ids=x, attention_mask=att).last_hidden_state
            keep = keep[:, 1:]  # el token t+1 se predice desde la posición t
            return chunked_nll(self.lm_head, h[:, :-1][keep], x[:, 1:][keep])

    @torch.no_grad()
    def evaluate(self, val, batch):
        """(loss por token, bits por byte) de las respuestas de validación."""
        self.model.eval()
        total, ntok, nbytes = 0.0, 0, 0
        for i in range(0, len(val), batch):
            chunk = val[i:i + batch]
            per_tok = self.nll(chunk)
            total += per_tok.sum().item()
            ntok += per_tok.numel()
            nbytes += sum(e.nbytes for e in chunk)
        self.model.train()
        return total / max(ntok, 1), total / math.log(2) / max(nbytes, 1)

    @torch.no_grad()
    def reply(self, content, max_new_tokens):
        text = render(self.tok, [dict(role="user", content=content)], add_generation_prompt=True)
        ids = self.tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        self.model.eval()
        self.model.config.use_cache = True
        with self.autocast():
            out = self.model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                eos_token_id=self.tok.convert_tokens_to_ids(END), pad_token_id=self.pad, use_cache=True)
        self.model.config.use_cache = False
        self.model.train()
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def chunked_nll(lm_head, h, y, chunk=512):
    """Cross-entropy de a pedazos y con checkpoint: 4 K posiciones con todos sus logits son 4 GB."""
    def piece(hc, yc):
        return F.cross_entropy(lm_head(hc).float(), yc, reduction="none")

    out = []
    for i in range(0, h.size(0), chunk):
        hc, yc = h[i:i + chunk], y[i:i + chunk]
        out.append(checkpoint(piece, hc, yc, use_reentrant=False) if torch.is_grad_enabled() else piece(hc, yc))
    return torch.cat(out) if out else h.new_zeros(0)
