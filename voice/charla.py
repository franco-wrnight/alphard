"""Chat bridge: Mind (src/think) -> <pensamiento> -> gate -> llama-server.

The prompt is rendered here with the tokenizer's chat template, the same one qwen35/data.py
trains on, and generation goes through /completion in two legs per step:
  1. reasoning, capped at the gate budget and stopped at </think>;
  2. the answer, after the reasoning is closed by hand if the budget ran out.
Each step of a tool loop (reason, call, read output) gets its own budget. A command runs only
when the user types exactly "s".

  python charla.py [--deliberar mind|siempre|nunca] [--server http://127.0.0.1:8089]

The server needs the base GGUF (plus the LoRA, once trained), e.g.
  llama-server -m Qwen3.5-4B.gguf --port 8089 -c 8192 -ngl 99
"""

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
from dataclasses import dataclass, field

from deliberacion import TECHNICAL, TOOLS, Gate, detect_task, gate
from pensamiento import block

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENIZER = "coder3101/Qwen3.5-4B-heretic"
END = "<|im_end|>"
THINK_OPEN = "<think>\n"
THINK_CLOSE = "\n</think>\n\n"
EMPTY_THINK = "<think>\n\n</think>\n\n"
ANSWER_TOKENS = 2048
MAX_STEPS = 8
MAX_TOOL_OUTPUT = 4000
NOT_RUN = "El usuario no ejecutó el comando."
# Qwen's recommended sampling for each mode.
SAMPLING = {True: dict(temperature=0.6, top_p=0.95, top_k=20),
            False: dict(temperature=0.7, top_p=0.8, top_k=20)}


@dataclass
class Completion:
    text: str
    tokens: int
    hit_limit: bool = False


class Server:
    """llama-server's raw /completion endpoint, streamed."""

    def __init__(self, url):
        self.url = url.rstrip("/")

    def complete(self, prompt, n_predict, stop, on_piece=None, **sampling):
        body = dict(prompt=prompt, n_predict=n_predict, stop=stop, stream=True, cache_prompt=True,
                    **sampling)
        req = urllib.request.Request(self.url + "/completion", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        text, last = [], {}
        with urllib.request.urlopen(req) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                last = json.loads(line[len("data: "):])
                piece = last.get("content", "")
                if piece:
                    text.append(piece)
                    if on_piece:
                        on_piece(piece)
                if last.get("stop"):
                    break
        tokens = last.get("tokens_predicted", 0)
        hit = last.get("stop_type") == "limit" if "stop_type" in last else tokens >= n_predict
        return Completion("".join(text), tokens, hit)


class Mind:
    """One long-lived src/think process, so mood and context carry across the conversation."""

    def __init__(self, binary, vectors):
        self.proc = subprocess.Popen([binary, vectors], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def hear(self, message):
        self.proc.stdin.write(message.replace("\n", " ") + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("src/think terminó")
        return json.loads(line)


_CALL = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S)
_PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def parse_tool_calls(text):
    """Qwen3.5 writes calls as XML: <tool_call><function=f><parameter=p>v</parameter>…"""
    return [dict(name=name, arguments={k: v for k, v in _PARAM.findall(body)})
            for name, body in _CALL.findall(text)]


def problem(call):
    """Why a call cannot run, or None. Only run_command with a non-empty command is allowed."""
    if call["name"] != "run_command":
        return f"la herramienta {call['name']!r} no existe"
    if not call["arguments"].get("command", "").strip():
        return "falta el comando"
    return None


def choose_gate(mode, thought, message):
    if mode == "nunca":
        return Gate(False, 0)
    if mode == "siempre":
        return Gate(True, 3072)
    return gate(thought, detect_task(message))


def run_shell(command):
    done = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=120)
    out = (done.stdout + done.stderr).strip() or f"(sin salida, código {done.returncode})"
    return out[:MAX_TOOL_OUTPUT]


def ask_user(call):
    args = call["arguments"]
    print(f"\n  propone: {args['command']}\n  para: {args.get('why', '')}")
    return input("  ¿Ejecutar? [s/N] ")


@dataclass
class Turn:
    content: str = ""
    reasoning_tokens: int = 0
    cut: bool = False
    messages: list = field(default_factory=list)


class Bridge:
    def __init__(self, server, tok, mind=None, mode="mind", confirm=ask_user, shell=run_shell,
                 out=print):
        self.server, self.tok, self.mind, self.mode = server, tok, mind, mode
        self.confirm, self.shell, self.out = confirm, shell, out
        self.history = []

    def render(self, msgs, think, tools):
        prompt = self.tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=think)
        tail = THINK_OPEN if think else EMPTY_THINK
        if not prompt.endswith(tail):
            raise RuntimeError("la plantilla cambió: el prompt no termina en el <think> esperado")
        return prompt

    def step(self, msgs, g, turn, tools):
        prompt, reasoning = self.render(msgs, g.think, tools), ""
        if g.think:
            r = self.server.complete(prompt, g.budget, ["</think>"], **SAMPLING[True])
            reasoning = r.text.strip()
            turn.reasoning_tokens += r.tokens
            turn.cut |= r.hit_limit
            prompt += reasoning + THINK_CLOSE
        a = self.server.complete(prompt, ANSWER_TOKENS, [END], **SAMPLING[g.think])
        text = a.text.strip()
        content = text.split("<tool_call>")[0].strip()
        msg = dict(role="assistant", content=content)
        if reasoning:
            msg["reasoning_content"] = reasoning
        calls = parse_tool_calls(text)
        if calls:
            msg["tool_calls"] = [dict(type="function", function=c) for c in calls]
        return msg, calls

    def turn(self, message, g, thought=None):
        task = detect_task(message)
        technical = task in TECHNICAL
        # Training data only offers run_command in terminal sessions; offering it everywhere makes the
        # model call it for math.
        tools = TOOLS if task == "cli" else None
        header = block(thought, gate=g, technical=technical) if thought is not None or self.mode == "mind" else None
        user = dict(role="user", content=(header + "\n\n" if header else "") + message)
        msgs, turn, declined, repeated = self.history + [user], Turn(), set(), False
        for _ in range(MAX_STEPS):
            msg, calls = self.step(msgs, g, turn, tools)
            msgs.append(msg)
            turn.content = msg["content"]
            if not calls or repeated:
                break
            for call in calls:
                why_not = problem(call)
                command = call["arguments"].get("command", "").strip()
                if why_not:
                    result = f"La llamada no es válida ({why_not}); no se ejecutó."
                elif command in declined:
                    # The base model re-proposes a declined command until MAX_STEPS; end the turn.
                    result, repeated = NOT_RUN, True
                elif self.confirm(call) == "s":
                    result = self.shell(command)
                else:
                    result = NOT_RUN
                    declined.add(command)
                msgs.append(dict(role="tool", content=result))
            if repeated:
                turn.content = turn.content or "(volvió a proponer un comando que rechazaste; lo dejo aquí)"
                break
        self.history = msgs
        turn.messages = msgs
        return turn

    def hear(self, message):
        """One user message: the Mind first; "bien"/"mal" stay with the Mind."""
        thought = self.mind.hear(message) if self.mind else None
        if thought and thought.get("kind") != "answer":
            return Turn(content=thought.get("text", ""))
        return self.turn(message, choose_gate(self.mode, thought, message), thought)


def main():
    p = argparse.ArgumentParser(description="Conversar con Alphard: el Mind piensa, la voz habla.")
    p.add_argument("--server", default="http://127.0.0.1:8089")
    p.add_argument("--deliberar", choices=["mind", "siempre", "nunca"], default="mind")
    p.add_argument("--think", default=os.path.join(ROOT, "src", "think"))
    p.add_argument("--vectors", default=os.path.join(ROOT, "models", "full", "vectors.txt"))
    p.add_argument("--tokenizer", default=TOKENIZER)
    a = p.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    mind = Mind(a.think, a.vectors) if a.deliberar == "mind" else None
    bridge = Bridge(Server(a.server), tok, mind, a.deliberar)
    while True:
        try:
            message = input("\ntú> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not message:
            continue
        turn = bridge.hear(message)
        cut = " (razonamiento cortado por presupuesto)" if turn.cut else ""
        print(f"alphard> {turn.content}{cut}")
        if turn.reasoning_tokens:
            print(f"  [{turn.reasoning_tokens} tokens de razonamiento]", file=sys.stderr)


if __name__ == "__main__":
    main()
