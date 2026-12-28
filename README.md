# Alphard

A lightweight, from-scratch NLP and conversational engine written in **C++17** (with Python tooling for data preparation and experimentation, also using Google Colab). Alphard implements word embeddings with custom negative sampling, multi-head scaled dot-product attention, dynamic neurotransmitter-driven state modulation, and a modern language modeling stack (**Muon** optimizer and **WSD** learning-rate scheduling) without relying on heavy deep learning frameworks.

## Key Technical Features

* **Pure C++17 Core (`src/`):** Standard library only, `-O3 -march=native`, contiguous embedding matrices and lock-free multithreaded training (`std::thread`, Hogwild style).
* **Embeddings & Custom Negative Sampling:** Word2Vec-style embeddings trained on cleaned Spanish Wikipedia vocabulary with custom negative sampling tables and cosine-similarity exploration.
* **Attention & State Modulation:** Two-head scaled dot-product attention inside `Mind`, with dynamic state parameters (e.g., acetylcholine-driven focus) modulating conversational behavior.
* **Voice v2 Architecture:** Modernized training pipeline incorporating the **Muon** optimizer and **Warmup-Stable-Decay (WSD)** learning-rate schedule.
* **Self-Contained Verification:** Standalone C++ tests (`src/tests/`) and Python tests (`voice/tests/`), run together with `make test`.

## Repository Structure

```text
alphard/
├── Makefile       # make (tools), make test (C++ and Python tests)
├── ROADMAP.md     # Research phases and next tasks
├── data/          # Word lists, evaluation sets, benchmark and hand-written data
├── docs/
│   ├── diseno/        # Design notes (attention, mood, voice, resources)
│   ├── informe/       # LaTeX research report and roadmap
│   └── superpowers/   # Specs and implementation plans
├── scripts/       # Wikipedia download, cleaning and vocabulary
├── src/           # C++17 engine: Mind, mood, attention, embeddings, chat, think
│   └── tests/     # C++ tests
└── voice/         # Language models: from-scratch GPT (v1, v2), Qwen3.5 LoRA, data generators
```

## Build

```bash
make          # src/train, src/explore, src/chat, src/think, src/main
make test     # C++ tests in build/tests and Python tests in voice/tests
```
