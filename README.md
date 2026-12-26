# Alphard

A lightweight, from-scratch NLP and conversational engine written in **C++17** (with Python tooling for data preparation and experimentation, also using Google Colab). Alphard implements word embeddings with custom negative sampling, multi-head scaled dot-product attention, dynamic neurotransmitter-driven state modulation, and a modern language modeling stack (**Muon** optimizer and **WSD** learning-rate scheduling) without relying on heavy deep learning frameworks.

## Key Technical Features

* **Pure C++17 Core (`src/`):** Contiguous memory layout, `-O3 -march=native -ffast-math`, and multithreaded training via `pthread`.
* **Embeddings & Custom Negative Sampling:** Word2Vec-style embeddings trained on cleaned Spanish Wikipedia vocabulary with custom negative sampling tables and cosine-similarity exploration.
* **Attention & State Modulation:** Two-head scaled dot-product attention inside `Mind`, with dynamic state parameters (e.g., acetylcholine-driven focus) modulating conversational behavior.
* **Voice v2 Architecture:** Modernized training pipeline incorporating the **Muon** optimizer and **Warmup-Stable-Decay (WSD)** learning-rate schedule.
* **Self-Contained Verification:** Standalone C++ test binaries (`test_*.cpp`) covering internal state and mood dynamics.

## Repository Structure

```text
alphard/
├── data/          # Vocabulary lists and corpus preprocessing artifacts
├── docs/          # Architecture notes and design iterations
├── scripts/       # Data preparation and auxiliary Python utilities
├── src/           # C++17 engine (train.cpp, explore.cpp, chat.cpp, think.cpp, test_*.cpp)
├── voice/         # v2 model architecture (Muon, WSD)
└── ROADMAP.md     # Planned milestones and experiments
