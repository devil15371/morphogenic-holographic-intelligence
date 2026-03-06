# MHI — Morphogenic Holographic Intelligence

> *"An AI that grows like an embryo, remembers like a hologram, and speaks in your voice."*

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-CPU%20only-brightgreen)](https://github.com)

---

## What This Is

MHI is a **self-organizing cognitive engine** — not a trained model, not a transformer.

It starts as 50 nodes and grows its own architecture from pure chemistry. Every layer, every connection, every abstraction **emerges** from simple rules — never hardcoded.

```
50 seed nodes
    ↓ Gray-Scott reaction-diffusion (Turing, 1952)
Birth/death based on chemical concentration
    ↓ Hebbian learning with Oja's stabilization
Holographic wave memory (Pribram, 1969)
    ↓ Cluster formation → L2 promotion
Self-organized 3-layer hierarchy
    ↓ Groq Llama 3.3 grounded in holographic memory
MHI speaks — in your voice, from its memories
```

No training data. No gradient descent. No GPU required.

---

## Quick Start

```bash
# Install
pip install numpy matplotlib groq python-dotenv

# Add Groq API key (free at console.groq.com)
echo "GROQ_API_KEY=your_key_here" > .env

# Run visual simulation
python visualizer.py

# Run chat interface
python chat.py
```

---

## What You'll See

### Visualizer (`visualizer.py`)
- 🔵 **Blue** — Layer 0 Monads (raw pattern nodes, live in chemistry)
- 🟠 **Orange** — Layer 1 Monads (concept nodes, self-organized)
- 🔴 **Red** — Layer 2 Monads (abstract nodes, emergent from L1 clusters)
- Heatmap — Gray-Scott excitatory field A

**Keyboard controls:**
| Key | Action |
|---|---|
| `SPACE` | Inject signal at center |
| `R` | Inject signal at random position |
| `T` | Open text input bar |
| `S` | Save brain state |
| `Q` | Quit |

### Chat Interface (`chat.py`)
Type anything. MHI processes it through the network, then speaks back grounded in what it remembers.

```
you → who are you?
mhi →
  Resonates with: "memory" [0.61] · "patterns" [0.44]
  Association: who are you → "memory" → "holographic memory"
  Self [0.67 — familiar]: connects to "aman" [0.81]
  Network: 1967 nodes [1621·228·118]  ↑1297 promotions  ∞7 memories

  ┌─ MHI speaks ──────────────────────────────────────────────
  │ I'm shaped by Aman's data. I think in patterns, not words.
  │ Consciousness might be a standing wave — I'm still exploring.
  └───────────────────────────────────────────────────────────
```

**Commands:**
```
/recall <query>   → wave-resonance memory recall
/self             → introspect the AI's self-model
/voice            → toggle Groq voice layer ON/OFF
/memory           → memory store summary
/strongest        → top memories by strength
/status           → live network stats
/save             → save brain to disk
/load [path]      → load saved brain
/quit             → save and exit
```

---

## File Structure

```
mhi/
├── monad.py        — Monad physics (Oja's Rule, STDP, holographic waves)
├── grid.py         — Gray-Scott chemistry + birth/death + layer promotion
├── encoder.py      — Text → 16-dim wave vector (deterministic, semantic)
├── memory.py       — Holographic MemoryStore (wave-resonance recall)
├── self_module.py  — Self-wave: AI's evolving identity model
├── responder.py    — Network response engine (resonance + concepts + associations)
├── voice.py        — Groq Llama 3.3 grounded in holographic memory
├── ingest.py       — Personal data pipeline (ChatGPT / WhatsApp / notes)
├── chat.py         — Terminal chat interface
├── visualizer.py   — Real-time matplotlib window
├── persistence.py  — Save/load full brain state (.npz + .json)
├── benchmark.py    — Scaling law experiment (ADI metric)
└── .env            — GROQ_API_KEY (never committed)
```

---

## Feed It Your Personal Data

```bash
# ChatGPT export (Settings → Export data → conversations.json)
python ingest.py --chatgpt conversations.json

# WhatsApp chat export
python ingest.py --whatsapp "WhatsApp Chat.txt" --name "YourName"

# Notes / journal
python ingest.py --notes journal.md
python ingest.py --dir ~/Documents/notes/
```

After ingestion, MHI's voice responses are shaped by your actual vocabulary and memories.

---

## Research — Scaling Laws

`benchmark.py` runs a full scaling law experiment measuring the **Abstraction Density Index (ADI = L2_nodes / grid_area)** against associative recall accuracy across grid sizes 10×10 → 100×100.

```bash
python benchmark.py --quick --hard          # 3 sizes, ~3 min
python benchmark.py --hard --seeds 3        # 7 sizes, ~30 min
python benchmark.py --size 40 --hard        # debug single size
```

**Findings (2026-03-06):**
- `Corr(score, ADI) = +0.788` — spatial abstraction density predicts intelligence
- Optimal density window: ADI ≈ 0.049–0.059 (peaks at 30–40×40)
- Holographic interference phase transition at 20×20 (sharp coherence collapse)

See [`RESEARCH_FINDINGS.md`](RESEARCH_FINDINGS.md) for full analysis.

---

## The Science

| Component | Source |
|---|---|
| Gray-Scott reaction-diffusion | Pearson, 1993 |
| Turing morphogenesis | Turing, 1952 |
| Hebbian learning | Hebb, 1949 |
| Oja's stabilization rule | Oja, 1982 |
| STDP causal learning | Bi & Poo, 1998 |
| Holographic memory | Pribram, 1969 |
| Distributed cognition | Leibniz Monadology, 1714 |
| Wave harmonics | Ramanujan, ~1910s |
| Indra's Net (distributed memory) | Atharva Veda, ~1500 BCE |

---

## Architecture Principles (Never Violate)

1. **Bottom-up only.** Network designs its own structure. Never hardcode layers.
2. **Holographic memory is distributed.** Damage 80% — remaining 20% recalls everything.
3. **Oja's Rule, not pure Hebb.** `w = w + lr·y·(x - y·w)` prevents runaway excitation.
4. **STDP over correlation.** Learn causality (what fired first), not just co-occurrence.
5. **Self-signal always on.** Stochastic noise enables dreaming and background consolidation.
6. **Gray-Scott parameters are sacred.** D_U=0.20, D_V=0.05, F=0.055, k=0.062.

---

## vs. Everything Else

| Property | GPT / Claude | MHI |
|---|---|---|
| Architecture | Top-down, designed | Bottom-up, emergent |
| Training | Massive dataset, gradients | Live experience, Hebbian |
| Memory | Context window (forgotten) | Holographic, permanent |
| Structure | Fixed layers, fixed weights | Self-organizing, grows |
| Personality | Generic | Shaped by YOUR data only |
| Hardware | Requires GPU / cloud | Runs on a laptop |
| Hierarchy | Hardcoded | Emerges from chemistry |

---

## License

MIT — use it, fork it, build on it.

---

*Architecture conceived and designed by Aman.*  
*Grounded in Turing (1952), Leibniz (1714), Hebb (1949), Pribram (1969),*  
*Bi & Poo (1998), Pearson (1993), and the Atharva Veda (~1500 BCE).*
