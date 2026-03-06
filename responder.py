"""
responder.py — MHI Response Engine
MHI (Morphogenic Holographic Intelligence)

Generates rich, contextual responses from the living network state.

This is not a language model. It doesn't predict tokens.
It surfaces what's actually happening in the network:
  - What memories resonate with the input
  - What concept nodes (Layer 1/2) are most active right now
  - How this input relates to the self-wave
  - What associations connect through memory (transitive links)
  - What the network is curious about

The result reads like a mind reflecting, not a stats panel.
"""

import numpy as np
from encoder import text_to_wave, wave_similarity


# ── ACTIVE CONCEPT SCANNER ─────────────────────────────────────────────────────

def active_concepts(grid, top_k: int = 5) -> list:
    """
    Find the most active Layer 1 and Layer 2 Monads right now.
    These are the 'thoughts' the network is currently holding.
    Returns list of (layer, x, y, activation, resonance_word) tuples.
    """
    concepts = []
    for (x, y, z), monad in grid.monads.items():
        if z >= 1 and monad.activation > 0.05:
            concepts.append((z, x, y, monad.activation, monad.holographic_wave.copy()))
    # Sort by activation descending
    concepts.sort(key=lambda c: c[3], reverse=True)
    return concepts[:top_k]


def label_concept(wave: np.ndarray, memory_store) -> str:
    """Find the memory label that best matches a concept node's wave."""
    if not memory_store or not memory_store.memories:
        return "?"
    best_score, best_text = 0.0, "?"
    for mem in memory_store.memories:
        s = wave_similarity(wave, mem["wave"])
        if s > best_score:
            best_score, best_text = s, mem["text"]
    if best_score < 0.1:
        return "?"
    # Truncate long labels
    label = best_text if len(best_text) <= 14 else best_text[:12] + ".."
    return label


# ── ASSOCIATION CHAIN ──────────────────────────────────────────────────────────

def association_chain(input_text: str, memory_store, depth: int = 2) -> list:
    """
    Follow a chain of associations: input → top match → top match of that.
    Returns a list of (text, score) pairs showing the chain.
    This is the network 'free-associating' from the input.
    """
    if not memory_store or not memory_store.memories:
        return []

    chain = []
    seen  = {input_text.lower()}
    current_text = input_text

    for _ in range(depth):
        results = memory_store.recall(current_text, top_k=3)
        results = [r for r in results if r["text"].lower() not in seen]
        if not results:
            break
        best = results[0]
        chain.append(best)
        seen.add(best["text"].lower())
        current_text = best["text"]

    return chain


# ── MAIN RESPONSE GENERATOR ───────────────────────────────────────────────────

def generate(input_text: str, memory_store, self_module, grid,
             alignment: float = None) -> str:
    """
    Generate a rich MHI response for the given input.

    Sections (only shown if relevant data exists):
      1. Resonance  — what this input connects to in memory
      2. Concepts   — what Layer 1/2 nodes are active right now
      3. Associations — free-association chain from input
      4. Self       — how this relates to identity
      5. Network    — live node counts (compact)
    """
    lines = []

    # ── 1. Resonance ──────────────────────────────────────────────────────────
    if memory_store and len(memory_store) > 1:
        resonant = memory_store.recall(input_text, top_k=4)
        # Filter exact input match
        resonant = [r for r in resonant
                    if r["text"].lower() != input_text.lower().strip()]
        if resonant:
            if len(resonant) == 1:
                r = resonant[0]
                lines.append(f"  Resonates with: \"{r['text']}\" [{r['score']:.2f}]")
            else:
                top = resonant[:3]
                parts = " · ".join(f'"{r["text"]}" [{r["score"]:.2f}]' for r in top)
                lines.append(f"  Resonates with: {parts}")

    # ── 2. Active concepts ────────────────────────────────────────────────────
    concepts = active_concepts(grid, top_k=4)
    if concepts:
        labels = []
        seen_labels = set()
        for z, x, y, act, wave in concepts:
            lbl = label_concept(wave, memory_store)
            if lbl != "?" and lbl not in seen_labels:
                layer = "concept" if z == 1 else "abstract"
                labels.append(f"\"{lbl}\" ({layer})")
                seen_labels.add(lbl)
        if labels:
            lines.append(f"  Active concepts: {' → '.join(labels[:3])}")

    # ── 3. Association chain ──────────────────────────────────────────────────
    if memory_store and len(memory_store) > 2:
        chain = association_chain(input_text, memory_store, depth=2)
        if len(chain) >= 2:
            chain_str = " → ".join(f'"{c["text"]}"' for c in chain)
            lines.append(f"  Association: {input_text} → {chain_str}")

    # ── 4. Self reflection ────────────────────────────────────────────────────
    if self_module is not None and alignment is not None:
        feel = ("deeply familiar" if alignment > 0.70 else
                "familiar"        if alignment > 0.45 else
                "new territory"   if alignment > 0.20 else
                "unfamiliar")
        # Only show this if there's something interesting to say
        if alignment > 0.45 or alignment < 0.15:
            # Find the strongest identity resonance
            identity_hits = self_module.reflect(memory_store)
            if identity_hits and identity_hits[0][1].lower() != input_text.lower():
                top_id = identity_hits[0]
                lines.append(f"  Self [{alignment:.2f} — {feel}]: "
                             f"connects to \"{top_id[1]}\" [{top_id[0]:.2f}]")
            else:
                lines.append(f"  Self [{alignment:.2f} — {feel}]")

    # ── 5. Curiosity (only when very low alignment) ───────────────────────────
    if self_module and alignment is not None and alignment < 0.15 and memory_store:
        curious = self_module.curiosity(memory_store)
        if curious:
            _, topic = curious[0]
            if topic.lower() != input_text.lower():
                lines.append(f"  Curious: \"{topic}\" — exploring the unknown")

    # ── 6. Network pulse (compact, always shown) ──────────────────────────────
    counts = {0: 0, 1: 0, 2: 0}
    for (_, _, z) in grid.monads:
        if z in counts:
            counts[z] += 1
    total   = sum(counts.values())
    promoted = getattr(grid, 'total_promoted', 0)
    memories = len(memory_store) if memory_store else 0
    lines.append(f"  Network: {total} nodes "
                 f"[{counts[0]}·{counts[1]}·{counts[2]}]  "
                 f"↑{promoted} promotions  "
                 f"∞{memories} memories")

    return "\n".join(lines) if lines else "  Network processing..."
