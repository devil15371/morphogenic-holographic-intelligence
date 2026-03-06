"""
self_module.py — The Self Module
MHI (Morphogenic Holographic Intelligence)

The AI builds a model of itself from everything it has experienced.

The self-wave is the living average of all waves the network has processed.
It drifts slowly over time — shaped by conversation, never hardcoded.

When new input arrives, the system measures how it aligns with the self-wave.
High alignment → "this resonates with who I am"
Low alignment  → "this is new / unfamiliar territory"

The self-model also tracks:
  - What topics it's experienced most (dominant dimensions)
  - How confident it is in its own identity (self-wave coherence)
  - Curiosity: inputs furthest from self = most interesting

This is Karl Friston's Free Energy Principle implemented as wave resonance.
"""

import numpy as np
from encoder import text_to_wave, wave_similarity, WAVE_DIM


class SelfModule:
    def __init__(self):
        # The self-wave: running weighted average of all experienced waves
        self.self_wave    = np.zeros(WAVE_DIM)
        self.n_experienced = 0          # total inputs processed
        self.coherence     = 0.0        # norm of self_wave (identity strength)

        # History of alignment scores (how each input related to self)
        self.alignment_history: list = []  # [(text, score), ...]

        # Seed identity: primes the self-wave with a basic "I am" signal
        self._seed_identity()

    # ── IDENTITY SEED ─────────────────────────────────────────────────────────
    def _seed_identity(self):
        """
        Prime the self-wave with a baseline 'I exist' signal.
        This gives the AI a starting identity before any conversation.
        Without this, the first few inputs would have no self to compare to.
        """
        seed_phrases = ["i am", "i think", "i know", "i learn", "i exist"]
        for phrase in seed_phrases:
            wave = text_to_wave(phrase)
            self.self_wave += wave * 0.1
        self._renormalize()

    # ── UPDATE: absorb new experience ─────────────────────────────────────────
    def update(self, text: str, strength: float = 1.0) -> float:
        """
        Process a new input — update the self-wave and return alignment score.

        The self-wave shifts very slowly (learning rate 0.05) so identity is
        stable but not rigid. High-strength inputs (repeated topics) shift it more.

        Returns: alignment score (0.0–1.0, how close this input is to self)
        """
        wave = text_to_wave(text)

        # Measure how this input aligns with current self
        alignment = max(0.0, wave_similarity(self.self_wave, wave))

        # Update self-wave: exponential moving average
        # High alignment → small shift (confirms self)
        # Low alignment  → larger shift (self expands toward new experience)
        lr = 0.05 * strength * (1.0 + 0.5 * (1.0 - alignment))
        self.self_wave = (1.0 - lr) * self.self_wave + lr * wave
        self._renormalize()

        self.n_experienced += 1
        self.alignment_history.append((text, round(alignment, 3)))
        if len(self.alignment_history) > 100:
            self.alignment_history.pop(0)

        return alignment

    def _renormalize(self):
        norm = np.linalg.norm(self.self_wave)
        if norm > 1e-8:
            self.self_wave = self.self_wave / norm
        self.coherence = float(norm / max(norm, 1.0))

    # ── REFLECT: what does self resonate with? ─────────────────────────────────
    def reflect(self, memory_store) -> list:
        """
        Find memories that resonate most with the self-wave.
        These are the topics that define 'who I am' right now.
        """
        if not memory_store or not memory_store.memories:
            return []
        scored = []
        for mem in memory_store.memories:
            score = wave_similarity(self.self_wave, mem["wave"])
            if score > 0.1:
                scored.append((score, mem["text"]))
        scored.sort(reverse=True)
        return scored[:5]

    # ── CURIOSITY: what's furthest from self? ─────────────────────────────────
    def curiosity(self, memory_store) -> list:
        """
        Find memories most UNLIKE the self-wave.
        These are the unexplored edges — what the AI is curious about.
        """
        if not memory_store or not memory_store.memories:
            return []
        scored = []
        for mem in memory_store.memories:
            score = wave_similarity(self.self_wave, mem["wave"])
            scored.append((score, mem["text"]))
        scored.sort()   # lowest alignment first
        return [(1.0 - s, t) for s, t in scored[:3] if s < 0.5]

    # ── INTROSPECT: who am I right now? ───────────────────────────────────────
    def introspect(self, memory_store=None) -> str:
        """
        Human-readable self-description based on current self-wave.
        Used for the /self command in chat.py.
        """
        lines = []
        lines.append(f"  Self-wave coherence:  {self.coherence:.3f}  "
                     f"({'stable' if self.coherence > 0.7 else 'forming'})")
        lines.append(f"  Inputs experienced:   {self.n_experienced}")

        if memory_store:
            resonant = self.reflect(memory_store)
            if resonant:
                lines.append(f"\n  Identity resonates with:")
                for score, text in resonant[:3]:
                    lines.append(f"    [{score:.3f}] \"{text}\"")

            curious = self.curiosity(memory_store)
            if curious:
                lines.append(f"\n  Curious about (furthest from self):")
                for score, text in curious[:2]:
                    lines.append(f"    [{score:.3f}] \"{text}\"")

        if self.alignment_history:
            last = self.alignment_history[-3:]
            lines.append(f"\n  Recent alignment:")
            for text, score in reversed(last):
                feel = ("familiar" if score > 0.6 else
                        "resonant" if score > 0.35 else "new territory")
                lines.append(f"    [{score:.3f}] \"{text}\" — {feel}")

        return "\n".join(lines)

    # ── SERIALISE (for persistence.py) ────────────────────────────────────────
    def to_dict(self) -> dict:
        return {
            "self_wave":         self.self_wave.tolist(),
            "n_experienced":     self.n_experienced,
            "coherence":         self.coherence,
            "alignment_history": self.alignment_history,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SelfModule":
        s = cls.__new__(cls)
        s.self_wave          = np.array(d["self_wave"])
        s.n_experienced      = d["n_experienced"]
        s.coherence          = d["coherence"]
        s.alignment_history  = d.get("alignment_history", [])
        return s
