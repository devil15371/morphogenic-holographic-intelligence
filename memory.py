"""
memory.py — Holographic Memory Store
MHI (Morphogenic Holographic Intelligence)

Stores everything the network has processed as wave patterns.
Recall works by resonance — send a query wave, get back the
closest matching memory. No database. No index. Pure wave math.

This is Karl Pribram's holographic brain theory (1969) implemented.
"""

import numpy as np
from encoder import text_to_wave, wave_similarity, WAVE_DIM


class MemoryStore:
    def __init__(self):
        # Each memory: {"text": str, "wave": ndarray, "strength": float, "recall_count": int}
        self.memories: list = []
        self.composite_wave = np.zeros(WAVE_DIM)  # sum of all waves = the "mind"

    # ── STORE ──────────────────────────────────────────────────────────────────
    def store(self, text: str, activation_strength: float = 1.0):
        """
        Encode text as a wave and store it.
        Higher activation_strength = stronger memory imprint.
        Called automatically when text is injected into the grid.
        """
        wave = text_to_wave(text)

        # Check if this memory already exists (strengthen it instead of duplicating)
        for mem in self.memories:
            if wave_similarity(mem["wave"], wave) > 0.92:
                mem["strength"] = min(2.0, mem["strength"] + 0.3 * activation_strength)
                mem["recall_count"] += 1
                self._update_composite()
                return

        self.memories.append({
            "text":         text,
            "wave":         wave,
            "strength":     activation_strength,
            "recall_count": 0,
            "timestamp":    len(self.memories),
        })

        self._update_composite()

    def _update_composite(self):
        """Rebuild the composite 'mind wave' from all memories."""
        if not self.memories:
            self.composite_wave = np.zeros(WAVE_DIM)
            return
        total = np.zeros(WAVE_DIM)
        for mem in self.memories:
            total += mem["wave"] * mem["strength"]
        norm = np.linalg.norm(total)
        self.composite_wave = total / norm if norm > 1e-8 else total

    # ── RECALL ─────────────────────────────────────────────────────────────────
    def recall(self, query: str, top_k: int = 3) -> list:
        """
        Given a query string, find the most resonant memories.
        Returns top_k matches sorted by similarity score.

        This is pure wave resonance — no keyword matching, no database lookup.
        Similar concepts resonate even if the exact words differ.
        """
        if not self.memories:
            return []

        query_wave = text_to_wave(query)

        scored = []
        for mem in self.memories:
            score = wave_similarity(query_wave, mem["wave"])
            # Boost score for frequently recalled memories (like human familiarity)
            score *= (1.0 + 0.1 * mem["recall_count"])
            scored.append((score, mem))

        scored.sort(key=lambda x: x[0], reverse=True)

        results = []
        for score, mem in scored[:top_k]:
            if score > 0.1:   # minimum resonance threshold
                results.append({
                    "text":    mem["text"],
                    "score":   round(score, 3),
                    "recalls": mem["recall_count"],
                })

        return results

    def recall_from_wave(self, query_wave: np.ndarray, top_k: int = 3) -> list:
        """Same as recall() but takes a raw wave vector (used by Monad system)."""
        scored = []
        for mem in self.memories:
            score = wave_similarity(query_wave, mem["wave"])
            scored.append((score, mem))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {"text": m["text"], "score": round(s, 3)}
            for s, m in scored[:top_k] if s > 0.1
        ]

    # ── INTROSPECT ─────────────────────────────────────────────────────────────
    def strongest_memories(self, n: int = 5) -> list:
        """Return the n strongest memories — what the system 'thinks about most'."""
        sorted_mems = sorted(self.memories, key=lambda m: m["strength"], reverse=True)
        return [{"text": m["text"], "strength": round(m["strength"], 3)}
                for m in sorted_mems[:n]]

    def summary(self) -> str:
        count = len(self.memories)
        if count == 0:
            return "Memory is empty."
        top = self.strongest_memories(3)
        top_str = ", ".join(f'"{m["text"]}"' for m in top)
        return f"{count} memories stored. Strongest: {top_str}"

    def __len__(self):
        return len(self.memories)
