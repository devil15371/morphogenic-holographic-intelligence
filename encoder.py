"""
encoder.py — Text → Wave Converter
MHI (Morphogenic Holographic Intelligence)

Converts any text input into a 16-dimensional wave vector
that can be injected into the chemical grid as a holographic signal.

The encoding is designed so that:
  - Similar words produce similar wave patterns (semantic proximity)
  - Different words produce different interference patterns
  - The same word always produces the same wave (deterministic)

This is how the network "reads" — not tokens, not embeddings,
but wave patterns that diffuse through living chemistry.
"""

import numpy as np
import hashlib


WAVE_DIM = 16   # Must match monad.py WAVE_DIM


def text_to_wave(text: str) -> np.ndarray:
    """
    Convert a string into a 16-dim normalized wave vector.

    Method: character n-gram frequency decomposition.
    Each unique n-gram contributes a sine wave at a specific frequency.
    Semantically similar text → overlapping n-grams → similar waves.

    This is fast, deterministic, requires no model or internet.
    """
    text = text.lower().strip()
    if not text:
        return np.zeros(WAVE_DIM)

    wave = np.zeros(WAVE_DIM)

    # --- Layer 1: character unigrams (basic letter content) ---
    for i, ch in enumerate(text):
        val = ord(ch) / 128.0
        freq_idx = ord(ch) % WAVE_DIM
        wave[freq_idx] += np.sin(val * np.pi * (i + 1))

    # --- Layer 2: bigrams (letter pairs — captures structure) ---
    for i in range(len(text) - 1):
        bigram = text[i:i+2]
        h = int(hashlib.md5(bigram.encode()).hexdigest(), 16)
        idx = h % WAVE_DIM
        wave[idx] += np.cos(h / 1e15 * np.pi)

    # --- Layer 3: trigrams (word fragments — captures meaning) ---
    for i in range(len(text) - 2):
        trigram = text[i:i+3]
        h = int(hashlib.md5(trigram.encode()).hexdigest(), 16)
        idx1 = h % WAVE_DIM
        idx2 = (h // WAVE_DIM) % WAVE_DIM
        wave[idx1] += 0.5 * np.sin(h / 1e15 * np.pi * 2)
        wave[idx2] += 0.5 * np.cos(h / 1e15 * np.pi * 2)

    # Normalize to unit vector — the "direction" is what matters, not magnitude
    norm = np.linalg.norm(wave)
    if norm > 1e-8:
        wave /= norm

    return wave


def wave_similarity(wave_a: np.ndarray, wave_b: np.ndarray) -> float:
    """
    Cosine similarity between two wave vectors.
    1.0 = identical, 0.0 = unrelated, -1.0 = opposite.
    Used by the memory recall system.
    """
    na = np.linalg.norm(wave_a)
    nb = np.linalg.norm(wave_b)
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(wave_a, wave_b) / (na * nb))


def words_to_injection_points(text: str, grid_w: int, grid_h: int) -> list:
    """
    Split text into words, map each word to a spatial injection point.
    Different words inject at different grid locations — so the network
    builds a spatial map of concepts over time.

    Returns: list of (x, y, wave, word) tuples
    """
    words = text.lower().split()
    if not words:
        return []

    points = []
    for i, word in enumerate(words):
        wave = text_to_wave(word)

        # Map word to grid position deterministically
        h = int(hashlib.md5(word.encode()).hexdigest(), 16)
        x = int((h % 1000) / 1000 * (grid_w - 20)) + 10
        y = int(((h // 1000) % 1000) / 1000 * (grid_h - 20)) + 10

        points.append((x, y, wave, word))

    return points


# ── Quick test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_words = ["hello", "world", "intelligence", "mind", "pattern", "hello"]

    print("Word → Wave encoding test")
    print("=" * 50)
    waves = {}
    for word in test_words:
        w = text_to_wave(word)
        waves[word] = w
        print(f"  {word:20s} → [{', '.join(f'{v:.3f}' for v in w[:4])}...]")

    print("\nSimilarity matrix (should show 'hello'='hello'=1.0):")
    unique = list(dict.fromkeys(test_words))
    for w1 in unique:
        for w2 in unique:
            sim = wave_similarity(waves[w1], waves[w2])
            print(f"  {w1:15s} ↔ {w2:15s} : {sim:.3f}")
