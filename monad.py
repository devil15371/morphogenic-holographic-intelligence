"""
monad.py — The Physics Layer
MHI (Morphogenic Holographic Intelligence)

Each Monad is a Leibniz-style unit: self-contained, spatially positioned,
biologically grounded. Implements:
  - Oja's Rule (stable Hebbian learning)
  - STDP (causality / temporal learning)
  - Homeostatic fatigue (prevents runaway activation)
  - Stochastic self-signal (spontaneous thought / machine dreaming)
"""

import numpy as np


class Monad:
    def __init__(self, x: int, y: int, z: int = 0):
        # Spatial position in the 3D grid (x, y = plane, z = abstraction layer)
        self.position = np.array([x, y, z], dtype=float)
        self.x, self.y, self.z = x, y, z

        # --- Core State ---
        self.activation = 0.0          # Current firing strength
        self.signal_A = 0.0            # Excitatory chemical (fast, short-range)
        self.signal_B = 0.0            # Inhibitory chemical (slow, long-range)
        self.fatigue = 0.0             # Homeostatic resistance
        self.last_fire_time = -999.0   # For STDP timing

        # --- Memory ---
        self.connections = {}          # {neighbor_monad: weight}
        self.holographic_wave = np.zeros(16)  # This node's piece of the memory wave

        # --- Identity ---
        self.age = 0                   # Timesteps alive
        self.alive = True

    # ------------------------------------------------------------------ #
    #  SELF-SIGNAL: Stochastic noise — the system thinks even in silence  #
    # ------------------------------------------------------------------ #
    def self_generate(self, noise_scale: float = 0.008):
        """
        Biological basis: stochastic ion channel noise.
        This prevents flatline and enables background memory consolidation
        (machine dreaming when there is no external input).
        """
        self.signal_A += np.random.normal(0, noise_scale)
        self.signal_A = max(0.0, self.signal_A)  # signals can't go negative

    # ------------------------------------------------------------------ #
    #  ACTIVATION: Fire or rest, with homeostatic fatigue                 #
    # ------------------------------------------------------------------ #
    def compute_activation(self, current_time: float):
        raw = self.signal_A - self.signal_B - self.fatigue
        self.activation = max(0.0, np.tanh(raw))  # bounded 0–1

        if self.activation > 0.5:
            self.last_fire_time = current_time
            self.fatigue = min(1.0, self.fatigue + 0.05)   # tire out
        else:
            self.fatigue = max(0.0, self.fatigue - 0.01)   # recover slowly

        self.age += 1

    # ------------------------------------------------------------------ #
    #  OJA'S RULE: Stable Hebbian learning (won't explode)               #
    # ------------------------------------------------------------------ #
    def oja_update(self, neighbor, learning_rate: float = 0.01):
        """
        Classic Hebb: strengthen connections that fire together.
        Oja's correction: subtract a decay term to keep weights bounded.
        """
        weight = self.connections.get(id(neighbor), 0.1)
        y = self.activation
        x = neighbor.activation

        new_weight = weight + learning_rate * y * (x - y * weight)
        self.connections[id(neighbor)] = float(np.clip(new_weight, -1.0, 1.0))

    # ------------------------------------------------------------------ #
    #  STDP: Spike-Timing Dependent Plasticity — causality arrow of time  #
    # ------------------------------------------------------------------ #
    def stdp_update(self, neighbor, current_time: float,
                    A_plus: float = 0.02, A_minus: float = 0.015,
                    tau_plus: float = 20.0, tau_minus: float = 20.0):
        """
        If this Monad fired BEFORE neighbor → connection strengthens (causality)
        If this Monad fired AFTER neighbor  → connection weakens
        This gives the network a sense of what CAUSES what.
        """
        delta_t = self.last_fire_time - neighbor.last_fire_time
        weight = self.connections.get(id(neighbor), 0.1)

        if delta_t > 0:   # self fired first → causal
            dw = A_plus * np.exp(-delta_t / tau_plus)
        else:             # self fired after → anti-causal
            dw = -A_minus * np.exp(delta_t / tau_minus)

        new_weight = weight + dw
        self.connections[id(neighbor)] = float(np.clip(new_weight, -1.0, 1.0))

    # ------------------------------------------------------------------ #
    #  HOLOGRAPHIC MEMORY: This node's wave contribution                  #
    # ------------------------------------------------------------------ #
    def encode_memory(self, input_signal: np.ndarray, strength: float = 0.1):
        """
        Each input creates a wave pattern across this node's memory vector.
        Memories are distributed — every node holds a piece of everything.
        """
        if len(input_signal) == len(self.holographic_wave):
            self.holographic_wave += strength * self.activation * input_signal
            # Normalize to prevent saturation
            norm = np.linalg.norm(self.holographic_wave)
            if norm > 1.0:
                self.holographic_wave /= norm

    def recall_memory(self, query: np.ndarray) -> float:
        """
        Resonance score: how strongly does this query match this node's wave?
        High score = this node participates strongly in this memory.
        """
        if np.linalg.norm(self.holographic_wave) == 0:
            return 0.0
        return float(np.dot(self.holographic_wave, query) /
                     (np.linalg.norm(self.holographic_wave) * np.linalg.norm(query) + 1e-8))

    # ------------------------------------------------------------------ #
    #  LIFECYCLE                                                           #
    # ------------------------------------------------------------------ #
    def should_die(self, death_threshold: float = 0.02, min_age: int = 30) -> bool:
        return self.age > min_age and self.activation < death_threshold

    def __repr__(self):
        return (f"Monad(pos=({self.x},{self.y},{self.z}) "
                f"act={self.activation:.3f} age={self.age})")
