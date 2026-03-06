"""
grid.py — The Environment Layer
MHI (Morphogenic Holographic Intelligence)

Manages the spatial grid of Monads. Implements:
  - Turing's Reaction-Diffusion (Laplacian diffusion via NumPy matrices)
  - Probabilistic birth/death thresholds based on chemical gradients
  - Z-axis abstraction: when Layer 0 clusters stabilize, Layer 1 nodes are born
  - Signal injection (drop a "stone" in the pond)
  - Ramanujan/Attractor layer (noisy wave snapping)
"""

import numpy as np
from monad import Monad


class Grid:
    def __init__(self, width: int = 60, height: int = 60, max_layers: int = 3):
        self.width = width
        self.height = height
        self.max_layers = max_layers
        self.time = 0.0

        # NumPy grids for vectorized diffusion
        self.grid_A = np.zeros((max_layers, height, width))  # Excitatory field
        self.grid_B = np.zeros((max_layers, height, width))  # Inhibitory field
        self.grid_activation = np.zeros((max_layers, height, width))

        # Gray-Scott reaction-diffusion (Pearson 1993 — proven stable parameters)
        # U = food/substrate (grid_A), starts at 1.0 everywhere
        # V = product/catalyst (grid_B), starts near 0, grows in Turing spots
        self.D_U = 0.20    # food diffuses moderately
        self.D_V = 0.05    # product diffuses slowly (stays local → spots form)
        self.F   = 0.055   # feed rate  (replenishes food)
        self.k   = 0.062   # kill rate  (removes product)

        # Birth/death thresholds — keyed to V (product) levels
        self.BIRTH_V_THRESH  = 0.10    # V must exceed this for node to be born
        self.BIRTH_PROB      = 0.12    # 12% chance per eligible cell per tick
        self.MAX_BIRTHS      = 20      # cap births per tick
        self.DEATH_V_THRESH  = 0.04    # node dies if local V drops below this
        self.DEATH_ACT_THRESH= 0.03    # node also dies if activation too low for too long
        self.DEATH_MIN_AGE   = 20      # minimum age before starvation death

        # Z-axis promotion — radius scales with grid size so large grids
        # don't become too sparse for L2 formation (like cortex density)
        self.CLUSTER_RADIUS  = max(5, self.width // 10)
        self.CLUSTER_MIN     = 3
        self.FIRE_THRESHOLD  = 0.08

        # Monad registry: (x, y, z) → Monad object
        self.monads: dict = {}

        # Lifetime stats
        self.total_born     = 0
        self.total_died     = 0
        self.total_promoted = 0

        # Seed the initial 50 nodes at Layer 0 center
        self._seed_initial_monads(n=50)

    # ------------------------------------------------------------------ #
    #  SEEDING                                                             #
    # ------------------------------------------------------------------ #
    def _seed_initial_monads(self, n: int = 50):
        """Place n Monads near the center of Layer 0.
        Gray-Scott: food U starts at 1.0 everywhere; product V starts near 0.
        Small V perturbation at seed positions gives Gray-Scott something to grow from.
        """
        # Food fills the whole grid
        self.grid_A[0] = 1.0

        cx, cy = self.width // 2, self.height // 2
        placed = 0
        while placed < n:
            x = cx + np.random.randint(-7, 8)
            y = cy + np.random.randint(-7, 8)
            x = int(np.clip(x, 1, self.width - 2))
            y = int(np.clip(y, 1, self.height - 2))
            key = (x, y, 0)
            if key not in self.monads:
                self.monads[key] = Monad(x, y, z=0)
                self.grid_activation[0, y, x] = np.random.uniform(0.02, 0.08)
                # Small V perturbation — seed for Gray-Scott pattern to grow from
                self.grid_B[0, y, x] = np.random.uniform(0.20, 0.30)
                placed += 1
        print(f"[Grid] Seeded {n} Monads at Layer 0.")

    # ------------------------------------------------------------------ #
    #  SIGNAL INJECTION — drop a stone in the pond                        #
    # ------------------------------------------------------------------ #
    def inject_signal(self, x: int, y: int, z: int = 0,
                      strength: float = 0.50, radius: float = 5.0):
        """
        Gray-Scott injection: drop a pulse of product V at (x, y).
        Also reduce food U locally (V consumes U on contact).
        This seeds a new Turing spot that grows outward — the 'stone in the pond'.
        """
        sigma = radius / 2.0
        for dy in range(-int(radius) - 2, int(radius) + 3):
            for dx in range(-int(radius) - 2, int(radius) + 3):
                dist = np.sqrt(dx**2 + dy**2)
                if dist <= radius + 1:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < self.width and 0 <= ny < self.height:
                        g = np.exp(-(dist**2) / (2 * sigma**2))
                        # Inject product V (grid_B); deplete food U (grid_A)
                        self.grid_B[z, ny, nx] = np.clip(
                            self.grid_B[z, ny, nx] + strength * g, 0.0, 1.0)
                        self.grid_A[z, ny, nx] = np.clip(
                            self.grid_A[z, ny, nx] - strength * 0.5 * g, 0.0, 1.0)

    # ------------------------------------------------------------------ #
    #  TURING DIFFUSION — vectorized Laplacian via NumPy                  #
    # ------------------------------------------------------------------ #
    def _laplacian(self, field: np.ndarray) -> np.ndarray:
        """
        Discrete Laplacian: ∇²f at each point = sum of neighbors - 4 * self
        This is the spatial second derivative — the engine of Turing's pattern formation.
        """
        lap = np.zeros_like(field)
        # All slices operate on the interior [1:-1, 1:-1] so shapes always match
        center = field[:, 1:-1, 1:-1]
        lap[:, 1:-1, 1:-1] = (
            field[:, 2:,   1:-1] +   # south neighbor  (height axis +1)
            field[:, :-2,  1:-1] +   # north neighbor  (height axis -1)
            field[:, 1:-1, 2:]   +   # east  neighbor  (width  axis +1)
            field[:, 1:-1, :-2]  -   # west  neighbor  (width  axis -1)
            4 * center
        )
        return lap

    def diffuse(self, dt: float = 0.1):
        """
        Gray-Scott reaction-diffusion — Layer 0 only.
          U = food   (grid_A): dU/dt = D_U*∇²U  -  U·V²  +  F·(1-U)
          V = product (grid_B): dV/dt = D_V*∇²V  +  U·V²  -  (F+k)·V
        Layers 1 and 2 are conceptual — no chemistry, no diffusion.
        """
        U = self.grid_A[0]
        V = self.grid_B[0]

        # 2-D Laplacian (interior only, zero-flux boundaries)
        lap_U = np.zeros_like(U)
        lap_V = np.zeros_like(V)
        lap_U[1:-1, 1:-1] = (U[2:,  1:-1] + U[:-2, 1:-1] +
                              U[1:-1, 2:]  + U[1:-1, :-2] -
                              4 * U[1:-1, 1:-1])
        lap_V[1:-1, 1:-1] = (V[2:,  1:-1] + V[:-2, 1:-1] +
                              V[1:-1, 2:]  + V[1:-1, :-2] -
                              4 * V[1:-1, 1:-1])

        # Gray-Scott reaction terms
        UVV = U * V * V          # the autocatalytic term
        reaction_U = -UVV + self.F * (1.0 - U)
        reaction_V =  UVV - (self.F + self.k) * V

        self.grid_A[0] = np.clip(U + dt * (self.D_U * lap_U + reaction_U), 0.0, 1.0)
        self.grid_B[0] = np.clip(V + dt * (self.D_V * lap_V + reaction_V), 0.0, 1.0)

    # ------------------------------------------------------------------ #
    #  BIRTH & DEATH                                                       #
    # ------------------------------------------------------------------ #
    def birth_death_cycle(self):
        """
        Gray-Scott birth/death:
          Birth  — where V (product) > BIRTH_V_THRESH and cell is empty
          Death  — where V drops below DEATH_V_THRESH (product starved)
                   OR activation is too low for too long (starvation)
        """
        born, died = 0, 0

        # --- Birth sweep (Layer 0 only, keyed to V=product) ---
        V = self.grid_B[0]
        fertile = V > self.BIRTH_V_THRESH

        birth_candidates = []
        for y in range(1, self.height - 1):
            for x in range(1, self.width - 1):
                key = (x, y, 0)
                if fertile[y, x] and key not in self.monads:
                    birth_candidates.append((x, y))

        np.random.shuffle(birth_candidates)
        for (x, y) in birth_candidates:
            if born >= self.MAX_BIRTHS:
                break
            if np.random.random() < self.BIRTH_PROB:
                key = (x, y, 0)
                self.monads[key] = Monad(x, y, z=0)
                born += 1

        # --- Death sweep (all layers) ---
        dead_keys = []
        for key, monad in self.monads.items():
            x, y, z = key
            monad.self_generate()
            monad.compute_activation(self.time)
            self.grid_activation[z, y, x] = monad.activation

            if z == 0:
                # Layer 0: dies if local V (product) drops — chemistry pulled away
                local_V = self.grid_B[0, y, x]
                if local_V < self.DEATH_V_THRESH and monad.age > self.DEATH_MIN_AGE:
                    dead_keys.append(key)
                    died += 1
                    continue
            # All layers: die if chronically inactive (scaled by layer)
            if (monad.age > self.DEATH_MIN_AGE * (1 + z * 5)
                    and monad.activation < self.DEATH_ACT_THRESH):
                dead_keys.append(key)
                died += 1

        for key in dead_keys:
            del self.monads[key]

        self.total_born += born
        self.total_died += died
        return born, died

    # ------------------------------------------------------------------ #
    #  Z-AXIS ABSTRACTION — Layer 0 clusters birth Layer 1 nodes          #
    # ------------------------------------------------------------------ #
    def promote_abstractions(self, layer: int = 0):
        """
        Scan Layer `layer`. Find clusters where CLUSTER_MIN+ Monads are highly active.
        At the centroid of each cluster, birth a new Monad on Layer (layer+1).
        That Monad represents the abstracted pattern — fully emergent.
        """
        if layer + 1 >= self.max_layers:
            return 0

        promoted = 0
        visited = set()

        for (x, y, z), monad in list(self.monads.items()):
            if z != layer or monad.activation < self.FIRE_THRESHOLD:
                continue
            if (x, y) in visited:
                continue

            cluster_members = []
            for (nx, ny, nz), nm in self.monads.items():
                if nz != layer:
                    continue
                if (abs(nx - x) <= self.CLUSTER_RADIUS and
                        abs(ny - y) <= self.CLUSTER_RADIUS and
                        nm.activation >= self.FIRE_THRESHOLD):
                    cluster_members.append((nx, ny))
                    visited.add((nx, ny))

            if len(cluster_members) >= self.CLUSTER_MIN:
                cx = int(np.mean([m[0] for m in cluster_members]))
                cy = int(np.mean([m[1] for m in cluster_members]))
                new_key = (cx, cy, layer + 1)
                if new_key not in self.monads:
                    self.monads[new_key] = Monad(cx, cy, z=layer + 1)
                    promoted += 1

        self.total_promoted += promoted
        return promoted

    # ------------------------------------------------------------------ #
    #  RAMANUJAN ATTRACTOR — snap noisy waves to clean harmonics          #
    # ------------------------------------------------------------------ #
    def ramanujan_snap(self, noise_threshold: float = 0.3):
        snapped = 0
        for monad in self.monads.values():
            wave = monad.holographic_wave
            if np.linalg.norm(wave) < 0.01:
                continue
            coherence = np.max(np.abs(wave)) / (np.linalg.norm(wave) + 1e-8)
            if coherence < noise_threshold:
                fft = np.fft.rfft(wave)
                dominant_idx = np.argmax(np.abs(fft))
                clean = np.zeros_like(fft, dtype=complex)
                clean[dominant_idx] = fft[dominant_idx]
                monad.holographic_wave = np.fft.irfft(clean, n=len(wave))
                snapped += 1
        return snapped

    # ------------------------------------------------------------------ #
    #  HEBBIAN WIRING — connect nearby active Monads                      #
    # ------------------------------------------------------------------ #
    def wire_neighbors(self, connect_radius: float = 4.0):
        """Connect Monads that are spatially close and co-active."""
        monad_list = list(self.monads.values())
        for i, m1 in enumerate(monad_list):
            if m1.activation < 0.3:
                continue
            for m2 in monad_list[i+1:]:
                if m2.activation < 0.3:
                    continue
                dist = np.linalg.norm(m1.position - m2.position)
                if dist <= connect_radius:
                    m1.oja_update(m2)
                    m2.oja_update(m1)
                    m1.stdp_update(m2, self.time)

    # ------------------------------------------------------------------ #
    #  MASTER TICK                                                         #
    # ------------------------------------------------------------------ #
    def step(self, dt: float = 0.1):
        """One full timestep of the MHI system."""
        self.diffuse(dt)
        born, died = self.birth_death_cycle()
        self.wire_neighbors()
        promoted  = self.promote_abstractions(layer=0)   # L0 clusters → L1 orange
        promoted += self.promote_abstractions(layer=1)   # L1 clusters → L2 red
        self.ramanujan_snap()
        self.time += dt

        layer_counts = {0: 0, 1: 0, 2: 0}
        for (x, y, z) in self.monads:
            if z in layer_counts:
                layer_counts[z] += 1

        return {
            "time":     round(self.time, 2),
            "monads":   len(self.monads),
            "L0":       layer_counts[0],
            "L1":       layer_counts[1],
            "L2":       layer_counts[2],
            "born":     born,
            "died":     died,
            "promoted": promoted,
        }

    def get_state(self):
        """Return arrays for visualization."""
        if not self.monads:
            return np.empty((0, 3)), np.array([])
        positions   = np.array([[m.x, m.y, m.z] for m in self.monads.values()])
        activations = np.array([m.activation      for m in self.monads.values()])
        return positions, activations

    # ------------------------------------------------------------------ #
    #  TEXT INPUT — encode a string and inject it into the network        #
    # ------------------------------------------------------------------ #
    def process_text(self, text: str, memory_store=None,
                     encode_radius: float = 8.0) -> np.ndarray:
        """
        The bridge between language and the living network.

        Uses words_to_injection_points so each word injects at its own
        deterministic spatial position — the network builds a spatial map
        of concepts over time (same word → same location, every time).

        1. Each word → 16-dim wave + (x, y) grid position
        2. Chemical signal injected at that position
        3. Nearby Monads encode the wave into holographic memory
        4. Optional MemoryStore updated for recall

        Returns the wave of the full text.
        """
        from encoder import text_to_wave, words_to_injection_points

        full_wave = text_to_wave(text)
        points = words_to_injection_points(text, self.width, self.height)

        total_encoded = 0
        for (x, y, wave, word) in points:
            # Chemical injection at this word's spatial address
            self.inject_signal(x, y)

            # Holographic encoding into nearby Monads
            for key, monad in self.monads.items():
                mx, my, mz = key
                dist = np.sqrt((mx - x) ** 2 + (my - y) ** 2)
                if dist <= encode_radius:
                    strength = 0.2 * np.exp(-dist / (encode_radius / 2.5))
                    monad.encode_memory(wave, strength=strength)
                    total_encoded += 1

        # Optional memory store update
        if memory_store is not None:
            memory_store.store(text, activation_strength=1.0)
            for word in text.lower().split():
                if len(word) > 2:
                    memory_store.store(word, activation_strength=0.6)

        print(f"[MHI] '{text}' → {len(points)} word(s), {total_encoded} Monad encodings")
        return full_wave

