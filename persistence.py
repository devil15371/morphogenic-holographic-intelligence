"""
persistence.py — Save / Load Grid State
MHI (Morphogenic Holographic Intelligence)

Saves the full network state so it can grow continuously across sessions.

Format:
  <name>.npz   — numpy arrays: chemical fields A, B, activation grid
  <name>.json  — grid metadata + all Monad states

Connections are NOT saved (they reform via Hebb's rule within a few ticks).
Everything else is preserved: the Turing pattern, Monad positions, ages,
holographic waves — the network remembers what it experienced.
"""

import numpy as np
import json
import os
from datetime import datetime


DEFAULT_PATH = "mhi_save"


# ── SAVE ───────────────────────────────────────────────────────────────────────

def save(grid, memory_store=None, path: str = DEFAULT_PATH, self_module=None):
    """
    Save the full grid state to <path>.npz and <path>.json.
    Optionally saves the MemoryStore alongside.
    """
    # ── 1. Numpy arrays (.npz) ─────────────────────────────────────────────────
    npz_path = path + ".npz"
    np.savez_compressed(
        npz_path,
        grid_A          = grid.grid_A,
        grid_B          = grid.grid_B,
        grid_activation = grid.grid_activation,
    )

    # ── 2. Grid metadata + Monad objects (.json) ───────────────────────────────
    monad_list = []
    for (x, y, z), monad in grid.monads.items():
        monad_list.append({
            "x":               monad.x,
            "y":               monad.y,
            "z":               monad.z,
            "activation":      float(monad.activation),
            "signal_A":        float(monad.signal_A),
            "signal_B":        float(monad.signal_B),
            "fatigue":         float(monad.fatigue),
            "last_fire_time":  float(monad.last_fire_time),
            "age":             int(monad.age),
            "holographic_wave": monad.holographic_wave.tolist(),
        })

    metadata = {
        "saved_at":      datetime.now().isoformat(),
        "width":         grid.width,
        "height":        grid.height,
        "max_layers":    grid.max_layers,
        "time":          float(grid.time),
        "total_born":    int(grid.total_born),
        "total_died":    int(grid.total_died),
        "total_promoted":int(grid.total_promoted),
        "monads":        monad_list,
    }

    # ── 4. Self Module (optional) ──────────────────────────────────────────────
    if self_module is not None:
        metadata["self_module"] = self_module.to_dict()

    # ── 5. Memory store (optional) ─────────────────────────────────────────────
    if memory_store is not None:
        memories = []
        for mem in memory_store.memories:
            memories.append({
                "text":         mem["text"],
                "wave":         mem["wave"].tolist(),
                "strength":     float(mem["strength"]),
                "recall_count": int(mem["recall_count"]),
                "timestamp":    int(mem["timestamp"]),
            })
        metadata["memory_store"] = memories

    json_path = path + ".json"
    with open(json_path, "w") as f:
        json.dump(metadata, f, indent=2)

    monad_count = len(monad_list)
    mem_count   = len(metadata.get("memory_store", []))
    print(f"[MHI] Saved → {npz_path}, {json_path}")
    print(f"      {monad_count} Monads  |  t={grid.time:.1f}  |  {mem_count} memories")
    return path


# ── LOAD ───────────────────────────────────────────────────────────────────────

def load(path: str = DEFAULT_PATH):
    """
    Load a saved grid state.
    Returns: (grid, memory_store, self_module)
    Any component not in the save file returns None.
    """
    npz_path  = path + ".npz"
    json_path = path + ".json"

    if not os.path.exists(npz_path) or not os.path.exists(json_path):
        raise FileNotFoundError(f"No save found at '{path}' (.npz + .json required)")

    arrays = np.load(npz_path)
    with open(json_path) as f:
        meta = json.load(f)

    # ── Reconstruct Grid ────────────────────────────────────────────────────────
    from grid import Grid
    from monad import Monad

    grid = Grid(width=meta["width"], height=meta["height"], max_layers=meta["max_layers"])
    grid.grid_A          = arrays["grid_A"]
    grid.grid_B          = arrays["grid_B"]
    grid.grid_activation = arrays["grid_activation"]
    grid.time            = meta["time"]
    grid.total_born      = meta["total_born"]
    grid.total_died      = meta["total_died"]
    grid.total_promoted  = meta["total_promoted"]

    grid.monads = {}
    for m in meta["monads"]:
        monad = Monad(m["x"], m["y"], z=m["z"])
        monad.activation       = m["activation"]
        monad.signal_A         = m["signal_A"]
        monad.signal_B         = m["signal_B"]
        monad.fatigue          = m["fatigue"]
        monad.last_fire_time   = m["last_fire_time"]
        monad.age              = m["age"]
        monad.holographic_wave = np.array(m["holographic_wave"])
        grid.monads[(m["x"], m["y"], m["z"])] = monad

    # ── Reconstruct MemoryStore ─────────────────────────────────────────────────
    memory_store = None
    if "memory_store" in meta and meta["memory_store"]:
        from memory import MemoryStore
        memory_store = MemoryStore()
        for mem in meta["memory_store"]:
            memory_store.memories.append({
                "text":         mem["text"],
                "wave":         np.array(mem["wave"]),
                "strength":     mem["strength"],
                "recall_count": mem["recall_count"],
                "timestamp":    mem["timestamp"],
            })
        memory_store._update_composite()

    # ── Reconstruct SelfModule ──────────────────────────────────────────────────
    self_module = None
    if "self_module" in meta:
        from self_module import SelfModule
        self_module = SelfModule.from_dict(meta["self_module"])

    monad_count = len(grid.monads)
    mem_count   = len(memory_store) if memory_store else 0
    print(f"[MHI] Loaded ← {path}  (t={grid.time:.1f})")
    print(f"      {monad_count} Monads resumed  |  {mem_count} memories restored")
    return grid, memory_store, self_module



# ── HELPERS ────────────────────────────────────────────────────────────────────

def save_exists(path: str = DEFAULT_PATH) -> bool:
    return os.path.exists(path + ".npz") and os.path.exists(path + ".json")


def save_info(path: str = DEFAULT_PATH) -> str:
    """Return a one-line summary of what's in a save file."""
    if not save_exists(path):
        return f"No save found at '{path}'"
    with open(path + ".json") as f:
        meta = json.load(f)
    mems = len(meta.get("memory_store", []))
    return (f"Save: t={meta['time']:.1f}  "
            f"{len(meta['monads'])} Monads  "
            f"{mems} memories  "
            f"saved {meta['saved_at'][:16]}")
