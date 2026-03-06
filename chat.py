"""
chat.py — Talk to MHI
MHI (Morphogenic Holographic Intelligence)

A terminal interface that connects your words directly to the living network.
Type anything → it gets encoded as a wave → injected into the grid → the
network processes it holographically → memory is stored → you can recall it.

This is the first version of "talking to" the system.
The grid runs in a background thread while you type.

Run:
    python chat.py
"""

import numpy as np
import threading
import time
import sys
import os

# Add parent directory to path if needed
sys.path.insert(0, os.path.dirname(__file__))

from grid import Grid
from encoder import text_to_wave, words_to_injection_points, wave_similarity
from memory import MemoryStore
from self_module import SelfModule
from ingest import PersonalProfile
import persistence
import responder


GRID_W = 60
GRID_H = 60
TICK_RATE = 0.05   # seconds between grid ticks (20 ticks/sec background)


class MHIChat:
    def __init__(self, save_path: str = "mhi_save"):
        self.save_path = save_path

        # Auto-load previous session if save exists
        if persistence.save_exists(save_path):
            print(f"\n[MHI] Save found. Resuming previous session...")
            print(f"      {persistence.save_info(save_path)}")
            self.grid, loaded_memory, loaded_self = persistence.load(save_path)
            self.memory = loaded_memory if loaded_memory else MemoryStore()
            self.self   = loaded_self   if loaded_self   else SelfModule()
        else:
            print("\n[MHI] No save found. Starting fresh...")
            self.grid   = Grid(width=GRID_W, height=GRID_H, max_layers=3)
            self.memory = MemoryStore()
            self.self   = SelfModule()

        self.running    = True
        self.tick_count = 0
        self.lock       = threading.Lock()
        self.voice_on   = True   # toggle with /voice

        # Load personal profile (if ingested data exists)
        self.profile = PersonalProfile.load()
        if self.profile.name:
            print(f"[MHI] Personal profile loaded: {self.profile.summary()}")

        # Init Groq voice layer
        try:
            from voice import MHIVoice
            self.voice = MHIVoice()
            print("[MHI] Voice layer ready (Groq Llama 3).")
        except Exception as e:
            self.voice    = None
            self.voice_on = False
            print(f"[MHI] Voice layer disabled: {e}")

        # Start background grid simulation
        self.thread = threading.Thread(target=self._run_grid, daemon=True)
        self.thread.start()
        print("[MHI] Grid running in background. Network is alive.\n")

    # ── BACKGROUND GRID LOOP ──────────────────────────────────────────────────
    def _run_grid(self):
        while self.running:
            with self.lock:
                self.grid.step(dt=0.1)
                self.tick_count += 1
            time.sleep(TICK_RATE)

    # ── INJECT TEXT INTO GRID ─────────────────────────────────────────────────
    def inject_text(self, text: str) -> float:
        """
        Encode text as waves and inject each word into its spatial position.
        Updates memory store and self-model. Returns self-alignment score.
        """
        points = words_to_injection_points(text, GRID_W, GRID_H)

        with self.lock:
            for x, y, wave, word in points:
                self.grid.inject_signal(x, y, strength=0.4, radius=4.0)
                for monad in self.grid.monads.values():
                    dist = np.sqrt((monad.x - x)**2 + (monad.y - y)**2)
                    if dist < 8.0:
                        monad.encode_memory(wave, strength=0.2 * np.exp(-dist / 4))

        self.memory.store(text, activation_strength=1.0)
        for word in text.lower().split():
            if len(word) > 2:
                self.memory.store(word, activation_strength=0.6)

        # Update self-model with this experience
        alignment = self.self.update(text)
        return alignment

    # ── RECALL FROM NETWORK ───────────────────────────────────────────────────
    def recall(self, query: str) -> list:
        """
        Query the holographic memory.
        Returns memories that resonate with the query wave.
        """
        return self.memory.recall(query, top_k=5)

    def network_recall(self, query: str) -> list:
        """
        Recall directly from Monad waves — bypasses the memory store.
        This is what the network itself 'remembers' vs what was stored.
        """
        query_wave = text_to_wave(query)
        resonances = []

        with self.lock:
            for monad in self.grid.monads.values():
                score = monad.recall_memory(query_wave)
                if score > 0.3 and monad.activation > 0.05:
                    resonances.append((score, monad.z, monad.x, monad.y))

        resonances.sort(reverse=True)
        return resonances[:10]

    # ── STATUS ────────────────────────────────────────────────────────────────
    def status(self) -> dict:
        with self.lock:
            counts = {0: 0, 1: 0, 2: 0}
            for (x, y, z) in self.grid.monads:
                if z in counts:
                    counts[z] += 1
            return {
                "tick":       self.tick_count,
                "total":      len(self.grid.monads),
                "L0":         counts[0],
                "L1":         counts[1],
                "L2":         counts[2],
                "memories":   len(self.memory),
                "promoted":   self.grid.total_promoted,
            }

    # ── HANDLE COMMANDS ───────────────────────────────────────────────────────
    def handle(self, user_input: str) -> str:
        user_input = user_input.strip()
        if not user_input:
            return ""

        # --- Commands ---
        if user_input.startswith("/"):
            cmd = user_input.lower()

            if cmd == "/status":
                s = self.status()
                return (f"\n  Network: {s['total']} nodes  "
                        f"[L0={s['L0']} L1={s['L1']} L2={s['L2']}]\n"
                        f"  Memories stored: {s['memories']}\n"
                        f"  Total promotions: {s['promoted']}\n"
                        f"  Ticks: {s['tick']}\n")

            if cmd.startswith("/recall "):
                query = user_input[8:].strip()
                results = self.recall(query)
                if not results:
                    return f"\n  No resonant memories found for '{query}'\n"
                out = f"\n  Memories resonating with '{query}':\n"
                for r in results:
                    out += f"    [{r['score']:.3f}] \"{r['text']}\"\n"
                return out

            if cmd.startswith("/network "):
                query = user_input[9:].strip()
                resonances = self.network_recall(query)
                if not resonances:
                    return f"\n  No network resonance found for '{query}'\n"
                out = f"\n  Network resonance for '{query}' ({len(resonances)} nodes):\n"
                for score, z, x, y in resonances[:5]:
                    layer_name = ["raw", "concept", "abstract"][z]
                    out += f"    [{score:.3f}] Layer {z} ({layer_name}) node at ({x},{y})\n"
                return out

            if cmd == "/memory":
                return f"\n  {self.memory.summary()}\n"

            if cmd == "/strongest":
                mems = self.memory.strongest_memories(5)
                out = "\n  Strongest memories:\n"
                for m in mems:
                    out += f"    [{m['strength']:.2f}] \"{m['text']}\"\n"
                return out

            if cmd == "/self":
                return f"\n{self.self.introspect(self.memory)}\n"

            if cmd == "/save":
                with self.lock:
                    path = persistence.save(self.grid, self.memory, self.save_path)
                return f"\n  Saved to '{path}.npz' + '{path}.json'\n"

            if cmd.startswith("/load"):
                parts = user_input.split()
                lpath = parts[1] if len(parts) > 1 else self.save_path
                if not persistence.save_exists(lpath):
                    return f"\n  No save found at '{lpath}'\n"
                with self.lock:
                    self.grid, loaded_mem = persistence.load(lpath)
                    if loaded_mem:
                        self.memory = loaded_mem
                return f"\n  Loaded from '{lpath}' — network resumed\n"

            if cmd == "/help":
                return HELP_TEXT

            if cmd == "/voice":
                self.voice_on = not self.voice_on
                state = "ON" if self.voice_on else "OFF"
                return f"\n  Voice layer: {state}\n"

            if cmd == "/quit":
                self.running = False
                with self.lock:
                    persistence.save(self.grid, self.memory, self.save_path,
                                     self_module=self.self)
                return "\n  Network state saved. MHI will remember.\n"

            return f"\n  Unknown command. Type /help for commands.\n"

        # Normal text input: inject into network
        word_count = len(user_input.split())
        alignment  = self.inject_text(user_input)

        # Get resonances for voice context
        resonances = self.memory.recall(user_input, top_k=3) if self.memory else []
        resonances = [r for r in resonances
                      if r["text"].lower() != user_input.lower()]

        # Network response (responder.py)
        net_response = responder.generate(
            input_text   = user_input,
            memory_store = self.memory,
            self_module  = self.self,
            grid         = self.grid,
            alignment    = alignment,
        )

        response = "\n" + net_response + "\n"

        # Voice response (Groq Llama 3) — grounded in holographic memory
        if self.voice and self.voice_on:
            voice_text = self.voice.speak(
                user_input       = user_input,
                memory_store     = self.memory,
                resonances       = resonances,
                personal_profile = self.profile,
            )
            response += f"\n  ┌─ MHI speaks ───────────────────────────────────\n"
            response += f"  │ {voice_text}\n"
            response += f"  └────────────────────────────────────────────────\n"

        return response


# ── HELP TEXT ──────────────────────────────────────────────────────────────────
HELP_TEXT = """
  MHI Chat Commands:
  ─────────────────────────────────────────────
  [just type]          → inject text + MHI speaks back
  /recall <query>      → find memories resonating with query
  /network <query>     → query Monad waves directly
  /memory              → memory store summary
  /strongest           → show strongest memories
  /self                → introspect the self-model
  /voice               → toggle voice layer ON/OFF
  /status              → live network stats
  /save                → save network state to disk
  /load [path]         → load saved network state
  /help                → this help text
  /quit                → save + exit
  ─────────────────────────────────────────────
"""

BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║         MHI — Morphogenic Holographic Intelligence               ║
║                     Chat Interface v1.0                          ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  Type anything — your words become chemical waves in the         ║
║  living network. The grid runs in the background as you type.    ║
║                                                                  ║
║  Type /help for commands                                         ║
╚══════════════════════════════════════════════════════════════════╝
"""


# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    print(BANNER)
    mhi = MHIChat()

    # Let the network warm up for a moment
    print("[MHI] Warming up network (3 seconds)...")
    time.sleep(3)
    print("[MHI] Ready.\n")

    while mhi.running:
        try:
            user_input = input("you → ").strip()
            if not user_input:
                continue
            response = mhi.handle(user_input)
            if response:
                print(f"mhi → {response}")
            if user_input.lower() == "/quit":
                break
        except KeyboardInterrupt:
            print("\n\n[MHI] Interrupted — auto-saving...")
            mhi.running = False
            persistence.save(mhi.grid, mhi.memory, mhi.save_path)
            break
        except EOFError:
            break

    print("[MHI] Goodbye.\n")


if __name__ == "__main__":
    main()
