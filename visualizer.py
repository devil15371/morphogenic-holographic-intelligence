"""
visualizer.py — Proof of Concept
MHI (Morphogenic Holographic Intelligence)

This is your demo. Run it. Say nothing. Let them watch.

What they'll see:
  - 50 blue seed nodes sitting quietly
  - Press SPACE → a chemical wave ripples outward like a stone in water
  - Nodes are BORN where chemistry exceeds threshold (cyan flash)
  - Nodes DIE where chemistry starves (they simply vanish)
  - ORANGE nodes appear spontaneously when Layer 0 clusters stabilize
    — that's the Z-axis abstraction. You didn't code it. It emerged.
  - Live stats tell the whole story without a word

Controls:
    SPACE  → inject chemical wave at center
    Click  → inject wave at cursor position
    R      → inject wave at random position
    Q      → quit
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.widgets import TextBox
from grid import Grid

matplotlib.rcParams["toolbar"] = "None"

# ── Configuration ─────────────────────────────────────────────────────────────
GRID_W          = 60
GRID_H          = 60
STEPS_PER_FRAME = 2          # ticks per animation frame
SIGNAL_STRENGTH = 0.50
INJECT_RADIUS   = 5.0
FPS             = 24
# ──────────────────────────────────────────────────────────────────────────────

BG        = "#07090F"        # almost-black deep space
L0_COLOR  = "#3A9EFF"        # electric blue  — raw pattern nodes
L1_COLOR  = "#FF8C00"        # amber-orange   — concept nodes (emergent!)
L2_COLOR  = "#FF3366"        # hot-pink/red   — abstract layer

# Custom chemfield colormap — dark → teal → orange as excitation rises
CHEM_CMAP = LinearSegmentedColormap.from_list(
    "mhi_chem",
    ["#07090F", "#0A2040", "#0D4F8C", "#1A9E8C", "#F0A500", "#FF5500"],
    N=256
)


def run():
    grid = Grid(width=GRID_W, height=GRID_H, max_layers=3)

    # ── ripple ring state ──────────────────────────────────────────────────────
    ripple_rings = []   # list of (x, y, radius, alpha)

    # ── Figure Layout ──────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(13, 8), facecolor=BG)
    fig.canvas.manager.set_window_title("MHI — Morphogenic Holographic Intelligence")

    # Axes: main view (slightly shorter to make room for text input at bottom)
    ax = fig.add_axes([0.01, 0.10, 0.66, 0.86])   # main network view
    ax.set_facecolor(BG)
    ax.set_xlim(-0.5, GRID_W - 0.5)
    ax.set_ylim(-0.5, GRID_H - 0.5)
    ax.set_aspect("equal")
    ax.axis("off")

    # Side panel
    ax_right = fig.add_axes([0.69, 0.10, 0.30, 0.86])
    ax_right.set_facecolor(BG)
    ax_right.axis("off")

    # ── Title ──────────────────────────────────────────────────────────────────
    fig.text(0.345, 0.985, "MHI — Morphogenic Holographic Intelligence",
             ha="center", va="top", color="white",
             fontsize=11, fontweight="bold",
             fontfamily="monospace")

    fig.text(0.345, 0.965, "SPACE = inject wave  ·  CLICK = inject here  ·  R = random  ·  Q = quit",
             ha="center", va="top", color="#445566",
             fontsize=8, fontfamily="monospace")

    # ── Chemical field heatmap ─────────────────────────────────────────────────
    chem_img = ax.imshow(
        np.zeros((GRID_H, GRID_W)),
        cmap=CHEM_CMAP, origin="lower",
        norm=Normalize(vmin=0, vmax=1.5),
        extent=[-0.5, GRID_W - 0.5, -0.5, GRID_H - 0.5],
        aspect="auto", zorder=1, alpha=0.85
    )

    # ── Scatter plots per layer ─────────────────────────────────────────────────
    scat = {
        0: ax.scatter([], [], s=[], c=L0_COLOR, alpha=0.9,
                      linewidths=0.3, edgecolors="#88CCFF", zorder=4),
        1: ax.scatter([], [], s=[], c=L1_COLOR, alpha=0.95,
                      linewidths=0.5, edgecolors="#FFCC44", zorder=5),
        2: ax.scatter([], [], s=[], c=L2_COLOR, alpha=1.0,
                      linewidths=0.5, edgecolors="#FF88AA", zorder=6),
    }

    # ── Ripple ring artists ────────────────────────────────────────────────────
    N_RINGS   = 6                   # concentric rings per injection
    ring_arts = []
    for _ in range(N_RINGS * 4):    # pre-allocate enough rings
        c = plt.Circle((0, 0), 0, color="#3A9EFF",
                        fill=False, lw=1.2, alpha=0, zorder=7)
        ax.add_patch(c)
        ring_arts.append(c)
    ring_idx = [0]                  # pointer into ring_arts pool

    # ── Legend ─────────────────────────────────────────────────────────────────
    legend_items = [
        mpatches.Patch(color=L0_COLOR, label="Layer 0 — raw patterns  (blue)"),
        mpatches.Patch(color=L1_COLOR, label="Layer 1 — concepts       (orange)  ← emergent"),
        mpatches.Patch(color=L2_COLOR, label="Layer 2 — abstractions   (red)     ← emergent"),
    ]
    ax.legend(handles=legend_items, loc="upper left",
              facecolor="#0E1520", edgecolor="#1E2D40",
              labelcolor="white", fontsize=7.5,
              framealpha=0.9, handlelength=1.2)

    # ── Stats panel ────────────────────────────────────────────────────────────
    # Time display
    t_time  = ax_right.text(0.05, 0.97, "t = 0.0", transform=ax_right.transAxes,
                            color="#445566", fontsize=9, va="top", fontfamily="monospace")

    # Section header
    ax_right.text(0.05, 0.92, "LIVE COUNTS", transform=ax_right.transAxes,
                  color="#445566", fontsize=7, va="top", fontfamily="monospace")

    # Live count labels
    stat_defs = [
        ("Total nodes",    "white",   0.86),
        ("Layer 0  (blue)","#3A9EFF", 0.80),
        ("Layer 1  (amber)","#FF8C00",0.74),
        ("Layer 2  (red)", "#FF3366", 0.68),
    ]
    count_texts = {}
    for label, color, ypos in stat_defs:
        ax_right.text(0.05, ypos, label, transform=ax_right.transAxes,
                      color=color, fontsize=8, va="top", fontfamily="monospace",
                      alpha=0.7)
        t = ax_right.text(0.92, ypos, "0", transform=ax_right.transAxes,
                          color=color, fontsize=10, va="top", ha="right",
                          fontfamily="monospace", fontweight="bold")
        count_texts[label] = t

    ax_right.text(0.05, 0.60, "PER TICK", transform=ax_right.transAxes,
                  color="#445566", fontsize=7, va="top", fontfamily="monospace")

    tick_defs = [
        ("Born",     "#3DFF9A", 0.54),
        ("Died",     "#FF4444", 0.48),
        ("Promoted", "#FF8C00", 0.42),
    ]
    tick_texts = {}
    for label, color, ypos in tick_defs:
        ax_right.text(0.05, ypos, label, transform=ax_right.transAxes,
                      color=color, fontsize=8, va="top", fontfamily="monospace",
                      alpha=0.7)
        t = ax_right.text(0.92, ypos, "0", transform=ax_right.transAxes,
                          color=color, fontsize=10, va="top", ha="right",
                          fontfamily="monospace", fontweight="bold")
        tick_texts[label] = t

    # Lifetime totals
    ax_right.text(0.05, 0.32, "ALL TIME", transform=ax_right.transAxes,
                  color="#445566", fontsize=7, va="top", fontfamily="monospace")

    totals_defs = [
        ("Total born",     "#3DFF9A", 0.26),
        ("Total died",     "#FF4444", 0.20),
        ("Total promoted", "#FF8C00", 0.14),
    ]
    totals_texts = {}
    for label, color, ypos in totals_defs:
        ax_right.text(0.05, ypos, label, transform=ax_right.transAxes,
                      color=color, fontsize=8, va="top", fontfamily="monospace",
                      alpha=0.7)
        t = ax_right.text(0.92, ypos, "0", transform=ax_right.transAxes,
                          color=color, fontsize=10, va="top", ha="right",
                          fontfamily="monospace", fontweight="bold")
        totals_texts[label] = t

    # Bottom caption
    ax_right.text(0.5, 0.02,
                  "Every node born, died,\nand promoted is emergent.\nNothing was hardcoded.",
                  transform=ax_right.transAxes,
                  color="#223344", fontsize=7.5, va="bottom", ha="center",
                  fontfamily="monospace", linespacing=1.6)

    # ── Inject helper ──────────────────────────────────────────────────────────
    def do_inject(x, y):
        grid.inject_signal(x, y, strength=SIGNAL_STRENGTH, radius=INJECT_RADIUS)
        for k in range(N_RINGS):
            ripple_rings.append({
                "cx": x, "cy": y,
                "r":  0.2 + k * 1.5,
                "max_r": 12 + k * 2.5,
                "alpha": 0.8 - k * 0.1,
                "speed": 0.55 + k * 0.05,
            })

    # ── Text input state ───────────────────────────────────────────────────────
    last_input_text = [""]   # mutable container

    last_input_display = ax_right.text(
        0.5, 0.04, "",
        transform=ax_right.transAxes,
        color="#3A9EFF", fontsize=7.5, va="bottom", ha="center",
        fontfamily="monospace", style="italic",
        wrap=True
    )

    def do_text_inject(text):
        text = text.strip()
        if not text:
            return
        from encoder import words_to_injection_points
        wave = grid.process_text(text)
        last_input_text[0] = text
        short = text if len(text) <= 28 else text[:25] + "..."
        last_input_display.set_text(f'last: "{short}"')
        # Gold ripple at each word's spatial injection point
        points = words_to_injection_points(text, GRID_W, GRID_H)
        for (wx, wy, wwave, word) in points:
            for k in range(N_RINGS):
                ripple_rings.append({
                    "cx": wx, "cy": wy,
                    "r":  0.5 + k * 1.8,
                    "max_r": 16 + k * 2.0,
                    "alpha": 0.85 - k * 0.08,
                    "speed": 0.65 + k * 0.05,
                    "color": "#FFD700",  # gold for text
                })

    # ── TextBox widget at bottom ───────────────────────────────────────────────
    ax_tb = fig.add_axes([0.02, 0.02, 0.55, 0.055])
    ax_tb.set_facecolor("#0E1520")
    textbox = TextBox(
        ax_tb, "",
        initial="type here and press Enter to inject text into the network",
        color="#0E1520", hovercolor="#111D2E",
        label_pad=0.0
    )
    textbox.label.set_color("#223344")
    textbox.text_disp.set_color("#AACCFF")
    textbox.text_disp.set_fontfamily("monospace")
    textbox.text_disp.set_fontsize(8.5)

    def on_submit(text):
        do_text_inject(text)
        textbox.set_val("")   # clear after submit

    textbox.on_submit(on_submit)

    # ── Key press handler ──────────────────────────────────────────────────────
    def on_key(event):
        if event.key == " ":
            do_inject(GRID_W // 2, GRID_H // 2)
        elif event.key == "r":
            rx = np.random.randint(8, GRID_W - 8)
            ry = np.random.randint(8, GRID_H - 8)
            do_inject(rx, ry)
        elif event.key == "s":
            import persistence
            persistence.save(grid, path="mhi_save")
            t_time.set_text("SAVED ✓")
        elif event.key == "q":
            plt.close("all")

    fig.canvas.mpl_connect("key_press_event", on_key)

    def on_click(event):
        if event.inaxes != ax:
            return
        x = int(round(np.clip(event.xdata, 0, GRID_W - 1)))
        y = int(round(np.clip(event.ydata, 0, GRID_H - 1)))
        do_inject(x, y)

    fig.canvas.mpl_connect("button_press_event", on_click)


    # ── Animation update ───────────────────────────────────────────────────────
    info = {}

    def update(frame):
        nonlocal info

        # Step the simulation
        for _ in range(STEPS_PER_FRAME):
            info = grid.step(dt=0.1)

        # ── Draw nodes ────────────────────────────────────────────────────────
        positions, activations = grid.get_state()

        for z in range(3):
            if len(positions) > 0:
                mask = positions[:, 2] == z
            else:
                mask = np.array([], dtype=bool)

            if mask.any():
                pts  = positions[mask]
                acts = activations[mask]
                scat[z].set_offsets(pts[:, :2])
                # Size: bigger for more active nodes; Layer 1/2 get a size bonus
                base_size = 60 if z == 0 else (120 if z == 1 else 180)
                sizes = np.clip(acts * base_size + 15, 15, 300)
                scat[z].set_sizes(sizes)
            else:
                scat[z].set_offsets(np.empty((0, 2)))
                scat[z].set_sizes([])

        # Heatmap shows V (product field) — this IS the Turing pattern
        field_display = grid.grid_B[0].copy()
        chem_img.set_data(field_display)
        peak = max(field_display.max(), 0.05)
        chem_img.set_norm(Normalize(vmin=0, vmax=peak))

        # ── Animate ripple rings ───────────────────────────────────────────────
        # Reuse pre-allocated Circle patches
        alive_rings = []
        pool_used = 0
        for ring in ripple_rings:
            ring["r"]     += ring["speed"]
            ring["alpha"] *= 0.90   # fade
            if ring["r"] < ring["max_r"] and ring["alpha"] > 0.02:
                if pool_used < len(ring_arts):
                    c = ring_arts[pool_used]
                    c.center = (ring["cx"], ring["cy"])
                    c.radius = ring["r"]
                    c.set_alpha(ring["alpha"])
                    c.set_edgecolor(ring.get("color", "#3A9EFF"))
                    c.set_visible(True)
                    pool_used += 1
                alive_rings.append(ring)

        # Hide unused ring artists
        for k in range(pool_used, len(ring_arts)):
            ring_arts[k].set_visible(False)
            ring_arts[k].set_alpha(0)

        ripple_rings[:] = alive_rings

        # ── Update stats panel ─────────────────────────────────────────────────
        t_time.set_text(f"t = {info.get('time', 0):.1f}")

        count_texts["Total nodes"].set_text(str(info.get("monads", 0)))
        count_texts["Layer 0  (blue)"].set_text(str(info.get("L0", 0)))
        count_texts["Layer 1  (amber)"].set_text(str(info.get("L1", 0)))
        count_texts["Layer 2  (red)"].set_text(str(info.get("L2", 0)))

        tick_texts["Born"].set_text(str(info.get("born", 0)))
        tick_texts["Died"].set_text(str(info.get("died", 0)))
        tick_texts["Promoted"].set_text(str(info.get("promoted", 0)))

        totals_texts["Total born"].set_text(str(grid.total_born))
        totals_texts["Total died"].set_text(str(grid.total_died))
        totals_texts["Total promoted"].set_text(str(grid.total_promoted))

        return ([chem_img] + list(scat.values()) +
                ring_arts + [t_time] +
                list(count_texts.values()) +
                list(tick_texts.values()) +
                list(totals_texts.values()))

    ani = animation.FuncAnimation(
        fig, update,
        interval=1000 // FPS,
        blit=False,
        cache_frame_data=False
    )

    plt.show()


if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════════╗
║         MHI — Morphogenic Holographic Intelligence               ║
║                  Proof of Concept                                ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  What you're watching:                                           ║
║    · 50 blue seed nodes — the starting genome                    ║
║    · SPACE → chemical wave ripples outward like a stone          ║
║    · Nodes BORN  where A >> B  (chemistry exceeds threshold)     ║
║    · Nodes DIE   where B >> A  (chemistry starves them)          ║
║    · ORANGE nodes emerge when Layer 0 clusters stabilize         ║
║      — that's Z-axis abstraction. You didn't code it. It grew.  ║
║                                                                  ║
║  Controls:  SPACE = inject  |  CLICK = inject here  |  Q = quit ║
╚══════════════════════════════════════════════════════════════════╝
""")
    run()
