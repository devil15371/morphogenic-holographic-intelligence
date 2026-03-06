"""
benchmark.py — MHI Scaling Law Experiment
MHI (Morphogenic Holographic Intelligence)

The core question: does MHI get measurably smarter as the grid grows?

Metric: Associative Recall Accuracy
  - Plant N facts into the network
  - Query concept A → does it retrieve concept B?
  - That cross-concept jump = measurable intelligence

Run this across grid sizes 10→100 and plot intelligence vs scale.
Three possible outcomes, each scientifically meaningful:
  1. Score scales with L2 nodes (not total nodes) → emergent abstraction = intelligence carrier
  2. Score scales linearly with grid size → architecture scales, useful result
  3. Score plateaus → tells you exactly where the bottleneck is

Usage:
    python3 benchmark.py              # full experiment, saves plot
    python3 benchmark.py --quick      # small sizes only, runs in < 2 min
    python3 benchmark.py --size 60    # single grid size, debug mode
"""

import argparse
import json
import time
import sys
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive — works without a display window
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from grid import Grid
from memory import MemoryStore


# ── FACT SUITE ────────────────────────────────────────────────────────────────
# Each fact is (sentence, concept_a, concept_b)
# Query concept_a → success if concept_b appears in top results

FACTS = [
    # Direct associations
    ("Aman builds AI systems",              "aman",         "AI"),
    ("patterns emerge from chemistry",      "patterns",     "chemistry"),
    ("consciousness is a standing wave",    "consciousness","wave"),
    ("intelligence grows from seeds",       "intelligence", "grows"),
    ("memory is holographic",               "memory",       "holographic"),
    # Transitive — harder, requires network depth
    ("turing discovered morphogenesis",     "turing",       "morphogenesis"),
    ("waves encode information",            "waves",        "information"),
    ("neurons fire and wire together",      "neurons",      "wire"),
    ("emergence creates new properties",    "emergence",    "properties"),
    ("learning changes the network",        "learning",     "network"),
]

# Extended hard suite — tests deeper transitive recall
HARD_FACTS = [
    ("Aman thinks in patterns not words",   "aman",         "patterns"),
    ("patterns self-organize into mind",    "patterns",     "mind"),
    ("mind emerges from chemistry",         "mind",         "chemistry"),
    ("chemistry drives biological growth",  "chemistry",    "growth"),
    ("growth produces intelligence",        "growth",       "intelligence"),
]


# ── LAYER COUNTER ─────────────────────────────────────────────────────────────

def count_layers(grid) -> dict:
    counts = {0: 0, 1: 0, 2: 0}
    for (_, _, z) in grid.monads:
        counts[z] = counts.get(z, 0) + 1
    return counts


# ── INTELLIGENCE METRIC ───────────────────────────────────────────────────────

def measure_intelligence(grid, memory_store: MemoryStore,
                         facts: list = FACTS,
                         resonance_threshold: float = 0.25,
                         post_warmup: int = 200) -> dict:
    """
    Network-level intelligence metric — uses monad holographic waves directly.

    Why this is topology-dependent (unlike MemoryStore.recall):
      - Each Monad holds a 16-dim holographic wave slice of everything it encoded
      - Querying concept_a wave against all monads finds which nodes resonate
      - If a L2 (abstract) node resonates with BOTH concept_a AND concept_b,
        that means it has bridged those concepts — genuine cross-concept binding
      - More L2 nodes = more potential bridges = higher score
      - This IS grid-size dependent

    Scoring:
      - Full hit:   L2 node resonates with both A and B (abstract binding)    → 1.00
      - Partial hit: any monad resonates with A, AND separately with B          → 0.60
      - Near miss:  A resonates but B never found                              → 0.00
    """
    from encoder import text_to_wave

    # First, inject all facts into the grid
    for fact, _, _ in facts:
        grid.process_text(fact, memory_store=memory_store)

    # Let the network integrate FULLY — L2 nodes need time to
    # form clusters and promote after receiving the encoded waves
    for _ in range(post_warmup):
        grid.step()

    correct    = 0.0
    total      = 0
    rank_sum   = 0
    details    = []

    for fact, concept_a, concept_b in facts:
        wave_a = text_to_wave(concept_a)
        wave_b = text_to_wave(concept_b)

        # Scan all monads for resonance with each concept
        a_resonators = []   # (score, layer, monad_id)
        b_resonators = []
        ab_bridges   = []   # monads that resonate with BOTH (the key signal)

        for key, monad in grid.monads.items():
            hw = monad.holographic_wave
            if np.linalg.norm(hw) < 1e-6:
                continue
            score_a = float(np.dot(wave_a, hw) /
                            (np.linalg.norm(wave_a) * np.linalg.norm(hw)))
            score_b = float(np.dot(wave_b, hw) /
                            (np.linalg.norm(wave_b) * np.linalg.norm(hw)))

            if score_a > resonance_threshold:
                a_resonators.append((score_a, key[2]))   # z = layer
            if score_b > resonance_threshold:
                b_resonators.append((score_b, key[2]))
            if score_a > resonance_threshold and score_b > resonance_threshold:
                ab_bridges.append((min(score_a, score_b), key[2]))

        # Score this fact
        # L2 bridge = full credit (abstract node bound both concepts)
        l2_bridges = [s for s, z in ab_bridges if z >= 2]
        l1_bridges = [s for s, z in ab_bridges if z == 1]
        any_bridge = ab_bridges

        if l2_bridges:
            score = 1.0
            hit_type = "L2-bridge"
        elif l1_bridges:
            score = 0.80
            hit_type = "L1-bridge"
        elif any_bridge:
            score = 0.60
            hit_type = "L0-bridge"
        elif a_resonators and b_resonators:
            # Both found but no single monad holds both
            score = 0.30
            hit_type = "separate"
        elif a_resonators:
            score = 0.0
            hit_type = "a-only"
        else:
            score = 0.0
            hit_type = "miss"

        correct  += score
        rank_sum += len(a_resonators)
        total    += 1

        details.append({
            "fact":          fact,
            "query":         concept_a,
            "target":        concept_b,
            "hit":           score > 0,
            "score":         score,
            "hit_type":      hit_type,
            "a_resonators":  len(a_resonators),
            "b_resonators":  len(b_resonators),
            "ab_bridges":    len(ab_bridges),
            "l2_bridges":    len(l2_bridges),
        })

    return {
        "score":     correct / total if total > 0 else 0.0,
        "correct":   sum(1 for d in details if d["hit"]),
        "total":     total,
        "avg_rank":  rank_sum / total if total > 0 else 0.0,
        "details":   details,
    }



# ── SINGLE GRID EXPERIMENT ────────────────────────────────────────────────────

def run_one(size: int, warmup_steps: int = 300,
            verbose: bool = True, hard: bool = False,
            seeds: int = 3, post_warmup: int = 200) -> dict:
    """Run benchmark for one grid size, averaged over N seeds."""
    t0     = time.time()
    facts  = FACTS + HARD_FACTS if hard else FACTS
    rows   = []

    for seed in range(seeds):
        grid   = Grid(width=size, height=size, max_layers=3)
        memory = MemoryStore()

        # Warm-up: let Gray-Scott chemistry form stable Turing patterns
        for _ in range(warmup_steps):
            grid.step()

        result = measure_intelligence(grid, memory, facts=facts,
                                      post_warmup=post_warmup)
        layers = count_layers(grid)
        rows.append((result, layers, len(grid.monads)))

    # Average over seeds
    avg_score = sum(r[0]["score"]    for r in rows) / seeds
    avg_rank  = sum(r[0]["avg_rank"] for r in rows) / seeds
    avg_nodes = int(sum(r[2]         for r in rows) / seeds)
    last_layers = rows[-1][1]   # use last seed's layer counts for reporting

    elapsed = time.time() - t0

    row = {
        "size":      size,
        "area":      size * size,
        "nodes":     avg_nodes,
        "L0":        last_layers[0],
        "L1":        last_layers[1],
        "L2":        last_layers[2],
        "score":     avg_score,
        "correct":   round(avg_score * len(facts)),
        "total":     len(facts),
        "avg_rank":  avg_rank,
        "elapsed_s": round(elapsed, 1),
        "details":   rows[-1][0]["details"],  # last seed details
        "hard":      hard,
        "seeds":     seeds,
    }

    if verbose:
        suite = "EASY+HARD" if hard else "EASY"
        print(f"  Grid {size:3d}×{size:<3d} | "
              f"nodes~{avg_nodes:5d} "
              f"[L0={last_layers[0]:4d} L1={last_layers[1]:3d} L2={last_layers[2]:3d}] | "
              f"score={avg_score:.3f} (avg {seeds} seeds) [{suite}] | "
              f"{elapsed:.0f}s")

    return row


# ── FULL SCALING EXPERIMENT ───────────────────────────────────────────────────

def run_scaling_experiment(sizes: list, warmup_steps: int = 300,
                           hard: bool = False, seeds: int = 3,
                           post_warmup: int = 200) -> list:
    suite = "EASY + HARD (transitive)" if hard else "EASY (direct recall)"
    print("\n" + "═" * 75)
    print("  MHI SCALING LAW EXPERIMENT")
    print(f"  Sizes: {sizes}   Facts: {len(FACTS + HARD_FACTS if hard else FACTS)}")
    print(f"  Suite: {suite}   Seeds/size: {seeds}   Post-inject warmup: {post_warmup}")
    print("═" * 75)

    results = []
    for size in sizes:
        row = run_one(size, warmup_steps=warmup_steps, hard=hard,
                      seeds=seeds, post_warmup=post_warmup)
        results.append(row)

    return results


# ── PLOT ──────────────────────────────────────────────────────────────────────

def plot_results(results: list, save_path: str = "mhi_scaling_law.png"):
    sizes   = [r["size"]    for r in results]
    areas   = [r["area"]    for r in results]
    scores  = [r["score"]   for r in results]
    nodes   = [r["nodes"]   for r in results]
    l2      = [r["L2"]      for r in results]
    l1      = [r["L1"]      for r in results]
    ranks   = [r["avg_rank"] for r in results]

    fig = plt.figure(figsize=(16, 10), facecolor="#0E1520")
    fig.suptitle("MHI Scaling Law — Emergent Intelligence vs Grid Size",
                 color="white", fontsize=15, fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38,
                           left=0.07, right=0.97, top=0.92, bottom=0.08)

    C = {"bg": "#0E1520", "panel": "#141E2E", "blue": "#4A9EFF",
         "orange": "#FF8C42", "red": "#FF4466", "green": "#44FF88",
         "gold": "#FFD700", "text": "#C8D8E8", "grid": "#1E2E40"}

    def make_ax(pos):
        ax = fig.add_subplot(pos)
        ax.set_facecolor(C["panel"])
        ax.tick_params(colors=C["text"], labelsize=9)
        for spine in ax.spines.values():
            spine.set_edgecolor(C["grid"])
        ax.xaxis.label.set_color(C["text"])
        ax.yaxis.label.set_color(C["text"])
        ax.title.set_color(C["text"])
        ax.grid(color=C["grid"], linestyle="--", linewidth=0.5, alpha=0.6)
        return ax

    # ── 1. Intelligence score vs grid size ────────────────────────────────────
    ax1 = make_ax(gs[0, 0])
    ax1.plot(sizes, scores, "o-", color=C["gold"], linewidth=2.5,
             markersize=8, markerfacecolor=C["gold"], zorder=5)
    ax1.fill_between(sizes, scores, alpha=0.15, color=C["gold"])
    ax1.set_xlabel("Grid Size (n)")
    ax1.set_ylabel("Intelligence Score (0–1)")
    ax1.set_title("★ Intelligence vs Grid Size", fontweight="bold")
    ax1.set_ylim(-0.05, 1.05)
    for s, sc in zip(sizes, scores):
        ax1.annotate(f"{sc:.2f}", (s, sc), textcoords="offset points",
                     xytext=(0, 10), ha="center", fontsize=8, color=C["gold"])

    # ── 2. Score vs L2 nodes (the key hypothesis) ─────────────────────────────
    ax2 = make_ax(gs[0, 1])
    sc2 = ax2.scatter(l2, scores, c=sizes, cmap="plasma",
                      s=120, zorder=5, edgecolors="white", linewidths=0.5)
    if len(l2) > 1 and max(l2) > 0:
        z = np.polyfit(l2, scores, 1)
        p = np.poly1d(z)
        xl2 = np.linspace(min(l2), max(l2), 100)
        ax2.plot(xl2, p(xl2), "--", color=C["red"], linewidth=1.5,
                 alpha=0.7, label=f"trend r={np.corrcoef(l2,scores)[0,1]:.2f}")
        ax2.legend(fontsize=8, facecolor=C["panel"],
                   labelcolor=C["text"], framealpha=0.8)
    ax2.set_xlabel("L2 Abstract Nodes")
    ax2.set_ylabel("Intelligence Score")
    ax2.set_title("Intelligence vs L2 Nodes", fontweight="bold")
    cbar = fig.colorbar(sc2, ax=ax2)
    cbar.ax.yaxis.set_tick_params(color=C["text"])
    cbar.set_label("Grid Size", color=C["text"])

    # ── 3. Layer breakdown vs grid size ───────────────────────────────────────
    ax3 = make_ax(gs[0, 2])
    ax3.plot(sizes, [r["L0"] for r in results], "o-",
             color=C["blue"], label="L0 raw", linewidth=2)
    ax3.plot(sizes, l1, "o-", color=C["orange"], label="L1 concept", linewidth=2)
    ax3.plot(sizes, l2, "o-", color=C["red"], label="L2 abstract", linewidth=2)
    ax3.set_xlabel("Grid Size (n)")
    ax3.set_ylabel("Node Count")
    ax3.set_title("Layer Emergence vs Grid Size", fontweight="bold")
    ax3.legend(fontsize=8, facecolor=C["panel"],
               labelcolor=C["text"], framealpha=0.8)

    # ── 4. Average recall rank (lower = smarter) ─────────────────────────────
    ax4 = make_ax(gs[1, 0])
    ax4.plot(sizes, ranks, "s-", color=C["green"], linewidth=2.5,
             markersize=8, markerfacecolor=C["green"])
    ax4.fill_between(sizes, ranks, alpha=0.12, color=C["green"])
    ax4.set_xlabel("Grid Size (n)")
    ax4.set_ylabel("Avg Recall Rank (lower = better)")
    ax4.set_title("Recall Precision vs Grid Size", fontweight="bold")
    ax4.invert_yaxis()

    # ── 5. L2 / Total ratio (abstraction density) ────────────────────────────
    ax5 = make_ax(gs[1, 1])
    ratios = [l2[i] / max(nodes[i], 1) for i in range(len(sizes))]
    ax5.plot(sizes, ratios, "^-", color=C["orange"], linewidth=2.5,
             markersize=8, markerfacecolor=C["orange"])
    ax5.fill_between(sizes, ratios, alpha=0.12, color=C["orange"])
    ax5.set_xlabel("Grid Size (n)")
    ax5.set_ylabel("L2 / Total Nodes")
    ax5.set_title("Abstraction Density vs Scale", fontweight="bold")

    # ── 6. Results table ──────────────────────────────────────────────────────
    ax6 = make_ax(gs[1, 2])
    ax6.axis("off")
    col_labels = ["Size", "Nodes", "L2", "Score", "Rank"]
    table_data = [
        [f"{r['size']}×{r['size']}", r["nodes"], r["L2"],
         f"{r['score']:.3f}", f"{r['avg_rank']:.1f}"]
        for r in results
    ]
    tbl = ax6.table(cellText=table_data, colLabels=col_labels,
                    cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_facecolor(C["panel"] if row > 0 else C["grid"])
        cell.set_text_props(color=C["text"])
        cell.set_edgecolor(C["grid"])
    ax6.set_title("Results Table", color=C["text"], fontweight="bold")

    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=C["bg"])
    print(f"\n[Benchmark] Plot saved → {save_path}")
    return fig


# ── ANALYSIS ──────────────────────────────────────────────────────────────────

def analyse(results: list):
    """Print the scientific interpretation of the results."""
    if len(results) < 2:
        return

    sizes  = [r["size"]  for r in results]
    scores = [r["score"] for r in results]
    l2     = [r["L2"]    for r in results]

    score_growth = scores[-1] - scores[0]
    l2_growth    = l2[-1]    - l2[0]
    corr_l2      = float(np.corrcoef(l2, scores)[0, 1]) if max(l2) > 0 else 0.0
    corr_size    = float(np.corrcoef(sizes, scores)[0, 1])

    print("\n" + "═" * 75)
    print("  SCIENTIFIC ANALYSIS")
    print("─" * 75)
    print(f"  Score range:    {min(scores):.3f} → {max(scores):.3f}  (Δ={score_growth:+.3f})")
    print(f"  L2 node range:  {min(l2)} → {max(l2)}             (Δ={l2_growth:+d})")
    print(f"  Corr(score, L2):        {corr_l2:+.3f}   ← key hypothesis")
    print(f"  Corr(score, gridsize):  {corr_size:+.3f}")
    print()

    # Interpret
    if corr_l2 > 0.85:
        verdict = "STRONG SCALING — L2 abstract nodes are the carrier of intelligence."
        finding = "Outcome 1: Emergent abstraction = intelligence scaling. Publishable result."
    elif corr_l2 > 0.5:
        verdict = "MODERATE SCALING — L2 nodes correlate with intelligence."
        finding = "Outcome 2: Architecture scales. Solid foundation for further work."
    elif corr_size > 0.5:
        verdict = "SIZE SCALING — Grid size correlates but L2 specifically does not."
        finding = "Outcome 2b: Raw connectivity scaling. L2 formation may need tuning."
    else:
        plateau = next((r["size"] for r in results
                        if r["score"] >= max(scores) - 0.05), None)
        verdict = f"PLATEAU — Intelligence saturates around grid size {plateau}."
        finding = "Outcome 3: Architecture bottleneck found. Increase WAVE_DIM or CLUSTER_RADIUS."

    print(f"  Verdict:  {verdict}")
    print(f"  Finding:  {finding}")
    print("═" * 75)

    if corr_l2 > 0.7:
        print("""
  POTENTIAL PAPER TITLE:
  ─────────────────────────────────────────────────────────────────────────
  "Emergent Scaling Laws in Morphogenic Holographic Intelligence:
   Evidence for Layer-Dependent Intelligence Growth"
  ─────────────────────────────────────────────────────────────────────────
  The transformer paper showed: attention scales.
  This would show:             emergent layers scale with intelligence.
  Eight pages. One graph. That's everything.
""")


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="MHI Scaling Law Experiment"
    )
    parser.add_argument("--quick",  action="store_true",
                        help="Small sizes only (10,20,30) — fast run")
    parser.add_argument("--size",   type=int, default=None,
                        help="Single grid size — debug mode")
    parser.add_argument("--hard",        action="store_true",
                        help="Include hard transitive facts (multi-hop reasoning)")
    parser.add_argument("--warmup",      type=int, default=300,
                        help="Pre-injection warmup steps (default: 300)")
    parser.add_argument("--post-warmup", type=int, default=200,
                        help="Post-injection warmup steps, lets L2 form (default: 200)")
    parser.add_argument("--seeds",       type=int, default=3,
                        help="Seeds per grid size, results averaged (default: 3)")
    parser.add_argument("--show",        action="store_true",
                        help="Open interactive plot window (requires display)")
    parser.add_argument("--save",        default="mhi_scaling_law.png",                        help="Output plot path")
    parser.add_argument("--json",   default="mhi_scaling_results.json",
                        help="Output JSON path")
    args = parser.parse_args()

    if args.size:
        # Single-grid debug run (1 seed)
        print(f"\n[Benchmark] Debug run: {args.size}×{args.size} ({'HARD' if args.hard else 'EASY'})")
        row = run_one(args.size, warmup_steps=args.warmup, verbose=True,
                      hard=args.hard, seeds=1,
                      post_warmup=getattr(args, 'post_warmup', 200))
        print(f"\nDetails ({row['correct']}/{row['total']} correct):")
        for d in row["details"]:
            status = "✓" if d["hit"] else "✗"
            ht    = d.get("hit_type", "")
            print(f"  {status} '{d['query']}' → '{d['target']}' ({ht})  "
                  f"[L2={d.get('l2_bridges',0)} L1={d.get('ab_bridges',0)-d.get('l2_bridges',0)}]")
        return

    # Full scaling experiment
    if args.quick:
        sizes   = [10, 20, 30]
        warmup  = 150
    else:
        sizes   = [10, 20, 30, 40, 60, 80, 100]
        warmup  = args.warmup

    results = run_scaling_experiment(sizes, warmup_steps=warmup, hard=args.hard,
                                     seeds=args.seeds,
                                     post_warmup=getattr(args, 'post_warmup', 200))

    # Save JSON
    safe = [{k: v for k, v in r.items() if k != "details"}
            for r in results]
    with open(args.json, "w") as f:
        json.dump(safe, f, indent=2)
    print(f"\n[Benchmark] Results saved → {args.json}")

    # Analyse
    analyse(results)

    # Plot
    plot_results(results, save_path=args.save)
    if args.show:
        matplotlib.use("TkAgg")
        plt.show()


if __name__ == "__main__":
    main()
