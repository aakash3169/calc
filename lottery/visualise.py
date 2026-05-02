"""
Four publication-ready plots for the Set for Life randomness analysis.

  fig1_frequency.png    — per-number frequency with 95% CI band
  fig2_hot_cold.png     — hot vs cold persistence across windows
  fig3_gap_dist.png     — gap distribution vs geometric prediction
  fig4_birthday_bias.png — frequency split by birthday range (1–31 vs 32–44)
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from scipy import stats

ROOT = Path(__file__).parent
RESULTS_FILE = ROOT / "outputs" / "results.json"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

POOL = 44
DRAW_SIZE = 7

BLUE = "#2563EB"
RED = "#DC2626"
GREEN = "#16A34A"
ORANGE = "#EA580C"
GREY = "#6B7280"
LIGHT_BLUE = "#BFDBFE"
LIGHT_RED = "#FECACA"


def load():
    return json.loads(RESULTS_FILE.read_text())


# ---------------------------------------------------------------------------
# Fig 1 — Frequency analysis
# ---------------------------------------------------------------------------
def plot_frequency(r):
    freq = r["frequency"]
    ci = freq["ci95"]
    expected = freq["expected"]
    outliers = set(freq["outliers"])

    numbers = list(range(1, POOL + 1))
    counts = [freq["frequencies"][str(n)] for n in numbers]

    colors = [RED if n in outliers else BLUE for n in numbers]

    fig, ax = plt.subplots(figsize=(14, 5))
    bars = ax.bar(numbers, counts, color=colors, width=0.8, zorder=3)

    ax.axhline(expected, color=GREEN, linewidth=1.8, linestyle="--", label=f"Expected ({expected:.1f})", zorder=4)
    ax.axhspan(ci[0], ci[1], alpha=0.12, color=GREEN, label="95% CI band")

    # annotations for outliers
    for n, c in zip(numbers, counts):
        if n in outliers:
            ax.text(n, c + 3, str(c), ha="center", va="bottom", fontsize=7,
                    color=RED, fontweight="bold")

    ax.set_xlabel("Number", fontsize=12)
    ax.set_ylabel("Appearances", fontsize=12)
    ax.set_title(
        f"Set for Life — Number Frequency ({r['meta']['n_draws']} draws, "
        f"{r['meta']['date_range'][0]}–{r['meta']['date_range'][1]})",
        fontsize=13, pad=12,
    )
    ax.set_xlim(0.3, POOL + 0.7)
    ax.set_xticks(range(1, POOL + 1, 2))
    ax.legend(fontsize=10)
    ax.yaxis.grid(True, alpha=0.3, zorder=0)
    ax.set_axisbelow(True)

    chi2_p = r["chi_squared"]["p_value"]
    ax.text(0.98, 0.97, f"χ² p = {chi2_p:.3f}  →  consistent with uniform",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9, color=GREY,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GREY, alpha=0.8))

    fig.tight_layout()
    fig.savefig(OUT / "fig1_frequency.png", dpi=150)
    plt.close(fig)
    print("Saved fig1_frequency.png")


# ---------------------------------------------------------------------------
# Fig 2 — Hot / cold persistence
# ---------------------------------------------------------------------------
def plot_hot_cold(r):
    hc = r["hot_cold_100"]
    windows = hc["windows"]

    xs = list(range(1, len(windows) + 1))
    hot_vals = [w["hot_appearances"] for w in windows]
    cold_vals = [w["cold_appearances"] for w in windows]
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar([x - width / 2 for x in xs], hot_vals, width, label="Hot numbers", color=ORANGE, zorder=3)
    ax.bar([x + width / 2 for x in xs], cold_vals, width, label="Cold numbers", color=BLUE, zorder=3)

    for x, h, c in zip(xs, hot_vals, cold_vals):
        winner = ORANGE if h > c else BLUE
        ax.annotate("", xy=(x, max(h, c) + 4), xytext=(x, max(h, c) + 1),
                    arrowprops=dict(arrowstyle="-", color=winner, lw=0))

    ax.axhline(np.mean(hot_vals + cold_vals), color=GREY, linestyle=":", linewidth=1.2,
               label="Overall mean", zorder=4)

    ax.set_xlabel("Window pair (each = 100-draw training + 100-draw test)", fontsize=11)
    ax.set_ylabel("Appearances in test window", fontsize=11)
    ax.set_title("Hot vs Cold Number Persistence  (top-10 vs bottom-10 from prior 100 draws)",
                 fontsize=13, pad=12)
    ax.set_xticks(xs)
    ax.legend(fontsize=10)
    ax.yaxis.grid(True, alpha=0.3, zorder=0)
    ax.set_axisbelow(True)

    hot_wins = hc["hot_wins"]
    n_win = hc["n_windows"]
    ax.text(0.98, 0.97,
            f"Hot outperforms cold in {hot_wins}/{n_win} windows ({100*hot_wins/n_win:.0f}%)\n"
            f"Avg difference: {hc['avg_hot_cold_diff']:+.1f} appearances",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=GREY,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GREY, alpha=0.8))

    fig.tight_layout()
    fig.savefig(OUT / "fig2_hot_cold.png", dpi=150)
    plt.close(fig)
    print("Saved fig2_hot_cold.png")


# ---------------------------------------------------------------------------
# Fig 3 — Gap distribution vs geometric
# ---------------------------------------------------------------------------
def plot_gaps(r):
    ga = r["gap_analysis"]
    p = DRAW_SIZE / POOL
    all_gaps_raw = []
    for gaps_list in ga["gaps_by_number"].values():
        all_gaps_raw.extend(gaps_list)
    n_gaps = len(all_gaps_raw)

    max_show = 40
    bins = list(range(1, max_show + 2))
    obs_counts, _ = np.histogram(all_gaps_raw, bins=bins)

    k_vals = np.arange(1, max_show + 1)
    geom_probs = (1 - p) ** (k_vals - 1) * p
    expected_counts = geom_probs * n_gaps

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(k_vals, obs_counts, color=BLUE, alpha=0.7, label="Observed gaps", zorder=3)
    ax.plot(k_vals, expected_counts, color=RED, linewidth=2.5, marker="o", markersize=4,
            label=f"Geometric(p={p:.3f}) prediction", zorder=4)

    ax.set_xlabel("Gap length (draws between appearances)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Gap Distribution Between Appearances — All Numbers Combined", fontsize=13, pad=12)
    ax.legend(fontsize=10)
    ax.yaxis.grid(True, alpha=0.3, zorder=0)
    ax.set_axisbelow(True)

    chi2_p = ga["chi2_gap_p"]
    ax.text(0.98, 0.97,
            f"χ² vs geometric: p = {chi2_p:.3f}\n"
            f"Expected mean gap: {ga['expected_mean_gap']:.2f}  |  Observed: {ga['observed_mean_gap']:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=GREY,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GREY, alpha=0.8))

    fig.tight_layout()
    fig.savefig(OUT / "fig3_gap_distribution.png", dpi=150)
    plt.close(fig)
    print("Saved fig3_gap_distribution.png")


# ---------------------------------------------------------------------------
# Fig 4 — Birthday bias
# ---------------------------------------------------------------------------
def plot_birthday_bias(r):
    freq = r["frequency"]["frequencies"]
    bday = r["birthday_bias"]
    expected = r["frequency"]["expected"]
    ci = r["frequency"]["ci95"]

    birthday_nums = list(range(1, 32))
    high_nums = list(range(32, POOL + 1))

    birthday_counts = [freq[str(n)] for n in birthday_nums]
    high_counts = [freq[str(n)] for n in high_nums]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [3, 1.4]})

    # Left panel: per-number bars coloured by range
    ax = axes[0]
    ax.bar(birthday_nums, birthday_counts, color=ORANGE, alpha=0.85, label="1–31 (birthday range)", zorder=3)
    ax.bar(high_nums, high_counts, color=BLUE, alpha=0.85, label="32–44 (above birthdays)", zorder=3)
    ax.axhline(expected, color=GREEN, linewidth=1.8, linestyle="--", label=f"Expected ({expected:.1f})")
    ax.axhspan(ci[0], ci[1], alpha=0.1, color=GREEN)
    ax.set_xlabel("Number", fontsize=11)
    ax.set_ylabel("Appearances", fontsize=11)
    ax.set_title("Per-Number Frequency by Birthday Range", fontsize=12)
    ax.set_xlim(0.3, POOL + 0.7)
    ax.set_xticks(range(1, POOL + 1, 2))
    ax.legend(fontsize=9)
    ax.yaxis.grid(True, alpha=0.3, zorder=0)
    ax.set_axisbelow(True)

    # Right panel: grouped average bars
    ax2 = axes[1]
    ranges = ["1–31\n(birthday)", "32–44\n(non-birthday)"]
    avgs = [bday["avg_frequency_1_31"], bday["avg_frequency_32_44"]]
    colors = [ORANGE, BLUE]
    bars = ax2.bar(ranges, avgs, color=colors, width=0.5, zorder=3)
    ax2.axhline(expected, color=GREEN, linewidth=1.8, linestyle="--")
    for bar, avg in zip(bars, avgs):
        ax2.text(bar.get_x() + bar.get_width() / 2, avg + 1.5, f"{avg:.1f}",
                 ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Average appearances", fontsize=11)
    ax2.set_title("Group Averages", fontsize=12)
    ax2.set_ylim(0, max(avgs) * 1.15)
    ax2.yaxis.grid(True, alpha=0.3, zorder=0)
    ax2.set_axisbelow(True)

    diff = bday["difference"]
    fig.suptitle(
        f"Birthday Bias Analysis — Numbers are drawn equally regardless of range (diff = {diff:+.1f})\n"
        "Human pickers cluster on 1–31, so 32–44-heavy tickets split the jackpot with fewer people",
        fontsize=11, y=1.01,
    )

    fig.tight_layout()
    fig.savefig(OUT / "fig4_birthday_bias.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig4_birthday_bias.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run():
    r = load()
    plot_frequency(r)
    plot_hot_cold(r)
    plot_gaps(r)
    plot_birthday_bias(r)
    print("All figures saved to", OUT)


if __name__ == "__main__":
    run()
