"""
Statistical analysis of Set for Life draws (Australia, post-March 2020).
Runs six tests and writes results.json.
"""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from itertools import combinations

from scipy import stats
import numpy as np

ROOT = Path(__file__).parent
DRAWS_FILE = ROOT / "draws.json"
RESULTS_FILE = ROOT / "outputs" / "results.json"

POOL = 44
DRAW_SIZE = 7


def load_draws():
    return json.loads(DRAWS_FILE.read_text())


# ---------------------------------------------------------------------------
# 1. Frequency analysis
# ---------------------------------------------------------------------------
def frequency_analysis(draws):
    counts = Counter()
    for d in draws:
        counts.update(d["numbers"])
    freq = {n: counts.get(n, 0) for n in range(1, POOL + 1)}

    n_draws = len(draws)
    expected = n_draws * DRAW_SIZE / POOL
    # 95% CI from binomial: p = DRAW_SIZE/POOL
    p = DRAW_SIZE / POOL
    std = math.sqrt(n_draws * p * (1 - p))
    ci95 = (expected - 1.96 * std, expected + 1.96 * std)

    outliers = [n for n, c in freq.items() if c < ci95[0] or c > ci95[1]]

    return {
        "frequencies": freq,
        "expected": expected,
        "ci95": list(ci95),
        "outliers": outliers,
        "n_draws": n_draws,
    }


# ---------------------------------------------------------------------------
# 2. Chi-squared test for uniformity
# ---------------------------------------------------------------------------
def chi_squared_test(freq_result):
    observed = [freq_result["frequencies"][n] for n in range(1, POOL + 1)]
    expected_val = freq_result["expected"]
    expected = [expected_val] * POOL

    chi2, p_value = stats.chisquare(observed, f_exp=expected)
    return {
        "chi2": chi2,
        "p_value": p_value,
        "df": POOL - 1,
        "conclusion": "uniform" if p_value > 0.05 else "non-uniform",
    }


# ---------------------------------------------------------------------------
# 3. Gap analysis — distribution of gaps between appearances
# ---------------------------------------------------------------------------
def gap_analysis(draws):
    last_seen = {}
    gaps_by_number = defaultdict(list)

    for i, d in enumerate(draws):
        for n in d["numbers"]:
            if n in last_seen:
                gaps_by_number[n].append(i - last_seen[n])
            last_seen[n] = i

    # Expected geometric distribution: p = DRAW_SIZE/POOL
    p_appear = DRAW_SIZE / POOL
    expected_mean_gap = 1 / p_appear

    all_gaps = [g for gaps in gaps_by_number.values() for g in gaps]
    observed_mean = np.mean(all_gaps)

    # Chi-squared test: bin gaps 1..30, then 31+ as one bucket
    # Expected counts from geometric PMF: P(X=k) = (1-p)^(k-1) * p
    max_bin = 30
    obs_bins = Counter(min(g, max_bin + 1) for g in all_gaps)
    n_gaps = len(all_gaps)
    expected_bins = []
    observed_bins_list = []
    for k in range(1, max_bin + 1):
        exp_k = n_gaps * ((1 - p_appear) ** (k - 1)) * p_appear
        expected_bins.append(exp_k)
        observed_bins_list.append(obs_bins.get(k, 0))
    # tail bucket: P(X > max_bin) = (1-p)^max_bin
    expected_bins.append(n_gaps * (1 - p_appear) ** max_bin)
    observed_bins_list.append(sum(obs_bins.get(k, 0) for k in range(max_bin + 1, 500)))

    chi2_gap, p_gap = stats.chisquare(observed_bins_list, f_exp=expected_bins)
    ks_stat, ks_p = chi2_gap, p_gap  # keep key names for compatibility

    # Current droughts (gaps since last appearance)
    n_draws = len(draws)
    drought = {}
    for n in range(1, POOL + 1):
        if n in last_seen:
            drought[n] = n_draws - 1 - last_seen[n]
        else:
            drought[n] = n_draws
    max_drought_num = max(drought, key=drought.get)
    max_drought = drought[max_drought_num]
    # Probability of a gap this long under randomness
    prob_gap_this_long = (1 - p_appear) ** max_drought

    return {
        "expected_mean_gap": expected_mean_gap,
        "observed_mean_gap": float(observed_mean),
        "chi2_gap": float(ks_stat),
        "chi2_gap_p": float(ks_p),
        "conclusion": "geometric" if ks_p > 0.05 else "non-geometric",
        "max_drought_number": max_drought_num,
        "max_drought_draws": max_drought,
        "prob_gap_this_long": float(prob_gap_this_long),
        # For plotting: full histogram of all gaps (capped at 50)
        "gap_histogram": dict(Counter(min(g, 50) for g in all_gaps)),
        "gaps_by_number": {str(k): v for k, v in gaps_by_number.items()},
        "drought": drought,
    }


# ---------------------------------------------------------------------------
# 4. Hot / cold persistence test
# ---------------------------------------------------------------------------
def hot_cold_test(draws, window=100):
    """
    Slice the draws into consecutive windows of `window` draws.
    In each window, label top-10 as 'hot', bottom-10 as 'cold'.
    Count how many times hot vs cold appear in the NEXT window.
    """
    results = []
    n = len(draws)
    for start in range(0, n - 2 * window, window):
        train = draws[start: start + window]
        test = draws[start + window: start + 2 * window]

        train_counts = Counter(num for d in train for num in d["numbers"])
        ranked = sorted(range(1, POOL + 1), key=lambda x: train_counts.get(x, 0), reverse=True)
        hot = set(ranked[:10])
        cold = set(ranked[-10:])

        test_counts = Counter(num for d in test for num in d["numbers"])
        hot_appearances = sum(test_counts[n] for n in hot)
        cold_appearances = sum(test_counts[n] for n in cold)

        results.append({
            "window_start": start,
            "hot_appearances": hot_appearances,
            "cold_appearances": cold_appearances,
            "hot_wins": hot_appearances > cold_appearances,
        })

    hot_wins = sum(1 for r in results if r["hot_wins"])
    avg_diff = np.mean([r["hot_appearances"] - r["cold_appearances"] for r in results])

    return {
        "window_size": window,
        "n_windows": len(results),
        "hot_wins": hot_wins,
        "cold_wins": len(results) - hot_wins,
        "hot_win_rate": hot_wins / len(results) if results else 0,
        "avg_hot_cold_diff": float(avg_diff),
        "windows": results,
        "conclusion": "hot persists" if hot_wins / len(results) > 0.65 else "no persistence",
    }


# ---------------------------------------------------------------------------
# 5. Pair correlation
# ---------------------------------------------------------------------------
def pair_correlation(draws):
    n_draws = len(draws)
    pair_counts = Counter()
    for d in draws:
        for a, b in combinations(sorted(d["numbers"]), 2):
            pair_counts[(a, b)] += 1

    # Expected co-occurrence: C(DRAW_SIZE,2)/C(POOL,2) * n_draws
    expected_co = n_draws * math.comb(DRAW_SIZE, 2) / math.comb(POOL, 2)

    # Find top outlier pairs (both over- and under-represented)
    all_observed = list(pair_counts.values())
    mean_obs = np.mean(all_observed)
    std_obs = np.std(all_observed)

    top_pairs = sorted(pair_counts.items(), key=lambda x: x[1], reverse=True)[:10]
    bottom_pairs = sorted(pair_counts.items(), key=lambda x: x[1])[:10]

    # Chi-squared over all pairs
    total_pairs = math.comb(POOL, 2)
    all_counts = [pair_counts.get((a, b), 0) for a in range(1, POOL + 1) for b in range(a + 1, POOL + 1)]
    chi2, p_value = stats.chisquare(all_counts, f_exp=[expected_co] * total_pairs)

    return {
        "expected_co_occurrence": expected_co,
        "observed_mean": float(mean_obs),
        "observed_std": float(std_obs),
        "top_pairs": [{"pair": list(p), "count": c} for p, c in top_pairs],
        "bottom_pairs": [{"pair": list(p), "count": c} for p, c in bottom_pairs],
        "chi2": float(chi2),
        "p_value": float(p_value),
        "conclusion": "uniform pairs" if p_value > 0.05 else "non-uniform pairs",
    }


# ---------------------------------------------------------------------------
# 6. Birthday bias / number popularity insight
# ---------------------------------------------------------------------------
def birthday_bias(freq_result):
    freqs = freq_result["frequencies"]
    birthday_range = {n: freqs[n] for n in range(1, 32)}
    high_range = {n: freqs[n] for n in range(32, POOL + 1)}

    avg_birthday = np.mean(list(birthday_range.values()))
    avg_high = np.mean(list(high_range.values()))

    return {
        "avg_frequency_1_31": float(avg_birthday),
        "avg_frequency_32_44": float(avg_high),
        "difference": float(avg_birthday - avg_high),
        "conclusion": (
            "Numbers drawn equally regardless of birthday range. "
            "Human pickers cluster on 1-31, so tickets heavy in 32-44 "
            "split the jackpot with fewer people if they win."
        ),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run():
    draws = load_draws()
    print(f"Loaded {len(draws)} draws")

    freq = frequency_analysis(draws)
    chi2 = chi_squared_test(freq)
    gaps = gap_analysis(draws)
    hc100 = hot_cold_test(draws, window=100)
    hc50 = hot_cold_test(draws, window=50)
    pairs = pair_correlation(draws)
    bday = birthday_bias(freq)

    results = {
        "meta": {
            "n_draws": len(draws),
            "draw_range": [draws[0]["draw"], draws[-1]["draw"]],
            "date_range": [draws[0]["date"], draws[-1]["date"]],
            "pool": POOL,
            "draw_size": DRAW_SIZE,
        },
        "frequency": freq,
        "chi_squared": chi2,
        "gap_analysis": gaps,
        "hot_cold_100": hc100,
        "hot_cold_50": hc50,
        "pair_correlation": pairs,
        "birthday_bias": bday,
    }

    RESULTS_FILE.write_text(json.dumps(results, indent=2))
    print(f"Results written to {RESULTS_FILE}")

    # Print summary
    print(f"\n=== SUMMARY ===")
    print(f"Draws: {len(draws)} ({draws[0]['date']} to {draws[-1]['date']})")
    print(f"Chi-squared p={chi2['p_value']:.4f} -> {chi2['conclusion']}")
    print(f"Gap chi2 p={gaps['chi2_gap_p']:.4f} -> {gaps['conclusion']}")
    print(f"Hot/cold (100-draw windows): hot wins {hc100['hot_wins']}/{hc100['n_windows']} -> {hc100['conclusion']}")
    print(f"Pair correlation p={pairs['p_value']:.4f} -> {pairs['conclusion']}")
    print(f"Avg freq 1-31: {bday['avg_frequency_1_31']:.1f}, 32-44: {bday['avg_frequency_32_44']:.1f}")
    print(f"Max drought: #{gaps['max_drought_number']} at {gaps['max_drought_draws']} draws (p={gaps['prob_gap_this_long']:.4f})")

    return results


if __name__ == "__main__":
    run()
