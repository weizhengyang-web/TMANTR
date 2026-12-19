"""Reproduce the V12 Route A tables and significance tests from ten paired seeds."""
import csv
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
from scipy import stats

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "results"
ROUTE_A = ROOT / "routeA_10seed"
BASELINES = ROOT / "baselines_10seed"
OUT_DIR = ROOT / "final_summary_routeA_10seed"
SEEDS = tuple(range(1, 11))
METRICS = ("ACC", "NMI", "ARI")
VARIANTS = "ABCDEFG"
N_PERM = 99999
PERM_SEED = 42

DATASETS = ["Yale", "ORL", "GT", "Faces94", "COIL20", "COIL100_first20"]
DS_LABELS = {
    "Yale": "Yale",
    "ORL": "ORL",
    "GT": "GT",
    "Faces94": "Faces94",
    "COIL20": "COIL20",
    "COIL100_first20": "COIL100",
}
BASE_METHODS = [
    "K-means", "NMF", "GNMF", "NTR-MU", "GNTR-MU",
    "HGNTR-MU", "AGRNTR", "R-CDC", "N-DSC",
]
ALL_METHODS = BASE_METHODS + ["TMANTR"]


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def paired_series(rows, dataset, name, *, ablation=False):
    """Align by seed ID, rejecting duplicates and missing or mislabelled runs."""
    ordered = sorted(rows, key=lambda row: int(row["Seed"]))
    if (tuple(int(row["Seed"]) for row in ordered) != SEEDS
            or any(row["Dataset"] != dataset for row in ordered)
            or (not ablation and any(row["Method"] != name for row in ordered))):
        raise ValueError(f"{dataset}/{name}: expected one matching run for each seed 1-10")
    columns = dict(zip(METRICS, METRICS))
    columns["Sec"] = "Seconds" if ablation else "TotalSec"
    result = {key: np.array([float(row[col]) for row in ordered])
              for key, col in columns.items()}
    if not all(np.isfinite(values).all() for values in result.values()):
        raise ValueError(f"{dataset}/{name}: non-finite metric")
    return result


def load_runs():
    data, variants = {}, {}
    for ds in DATASETS:
        data[ds] = {}
        for method in BASE_METHODS:
            path = BASELINES / ds / (method.replace("-", "_") + "_runs.csv")
            data[ds][method] = paired_series(read_rows(path), ds, method)
        rows = read_rows(ROUTE_A / ds / "ablation_AG_10seed_runs.csv")
        variants[ds] = {
            v: paired_series([row for row in rows if row["Variant"] == v], ds, v, ablation=True)
            for v in VARIANTS
        }
        # Table 7 uses the separate complete-model run times, not the search times.
        data[ds]["TMANTR"] = variants[ds]["A"]
        config = json.loads((ROUTE_A / ds / "best_config.json").read_text(encoding="utf-8"))
        for metric in METRICS:
            if not math.isclose(data[ds]["TMANTR"][metric].mean(), config[metric + "_mean"],
                                abs_tol=1e-8, rel_tol=0):
                raise ValueError(f"{ds}: variant A disagrees with selected {metric} mean")
    return data, variants


def matched_counts(acc, n):
    """Recover the integer numerator of each reported percentage before subtraction."""
    scaled = np.asarray(acc) * (n / 100.0)
    counts = np.rint(scaled)
    if (not np.isfinite(scaled).all() or np.any((counts < 0) | (counts > n))
            or not np.allclose(scaled, counts, rtol=0, atol=1e-8)):
        raise ValueError(f"ACC does not correspond to integer matches for n={n}")
    return counts.astype(np.int64)


def exact_wilcoxon_tie_aware(diffs):
    """Two-sided conditional sign-flip test on nonzero paired differences."""
    d = np.asarray(diffs)
    d = d[d != 0]
    if d.size == 0:
        return 1.0
    # Twice the average ranks are integers, including every tied group.
    ranks = (2 * stats.rankdata(np.abs(d), method="average")).astype(np.int64)
    observed = abs(np.sign(d) @ ranks)
    sums = np.array([0], dtype=np.int64)
    for rank in ranks:
        sums = np.concatenate((sums - rank, sums + rank))
    return float(np.mean(np.abs(sums) >= observed))


def display(value):
    """V12: round half up once for display, suppressing floating-point noise at ties."""
    rounded = Decimal(f"{value:.12f}").quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return str(rounded) if rounded else "0.00"


def friedman_perm(mat, n_perm=99999, seed=42):
    """mat: (N_datasets, K_methods) higher is better."""
    N, K = mat.shape
    ranks = np.zeros_like(mat)
    for i in range(N):
        # rank 1 = best (highest value)
        ranks[i] = stats.rankdata(-mat[i], method="average")
    avg_ranks = ranks.mean(axis=0)
    # Classical chi2_F
    chi2_f = (12.0 * N / (K * (K + 1))) * (np.sum(avg_ranks ** 2) - K * (K + 1) ** 2 / 4.0)
    # Permutation test (randomly permute within each row)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm_ranks = np.empty_like(ranks)
        for i in range(N):
            perm_ranks[i] = rng.permutation(ranks[i])
        pr_mean = perm_ranks.mean(axis=0)
        stat_p = (12.0 * N / (K * (K + 1))) * (np.sum(pr_mean ** 2) - K * (K + 1) ** 2 / 4.0)
        if stat_p >= chi2_f - 1e-12:
            ge += 1
    p_perm = (ge + 1.0) / (n_perm + 1.0)
    # Asymptotic chi2 p-value & Iman-Davenport F
    p_chi2 = 1.0 - stats.chi2.cdf(chi2_f, df=K - 1)
    f_id = ((N - 1) * chi2_f) / max(N * (K - 1) - chi2_f, 1e-12)
    p_id = 1.0 - stats.f.cdf(f_id, dfn=K - 1, dfd=(K - 1) * (N - 1))
    # Nemenyi CD (alpha=0.05, q_0.05 for K=10 is 3.164)
    q_05 = 3.164
    cd_05 = q_05 * math.sqrt(K * (K + 1) / (6.0 * N))
    return {
        "avg_ranks": avg_ranks,
        "chi2_f": chi2_f,
        "p_perm": p_perm,
        "p_chi2": p_chi2,
        "f_id": f_id,
        "p_id": p_id,
        "cd_05": cd_05,
    }


def holm_adjust(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m)
    prev = 0.0
    for rank_idx, orig_idx in enumerate(order):
        val = min(1.0, (m - rank_idx) * pvals[orig_idx])
        val = max(val, prev)
        adj[orig_idx] = val
        prev = val
    return adj


def acc_family(groups, reference, opponents, sizes):
    """Correct the 54 baseline and 36 ablation comparisons as separate families."""
    tests = {}
    for ds in DATASETS:
        n = sizes[ds]
        ref = matched_counts(groups[ds][reference]["ACC"], n)
        tests[ds] = {}
        for name in opponents:
            diff = ref - matched_counts(groups[ds][name]["ACC"], n)
            tests[ds][name] = {
                "nonzero_pairs": int(np.count_nonzero(diff)),
                # Reduce in counts first so cancelling pairs give exactly zero.
                "delta_pp": float(diff.mean() * 100 / n),
                "sd_pp": float(diff.std(ddof=1) * 100 / n),
                "p": exact_wilcoxon_tie_aware(diff),
            }
        pairs = list(tests[ds].values())
        for pair, adj in zip(pairs, holm_adjust([pair["p"] for pair in pairs])):
            pair["holm_within_dataset"] = float(adj)

    pairs = [pair for row in tests.values() for pair in row.values()]
    raw = [pair["p"] for pair in pairs]
    for pair, holm, bh in zip(pairs, holm_adjust(raw), stats.false_discovery_control(raw, method="bh")):
        pair["holm_global"] = float(holm)
        pair["bh_global"] = float(bh)

    counts = {}
    for field in ("p", "holm_within_dataset", "holm_global", "bh_global"):
        wins = sum(pair[field] < 0.05 and pair["delta_pp"] > 0 for pair in pairs)
        losses = sum(pair[field] < 0.05 and pair["delta_pp"] < 0 for pair in pairs)
        counts[field] = {"wins": wins, "losses": losses, "nonsignificant": len(pairs)-wins-losses}
    return {"reference": reference, "n_comparisons": len(pairs), "counts_at_0_05": counts,
            "tests": tests}


def cross_dataset_sign_tests(tests):
    """V12 Section 5.8: each dataset contributes one ACC result per baseline."""
    results = {}
    for method in BASE_METHODS:
        deltas = [tests[ds][method]["delta_pp"] for ds in DATASETS]
        wins = sum(x > 0 for x in deltas)
        losses = sum(x < 0 for x in deltas)
        p = stats.binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
        results[method] = {"wins": wins, "losses": losses, "p": float(p)}
    adjusted = holm_adjust([item["p"] for item in results.values()])
    for item, p in zip(results.values(), adjusted):
        item["p_holm"] = float(p)
    return results


def wilcoxon_rows(data, tests):
    """Preserve the long CSV schema. V12's matched-count rule applies only to ACC."""
    rows = []
    for method in BASE_METHODS:
        cells = []
        for ds in DATASETS:
            for metric in METRICS:
                x, y = data[ds]["TMANTR"][metric], data[ds][method][metric]
                delta = (x - y).mean()
                if metric == "ACC":
                    pair = tests[ds][method]
                    p = pair["p"]
                    delta = pair["delta_pp"]
                    stars = "**" if p < .01 else "*" if p < .05 else ""
                    cells.append(f"{DS_LABELS[ds]} {display(delta)}{stars} (p={p:.4f})")
                else:
                    # Retain the existing supplementary NMI and ARI calculations.
                    p = (1.0 if np.all(np.abs(x-y) < 1e-12) else
                         stats.wilcoxon(x, y, alternative="two-sided", method="exact").pvalue)
                rows.append({
                    "Metric": metric, "Dataset": ds, "Baseline": method,
                    "TMANTR_mean": display(x.mean()), "Base_mean": display(y.mean()),
                    "Delta": ("+" if delta > 0 else "") + display(delta),
                    "Wilcoxon_p": f"{p:.5f}",
                })
        print(f"vs {method:9s}: " + " | ".join(cells))
    return rows


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(out_dir=OUT_DIR):
    out_dir = Path(out_dir)
    data, variants = load_runs()
    inputs = json.loads((PROJECT / "configs" / "datasets.json").read_text(encoding="utf-8"))
    sizes = {ds: inputs[ds]["Shape"][-1] for ds in DATASETS}
    baseline = acc_family(data, "TMANTR", BASE_METHODS, sizes)
    ablation = acc_family(variants, "A", VARIANTS[1:], sizes)

    # Save unified long CSV (10 methods x 6 datasets)
    long_rows = []
    for metric in ["ACC", "NMI", "ARI", "Sec"]:
        for m in ALL_METHODS:
            for ds in DATASETS:
                arr = data[ds][m][metric]
                long_rows.append({
                    "Metric": metric,
                    "Method": m,
                    "Dataset": ds,
                    "Mean": f"{arr.mean():.4f}",
                    "SD": f"{arr.std(ddof=1):.4f}",
                })
    # Print Tables 4-6 + Runtime
    for metric in ["ACC", "NMI", "ARI"]:
        print("\n" + "=" * 105)
        print(f"TABLE ({metric} %, 10-seed Mean +- SD)")
        print("=" * 105)
        hdr = f"{'Method':12s} | " + " | ".join(f"{DS_LABELS[d]:>12s}" for d in DATASETS) + " |   Avg"
        print(hdr)
        print("-" * len(hdr))
        for m in ALL_METHODS:
            means = [data[d][m][metric].mean() for d in DATASETS]
            stds = [data[d][m][metric].std(ddof=1) for d in DATASETS]
            cells = [f"{display(mu):>5}+-{display(sd):>4}" for mu, sd in zip(means, stds)]
            print(f"{m:12s} | " + " | ".join(f"{c:>12s}" for c in cells) + f" | {np.mean(means):5.2f}")

    # Runtime Table
    print("\n" + "=" * 105)
    print("RUNTIME TABLE (Mean Total Seconds per Run, 10 seeds)")
    print("=" * 105)
    hdr = f"{'Method':12s} | " + " | ".join(f"{DS_LABELS[d]:>10s}" for d in DATASETS) + " |    Avg(s)"
    print(hdr)
    print("-" * len(hdr))
    for m in ALL_METHODS:
        secs = [data[d][m]["Sec"].mean() for d in DATASETS]
        print(f"{m:12s} | " + " | ".join(f"{display(s):>10}" for s in secs) + f" | {np.mean(secs):9.2f}")

    # Statistical tests (Table 13 + per-dataset 10-seed paired Wilcoxon)
    print("\n" + "=" * 105)
    print("STATISTICAL TESTS: FRIEDMAN PERMUTATION + HOLM + IMAN-DAVENPORT + NEMENYI CD")
    print("=" * 105)
    fried_results = {}
    raw_p_perm = []
    for metric in ["ACC", "NMI", "ARI"]:
        mat = np.array([[data[d][m][metric].mean() for m in ALL_METHODS] for d in DATASETS])
        res = friedman_perm(mat, n_perm=N_PERM, seed=PERM_SEED)
        res["median_gain_pp"] = float(np.median(mat[:, -1] - mat[:, :-1].max(axis=1)))
        fried_results[metric] = res
        raw_p_perm.append(res["p_perm"])
    holm_p_perm = holm_adjust(raw_p_perm)
    for idx, metric in enumerate(["ACC", "NMI", "ARI"]):
        res = fried_results[metric]
        tm_rank = res["avg_ranks"][-1]
        best_base_idx = int(np.argmin(res["avg_ranks"][:-1]))
        print(f"{metric}: chi2_F={res['chi2_f']:.2f} | p_perm={res['p_perm']:.5f} (Holm={holm_p_perm[idx]:.5f}) | "
              f"F_ID={res['f_id']:.2f} (p={res['p_id']:.2e}) | CD_0.05={res['cd_05']:.2f} | "
              f"TMANTR avg rank={tm_rank:.2f} (best baseline: {BASE_METHODS[best_base_idx]}={res['avg_ranks'][best_base_idx]:.2f})")
        rank_str = ", ".join(f"{m}:{r:.2f}" for m, r in zip(ALL_METHODS, res["avg_ranks"]))
        print(f"    Ranks: {rank_str}")

    print("\nPAIRED ACC WILCOXON (TMANTR minus baseline, percentage points)")
    wilcox_rows = wilcoxon_rows(data, baseline["tests"])
    for name, family in (("Baseline", baseline), ("Ablation", ablation)):
        print(name, family["counts_at_0_05"])

    # Save summary JSON for plotting
    summary_json = {
        "datasets": DATASETS,
        "methods": ALL_METHODS,
        "friedman_permutations": N_PERM,
        "friedman_seed": PERM_SEED,
        "acc_sign_tests": cross_dataset_sign_tests(baseline["tests"]),
        "wilcoxon": {
            "metric": "ACC",
            "seeds": list(SEEDS),
            "sample_sizes": sizes,
            "method": "Two-sided exact sign flips on nonzero matched-count differences with average ranks",
            "baseline": baseline,
            "ablation": ablation,
        },
        "friedman": {
            m: {
                "median_gain_pp": fried_results[m]["median_gain_pp"],
                "chi2_f": float(fried_results[m]["chi2_f"]),
                "p_perm": float(fried_results[m]["p_perm"]),
                "p_holm": float(holm_p_perm[i]),
                "f_id": float(fried_results[m]["f_id"]),
                "p_id": float(fried_results[m]["p_id"]),
                "cd_05": float(fried_results[m]["cd_05"]),
                "avg_ranks": {ALL_METHODS[j]: float(fried_results[m]["avg_ranks"][j]) for j in range(len(ALL_METHODS))},
            }
            for i, m in enumerate(["ACC", "NMI", "ARI"])
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    save_csv(out_dir / "comparison_10seed_all.csv", long_rows)
    save_csv(out_dir / "wilcoxon_10seed_all.csv", wilcox_rows)
    with (out_dir / "statistical_tests_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary_json, stream, indent=2, allow_nan=False)
    print(f"\nSaved complete tables & stats to {out_dir}")


if __name__ == "__main__":
    main()
