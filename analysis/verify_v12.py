"""Check fresh runs against published precision, independently of training."""
import json
import sys
import compute_main_tables_and_stats as stats


def verify(published=True):
    if published:
        stats.ROUTE_A = stats.PROJECT / 'published/routeA_10seed'
        stats.BASELINES = stats.PROJECT / 'published/baselines_10seed'
        stats.OUT_DIR = stats.ROOT / 'audit_published'
    stats.main(stats.OUT_DIR)
    if published:
        for name in ('comparison_10seed_all.csv', 'wilcoxon_10seed_all.csv', 'statistical_tests_summary.json'):
            expected = stats.PROJECT / 'published/final_summary_routeA_10seed' / name
            if expected.read_text(encoding='utf-8') != (stats.OUT_DIR / name).read_text(encoding='utf-8'):
                print(f'Note: {name} differs at full precision or in serialization. Checking printed values.')
    ref = json.loads((stats.PROJECT / "configs/reference_tables.json").read_text(encoding="utf-8"))
    summary = json.loads((stats.OUT_DIR / "statistical_tests_summary.json").read_text(encoding="utf-8"))
    data, variants = stats.load_runs()
    errors = []
    checks = 0

    def compare(number, row, index, value):
        nonlocal checks
        expected = ref[str(number)][row][index]
        checks += 1
        if expected != value:
            errors.append(f"Table {number}, {row}, column {index+2}: {value} vs {expected}")

    fmt = stats.display
    for i, ds in enumerate(stats.DATASETS):
        label = stats.DS_LABELS[ds]
        cfg = json.loads((stats.ROUTE_A / ds / "best_config.json").read_text())["config"]
        for j, key in enumerate(["k", "nu", "gamma", "lambda", "alpha", "beta", "xi"]):
            compare(3, label, j, f"{cfg[key]:g}")
        compare(3, label, 7, str(cfg["r"]))
        for start, series in [(4, data[ds]), (9, variants[ds])]:
            for method, scores in series.items():
                for m, metric in enumerate(stats.METRICS):
                    a = scores[metric]
                    compare(start+m, method, i, fmt(a.mean()) + "±" + fmt(a.std(ddof=1)))
        if published:
            for method, scores in data[ds].items():
                compare(7, method, i, fmt(scores["Sec"].mean()))
        for j, v in enumerate("BCDEFG"):
            entry = summary["wilcoxon"]["ablation"]["tests"][ds][v]
            stars = "**" if entry["p"] < .01 else "*" if entry["p"] < .05 else ""
            prefix = "+" if entry["delta_pp"] > 0 else ""
            compare(12, label, j, prefix + fmt(entry["delta_pp"]) + "±" + fmt(entry["sd_pp"]) + stars)

    for metric, entry in summary["friedman"].items():
        ranks = entry["avg_ranks"]
        baseline = min(stats.BASE_METHODS, key=ranks.get)
        row = [fmt(ranks["TMANTR"]), f"{baseline} ({fmt(ranks[baseline])})",
               fmt(entry["median_gain_pp"]), fmt(entry["chi2_f"]), f"{entry['p_holm']:.5f}",
               f"{fmt(entry['f_id'])} ({entry['p_id']:.2e})"]
        for j, value in enumerate(row):
            compare(13, metric, j, value)
    print(f"{checks-len(errors)}/{checks} published cells match. Historical timings checked: {published}")
    if errors:
        sys.exit("\n".join(errors))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Check local MATLAB runs instead of archived results")
    verify(not parser.parse_args().fresh)
