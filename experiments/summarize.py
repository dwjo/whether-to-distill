"""Summarize the result files into the paper's comparisons.

  --policy   result files pooled into the policy comparison (Tables 1 and 3)
  --sweep    a ridge result file compared with the validation grid search (Table 13)
  --noise    the label-noise result file (Section 6.4, Table 4 and Figure 2)

Gains are 100 * (R_sup - R) / R_sup with R the unclipped squared error.
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from cmkd.rule import deployed_weight


def load(path):
    return json.load(open(path))


def gains(rows, risks):
    sup = np.array([r["risk"]["0.0"] for r in rows])
    return 100 * (sup - np.asarray(risks)) / sup


def by_direction(rows, g):
    d = defaultdict(list)
    for r, x in zip(rows, g):
        d[r["dataset"]].append(x)
    return {k: float(np.mean(v)) for k, v in d.items()}


def line(name, rows, g):
    per = by_direction(rows, g)
    worst = min(per.values())
    hurt = sum(v < 0 for v in per.values())
    return f"  {name:<28}{np.mean(g):+8.2f}%{worst:+11.2f}%{hurt:>6}/{len(per)}"


def at(row, lam):
    grid = {float(k): v for k, v in row["risk"].items()}
    return grid[min(grid, key=lambda g: abs(g - lam))]


def pooled(files):
    cells, seen, excluded = [], set(), 0
    for path in files:
        for r in load(path)["rows"]:
            if r["D"] <= 0:
                excluded += 1
                continue
            sig = (r["dataset"], r["seed"], r["n"],
                   tuple(sorted((k, round(v, 12)) for k, v in r["risk"].items())))
            if sig in seen:
                continue
            seen.add(sig)
            cells.append(r)
    return cells, excluded


def policy(files):
    print("\nAsymmetry: gain at the best grid weight and at lam = 0.5")
    for path in files:
        R = load(path)
        rows = R["rows"]
        best = gains(rows, [min(r["risk"].values()) for r in rows])
        half = gains(rows, [r["risk"]["0.5"] for r in rows])
        print(f"  {path:<40}{len(rows):>6} cells  best {best.mean():+6.2f}%  "
              f"lam=0.5 {half.mean():+7.2f}%  ratio {abs(half.mean()) / best.mean():.1f}x")

    cells, excluded = pooled(files)
    live = [r for r in cells if min(r["risk"].values()) < r["risk"]["0.0"] * (1 - 1e-6)]
    print(f"\nPolicy comparison ({len(cells)} cells, {excluded} with D_hat <= 0 excluded)")
    for label, rows in (("live settings", live), ("all settings", cells)):
        print(f"\n  {label} ({len(rows)} cells)          mean   worst dir.    hurt")
        arms = {
            "always, lam = 0.5": [r["risk"]["0.5"] for r in rows],
            "never distill": [r["risk"]["0.0"] for r in rows],
            "skip if G_hat(0.5) < 0": [r["risk"]["0.0"] if r["A"] - 0.25 * r["D"] < 0
                                       else r["risk"]["0.5"] for r in rows],
            "ours": [at(r, deployed_weight(r["A"], r["D"], r["shrink"],
                                           sorted(float(k) for k in r["risk"])))
                     for r in rows],
            "best per cell, grid search": [min(r["risk"].values()) for r in rows],
        }
        for name, risks in arms.items():
            print(line(name, rows, gains(rows, risks)))


def sweep(path):
    rows = [r for r in load(path)["rows"] if "sweep_refit" in r]
    print(f"\nValidation grid search ({len(rows)} cells)")
    budgets = sorted({r["n"] for r in rows})
    print("  " + " " * 30 + "".join(f"n={n:<8}" for n in budgets) + "worst cell  worst dir.")
    arms = {"distill at lam = 0.5": [r["risk"]["0.5"] for r in rows],
            "grid search, without refit": [r["sweep_holdout"] for r in rows],
            "grid search, then refit": [r["sweep_refit"] for r in rows],
            "ours": [at(r, r["weight"]) for r in rows]}
    N = np.array([r["n"] for r in rows])
    for name, risks in arms.items():
        g = gains(rows, risks)
        cols = "".join(f"{g[N == n].mean():+8.2f}% " for n in budgets)
        print(f"  {name:<30}{cols}{g.min():+9.2f}%{min(by_direction(rows, g).values()):+10.2f}%")


def noise(path):
    rows = load(path)["rows"]
    print(f"\nControlled label noise ({len(rows)} rows)")
    levels = sorted({r["noise_c"] for r in rows})
    print("  " + " " * 30 + "".join(f"c={c:<8}" for c in levels))
    for name, key, pct in (("optimal weight", "lam_opt", False),
                           ("our weight before shrinkage", "lam_plug", False),
                           ("ours", "ours", True), ("best weight per cell", "best", True)):
        vals = [np.mean([r[key] for r in rows if r["noise_c"] == c]) for c in levels]
        print(f"  {name:<30}" + "".join((f"{v:+8.2f}% " if pct else f"{v:8.2f}  ") for v in vals))

    cell = lambda r: (r["dataset"], r["seed"], r["n"])
    base = {cell(r): r for r in rows if r["noise_c"] == 0}
    noisy = defaultdict(list)
    for r in rows:
        if r["noise_c"] > 0:
            noisy[cell(r) + (r["noise_c"],)].append(r)
    G = lambda r, lam: 2 * lam * r["curve_a"] - lam * lam * r["curve_d"]
    x, y = [], []
    for k, rs in noisy.items():
        for lam in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
            y.append(np.mean([G(r, lam) for r in rs]) - G(base[k[:3]], lam))
            x.append(rs[0]["predicted_shift"] * lam * (2 - lam))
    x, y = np.asarray(x), np.asarray(y)
    slope = float(np.sum(x * y) / np.sum(x * x))
    r2 = float(1 - np.sum((y - slope * x) ** 2) / np.sum((y - y.mean()) ** 2))
    print(f"\n  measured against predicted gain shift: slope {slope:.4f}, R^2 {r2:.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", nargs="*", default=[])
    p.add_argument("--sweep")
    p.add_argument("--noise")
    args = p.parse_args()
    if args.policy:
        policy(args.policy)
    if args.sweep:
        sweep(args.sweep)
    if args.noise:
        noise(args.noise)


if __name__ == "__main__":
    main()
