"""Ridge student on frozen features: the weight grid, our rule and a validation grid search.

For every direction, seed and label budget n, the pool is split into n labeled samples,
n samples for the teacher and the remaining unlabeled pairs. The student is trained at
every weight of the grid, so each policy is scored on the same fits.
"""
import argparse

from cmkd.data import DIRECTIONS, setting
from cmkd.ridge import clipped_squared_error, ridge_fit, ridge_predict, squared_error
from cmkd.rule import decide
from experiments.common import GRID, TEACHER_PENALTY, save


def run_cell(S, n, seed, val_frac):
    Xa, Xb, Y, pool, test = S["Xa"], S["Xb"], S["Y"], S["pool"], S["test"]
    penalty = S["penalty"]
    lab, tea, unl = pool[:n], pool[n:2 * n], pool[2 * n:]
    W_t = ridge_fit(Xa[tea], Y[tea], TEACHER_PENALTY)
    teacher = lambda rows: ridge_predict(W_t, Xa[rows])

    def student(rows, lam):
        return ridge_fit(Xb[rows], (1 - lam) * Y[rows] + lam * teacher(rows), penalty)

    risk = {lam: squared_error(ridge_predict(student(lab, lam), Xb[test]), Y[test])
            for lam in GRID}
    rule = decide(Xb[lab], Y[lab], teacher(lab), Xb[unl], teacher(unl),
                  S["Sigma"], penalty, GRID, seed)

    n_val = max(2, int(round(val_frac * n)))
    fit, val = lab[:n - n_val], lab[n - n_val:]
    val_risk = {lam: clipped_squared_error(ridge_predict(student(fit, lam), Xb[val]), Y[val])
                for lam in GRID}
    pick = min(val_risk, key=val_risk.get)
    holdout = squared_error(ridge_predict(student(fit, pick), Xb[test]), Y[test])

    return dict(dataset=S["name"], seed=seed, n=n, A=rule["A"], D=rule["D"],
                shrink=rule["shrink"], lam_hat=rule["lam_hat"], weight=rule["weight"],
                risk={str(k): v for k, v in risk.items()},
                sweep_weight=pick, sweep_holdout=holdout, sweep_refit=risk[pick])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--keys", nargs="+", default=list(DIRECTIONS))
    p.add_argument("--budgets", nargs="+", type=int, default=[50, 100, 200, 400, 1000])
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37, 53, 71])
    p.add_argument("--val-frac", type=float, default=0.33)
    p.add_argument("--out", default="results/ridge_student.json")
    args = p.parse_args()

    rows = []
    for key in args.keys:
        for seed in args.seeds:
            S = setting(key, seed)
            for n in args.budgets:
                if 2 * n + 600 > len(S["pool"]) or n - max(2, int(round(args.val_frac * n))) < 5:
                    continue
                rows.append(run_cell(S, n, seed, args.val_frac))
            print(f"{S['name']} seed={seed}", flush=True)
    save(args.out, "ridge_student", vars(args), rows)


if __name__ == "__main__":
    main()
