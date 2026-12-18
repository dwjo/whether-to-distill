"""Controlled label noise (Section 6.4).

Gaussian noise with c times the standard deviation of the labels is added to the
student's labeled samples only. The teacher and the test labels stay clean. For the
ridge student the test risk is exactly quadratic in the weight, so each policy is
evaluated at its exact weight from the fits at lam = 0 and lam = 1. Eq. 4 predicts
that the noise shifts the gain curve by T_test * sum(s^2) * lam * (2 - lam).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cmkd.data import DIRECTIONS, setting
from cmkd.ridge import ridge_fit, ridge_predict, variance_factor
from cmkd.rule import decide
from experiments.common import GRID, TEACHER_PENALTY, save

NOISE = (0.0, 0.5, 1.0, 2.0)


def test_variance_factor(X_lab, X_test, penalty):
    n, d = X_lab.shape
    Xc = np.concatenate([np.ones((n, 1)), X_lab], 1)
    Xt = np.concatenate([np.ones((len(X_test), 1)), X_test], 1)
    P = np.eye(d + 1)
    P[0, 0] = 0.0
    H = Xt @ np.linalg.inv(Xc.T @ Xc + penalty * P) @ Xc.T
    return float(np.sum(H * H) / len(X_test))


def run_seed(task):
    key, seed, budgets, draws = task
    S = setting(key, seed)
    Xa, Xb, Y, pool, test = S["Xa"], S["Xb"], S["Y"], S["pool"], S["test"]
    penalty = S["penalty"]
    sd_y = Y[pool].std(0)
    rows = []
    for n in budgets:
        if 2 * n + 200 > len(pool):
            continue
        lab, tea, unl = pool[:n], pool[n:2 * n], pool[2 * n:]
        T = variance_factor(Xb[lab], penalty, S["Sigma"])
        T_test = test_variance_factor(Xb[lab], Xb[test], penalty)
        W_t = ridge_fit(Xa[tea], Y[tea], TEACHER_PENALTY)
        t_lab, t_unl = ridge_predict(W_t, Xa[lab]), ridge_predict(W_t, Xa[unl])
        P1 = ridge_predict(ridge_fit(Xb[lab], t_lab, penalty), Xb[test])
        for c in NOISE:
            for draw in range(1 if c == 0 else draws):
                rng = np.random.default_rng([seed, n, 2, int(c * 10), draw])
                s = c * sd_y
                y_lab = Y[lab] + rng.standard_normal(Y[lab].shape) * s
                P0 = ridge_predict(ridge_fit(Xb[lab], y_lab, penalty), Xb[test])
                E0, Dl = P0 - Y[test], P1 - P0
                r0 = float(np.mean(np.sum(E0 ** 2, 1)))
                a = -float(np.mean(np.sum(E0 * Dl, 1)))
                d = float(np.mean(np.sum(Dl ** 2, 1)))
                gain = lambda lam: 100.0 * (2 * lam * a - lam * lam * d) / r0
                lam_opt = float(np.clip(a / d, 0, 1)) if d > 0 else 0.0

                rule = decide(Xb[lab], y_lab, t_lab, Xb[unl], t_unl, S["Sigma"], penalty,
                              GRID, seed, T=T)
                lam_plug = rule["lam_hat"] if rule["A"] > 0 else 0.0
                rows.append(dict(
                    dataset=S["name"], seed=seed, n=n, noise_c=c, draw=draw,
                    curve_a=a, curve_d=d, sup=r0,
                    predicted_shift=float(np.sum(s ** 2)) * T_test,
                    lam_opt=lam_opt, best=gain(lam_opt),
                    lam_plug=lam_plug, weight=rule["weight"], ours=gain(rule["weight"]),
                    kd05=gain(0.5)))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--keys", nargs="+", default=list(DIRECTIONS))
    p.add_argument("--budgets", nargs="+", type=int, default=[100, 300])
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37, 53, 71])
    p.add_argument("--draws", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="results/label_noise.json")
    args = p.parse_args()

    tasks = [(k, s, tuple(args.budgets), args.draws) for k in args.keys for s in args.seeds]
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for task, r in zip(tasks, ex.map(run_seed, tasks)):
            rows += r
            print(f"{task[0]} seed={task[1]}", flush=True)
    save(args.out, "label_noise", vars(args), rows)


if __name__ == "__main__":
    main()
