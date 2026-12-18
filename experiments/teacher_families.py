"""Ridge student with teachers from five model families on the other modality."""
import argparse

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor

from cmkd.data import DIRECTIONS, setting
from cmkd.ridge import ridge_fit, ridge_predict, squared_error, variance_factor
from cmkd.rule import BRIDGE_PENALTY, deployed_weight, fit_bridge, jackknife_shrinkage
from experiments.common import GRID, TEACHER_PENALTY, save


class PerOutput:
    def __init__(self, make, X, Y, seed):
        self.models = [make(seed + j).fit(X, Y[:, j]) for j in range(Y.shape[1])]

    def predict(self, X):
        return np.column_stack([m.predict(X) for m in self.models])


class Ridge:
    def __init__(self, X, Y, seed):
        self.W = ridge_fit(X, Y, TEACHER_PENALTY)

    def predict(self, X):
        return ridge_predict(self.W, X)


FAMILIES = {
    "ridge": Ridge,
    "forest": lambda X, Y, s: PerOutput(lambda r: RandomForestRegressor(
        n_estimators=100, min_samples_leaf=5, max_features="sqrt", n_jobs=-1,
        random_state=r), X, Y, s),
    "boost": lambda X, Y, s: PerOutput(lambda r: HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.1, max_leaf_nodes=15, random_state=r), X, Y, s),
    "knn": lambda X, Y, s: PerOutput(lambda r: KNeighborsRegressor(
        n_neighbors=15, weights="distance"), X, Y, s),
    "mlp": lambda X, Y, s: PerOutput(lambda r: MLPRegressor(
        hidden_layer_sizes=(128,), alpha=1e-2, max_iter=400, early_stopping=True,
        random_state=r), X, Y, s),
}


def run_setting(S, n, seed, families):
    Xa, Xb, Y, pool, test = S["Xa"], S["Xb"], S["Y"], S["pool"], S["test"]
    penalty = S["penalty"]
    lab, tea, unl = pool[:n], pool[n:2 * n], pool[2 * n:]
    T = variance_factor(Xb[lab], penalty, S["Sigma"])
    rows = []
    for fam in families:
        teacher = FAMILIES[fam](Xa[tea], Y[tea], seed)
        t_lab, t_unl = teacher.predict(Xa[lab]), teacher.predict(Xa[unl])
        bridge = fit_bridge(Xb[unl], t_unl, BRIDGE_PENALTY, seed)
        A, D, shrink = jackknife_shrinkage(Xb[lab], Y[lab], t_lab, bridge, S["Sigma"], T,
                                           penalty, seed)
        risk = {}
        for lam in GRID:
            W = ridge_fit(Xb[lab], (1 - lam) * Y[lab] + lam * t_lab, penalty)
            risk[lam] = squared_error(ridge_predict(W, Xb[test]), Y[test])
        rows.append(dict(dataset=S["name"], family=fam, seed=seed, n=n, A=A, D=D,
                         shrink=shrink, weight=deployed_weight(A, D, shrink, GRID),
                         teacher_risk=squared_error(teacher.predict(Xa[test]), Y[test]),
                         risk={str(k): v for k, v in risk.items()}))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--keys", nargs="+", default=list(DIRECTIONS))
    p.add_argument("--families", nargs="+", default=list(FAMILIES))
    p.add_argument("--budgets", nargs="+", type=int, default=[200, 1000])
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37])
    p.add_argument("--out", default="results/teacher_families.json")
    args = p.parse_args()

    rows = []
    for key in args.keys:
        for seed in args.seeds:
            S = setting(key, seed)
            for n in args.budgets:
                if 2 * n + 200 > len(S["pool"]):
                    continue
                rows += run_setting(S, n, seed, args.families)
                print(f"{S['name']} seed={seed} n={n}", flush=True)
    save(args.out, "teacher_families", vars(args), rows)


if __name__ == "__main__":
    main()
