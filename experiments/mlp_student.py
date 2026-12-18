"""MLP student (Algorithm 2): the weight is decided on a ridge proxy and the network is trained once.

The scalars, including T, come from a ridge model on the student's input. The MLP is
trained by AdamW with early stopping on a group-disjoint validation split outside the
pool. The --hidden option sets the student's architecture.
"""
import argparse
import os
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn

from cmkd.data import DIRECTIONS, setting
from cmkd.ridge import ridge_fit, ridge_predict, squared_error
from cmkd.rule import decide
from experiments.common import GRID, TEACHER_PENALTY, save


def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def mlp(d_in, d_out, hidden, p_drop=0.1):
    layers, prev = [], d_in
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(p_drop)]
        prev = h
    layers.append(nn.Linear(prev, d_out))
    return nn.Sequential(*layers)


def train(X, Y, X_val, Y_val, X_eval, hidden, seed, dev,
          epochs=200, lr=1e-3, wd=1e-4, batch=256, patience=25):
    """Fit on (X, Y) with squared loss, keep the epoch with the lowest validation error."""
    fix_seed(seed)
    net = mlp(X.shape[1], Y.shape[1], hidden).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
    X, Y, X_val, Y_val, X_eval = T(X), T(Y), T(X_val), T(Y_val), T(X_eval)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    best = (float("inf"), None, 0)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(X), generator=gen).to(dev)
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            ((net(X[idx]) - Y[idx]) ** 2).sum(1).mean().backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            err = ((net(X_val) - Y_val) ** 2).sum(1).mean().item()
        if err < best[0] - 1e-6:
            best = (err, [p.detach().clone() for p in net.parameters()], ep)
        elif ep - best[2] > patience:
            break
    with torch.no_grad():
        for p, b in zip(net.parameters(), best[1]):
            p.copy_(b)
        net.eval()
        return net(X_eval).cpu().numpy()


def run_cell(S, n, seed, hidden, val_frac, sweep, dev):
    Xa, Xb, Y, pool, test, val = S["Xa"], S["Xb"], S["Y"], S["pool"], S["test"], S["val"]
    lab, tea, unl = pool[:n], pool[n:2 * n], pool[2 * n:]
    W_t = ridge_fit(Xa[tea], Y[tea], TEACHER_PENALTY)
    t_lab, t_unl = ridge_predict(W_t, Xa[lab]), ridge_predict(W_t, Xa[unl])
    rule = decide(Xb[lab], Y[lab], t_lab, Xb[unl], t_unl, S["Sigma"], S["penalty"], GRID, seed)

    fit = lambda rows, target, X_eval: train(Xb[rows], target, Xb[val], Y[val], X_eval,
                                             hidden, seed, dev)
    risk = {lam: squared_error(fit(lab, (1 - lam) * Y[lab] + lam * t_lab, Xb[test]), Y[test])
            for lam in GRID}
    row = dict(dataset=S["name"], seed=seed, n=n, hidden=list(hidden), A=rule["A"], D=rule["D"],
               shrink=rule["shrink"], lam_hat=rule["lam_hat"], weight=rule["weight"],
               risk={str(k): v for k, v in risk.items()})
    if sweep:
        n_val = max(2, int(round(val_frac * n)))
        tr, vl = lab[:n - n_val], lab[n - n_val:]
        X_eval = np.concatenate([Xb[vl], Xb[test]])
        val_risk, test_risk = {}, {}
        for lam in GRID:
            P = fit(tr, (1 - lam) * Y[tr] + lam * t_lab[:n - n_val], X_eval)
            val_risk[lam] = squared_error(P[:n_val], Y[vl])
            test_risk[lam] = squared_error(P[n_val:], Y[test])
        pick = min(val_risk, key=val_risk.get)
        row.update(sweep_weight=pick, sweep_holdout=test_risk[pick], sweep_refit=risk[pick])
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--keys", nargs="+", default=list(DIRECTIONS))
    p.add_argument("--budgets", nargs="+", type=int, default=[250, 500, 1000])
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37])
    p.add_argument("--hidden", nargs="+", type=int, default=[512, 256])
    p.add_argument("--val-frac", type=float, default=0.33)
    p.add_argument("--no-sweep", action="store_true")
    p.add_argument("--out", default="results/mlp_student.json")
    args = p.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    rows = []
    for key in args.keys:
        for seed in args.seeds:
            S = setting(key, seed)
            for n in args.budgets:
                if 2 * n + 200 > len(S["pool"]):
                    continue
                rows.append(run_cell(S, n, seed, tuple(args.hidden), args.val_frac,
                                     not args.no_sweep, dev))
                print(f"{S['name']} seed={seed} n={n}", flush=True)
    save(args.out, "mlp_student", vars(args), rows)


if __name__ == "__main__":
    main()
