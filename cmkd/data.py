import csv
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("CMKD_DATA", Path(__file__).resolve().parents[1] / "data"))

DIRECTIONS = (
    "mimic", "mimic:rev",
    "vggsound_a2v", "vggsound_v2a",
    "nyu", "nyu:rev",
    "ravdess", "ravdess:rev",
    "har:body_acc_to_gyr", "har:gyr_to_body_acc",
    "har:total_acc_to_gyr", "har:gyr_to_total_acc",
    "har:body_acc_to_total_acc", "har:total_acc_to_body_acc",
    "parkinsons", "parkinsons:rev",
)

HAR_VIEWS = {
    "body_acc": [f"body_acc_{ax}" for ax in "xyz"],
    "total_acc": [f"total_acc_{ax}" for ax in "xyz"],
    "gyr": [f"body_gyro_{ax}" for ax in "xyz"],
}


def _one_hot(y):
    Y = np.zeros((len(y), int(y.max()) + 1))
    Y[np.arange(len(y)), y] = 1.0
    return Y


def _har_signals(root, split, channels):
    return np.stack([np.loadtxt(root / split / "Inertial Signals" / f"{c}_{split}.txt",
                                dtype=np.float32) for c in channels], axis=1)


def _har_features(x):
    t = [x.mean(2), x.std(2), x.min(2), x.max(2),
         np.sqrt((x ** 2).mean(2)), np.abs(np.diff(x, axis=2)).mean(2)]
    F = np.abs(np.fft.rfft(x, axis=2))[:, :, 1:33]
    f = [F.mean(2), F.std(2), F.argmax(2).astype(np.float32)]
    band = [F[:, :, i * 8:(i + 1) * 8].mean(2) for i in range(4)]
    return np.concatenate([np.concatenate(t, 1), np.concatenate(f, 1),
                           np.concatenate(band, 1)], axis=1)


def _load_har(direction):
    root = DATA / "uci-har" / "UCI HAR Dataset"
    teacher, student = direction.split("_to_")
    Xa, Xb, y, groups = [], [], [], []
    for split in ("train", "test"):
        Xa.append(_har_features(_har_signals(root, split, HAR_VIEWS[teacher])))
        Xb.append(_har_features(_har_signals(root, split, HAR_VIEWS[student])))
        y.append(np.loadtxt(root / split / f"y_{split}.txt", dtype=int) - 1)
        groups.append(np.loadtxt(root / split / f"subject_{split}.txt", dtype=int))
    return dict(Xa=np.concatenate(Xa), Xb=np.concatenate(Xb), Y=_one_hot(np.concatenate(y)),
                groups=np.concatenate(groups), name=f"UCI-HAR/{direction}")


def _load_parkinsons():
    rows = list(csv.DictReader(open(DATA / "parkinsons" / "parkinsons_updrs.data")))
    voice = [c for c in rows[0] if c not in
             ("subject#", "age", "sex", "test_time", "motor_UPDRS", "total_UPDRS")]
    Xv = np.array([[float(r[c]) for c in voice] for r in rows])
    motor = np.array([[float(r["motor_UPDRS"])] for r in rows])
    y = np.array([[float(r["total_UPDRS"])] for r in rows])
    y = (y - y.min()) / (y.max() - y.min())
    groups = np.array([int(r["subject#"]) for r in rows])
    return dict(Xa=motor, Xb=Xv, Y=y, groups=groups, name="Parkinsons")


def _load_ravdess():
    root = DATA / "ravdess"
    audio = np.load(root / "audio_data.npy")
    y = np.load(root / "label_data.npy").astype(int)
    n = len(y)
    Xa = audio.reshape(n, -1) if audio.ndim == 2 else audio.mean(axis=1)
    Xb = np.load(root / "video_features.npy")
    return dict(Xa=Xa, Xb=Xb, Y=_one_hot(y), groups=np.repeat(np.arange(24), 60),
                name="RAVDESS")


def _load_vggsound(direction):
    z = np.load(DATA / "vggsound" / "features.npz")
    audio, visual = z["audio"], z["visual"]
    Xa, Xb = (audio, visual) if direction == "a2v" else (visual, audio)
    return dict(Xa=Xa, Xb=Xb, Y=_one_hot(z["y"]), groups=None, name=f"VGGSound/{direction}")


def _load_nyu():
    z = np.load(DATA / "nyu" / "features.npz")
    return dict(Xa=z["rgb"], Xb=z["depth"], Y=z["Y"], groups=z["scene"], name="NYU-Depth")


def _load_mimic():
    z = np.load(DATA / "mimic" / "features.npz", allow_pickle=True)
    ok = z["have_report"]
    return dict(Xa=z["report"][ok], Xb=z["image"][ok], Y=z["Y"][ok],
                groups=z["subject_id"][ok], name="MIMIC-CXR")


def _load_base(key):
    if key == "mimic":
        return _load_mimic()
    if key == "ravdess":
        return _load_ravdess()
    if key == "nyu":
        return _load_nyu()
    if key == "parkinsons":
        return _load_parkinsons()
    if key.startswith("vggsound_"):
        return _load_vggsound(key.split("_")[1])
    if key.startswith("har:"):
        return _load_har(key[4:])
    raise ValueError(key)


@lru_cache(maxsize=None)
def load(key):
    """Teacher view Xa, student view Xb, targets Y and groups. ':rev' swaps the two views."""
    reverse = key.endswith(":rev")
    D = dict(_load_base(key[:-4] if reverse else key))
    if reverse:
        D["Xa"], D["Xb"] = D["Xb"], D["Xa"]
        D["name"] += " (rev)"
    D["Xa"] = D["Xa"].astype(np.float64)
    D["Xb"] = D["Xb"].astype(np.float64)
    D["Y"] = D["Y"].astype(np.float64)
    return D


def group_split(groups, rng, frac_test=0.25, frac_val=0.15):
    g = np.unique(groups)
    rng.shuffle(g)
    n_te = max(1, int(round(frac_test * len(g))))
    n_va = max(1, int(round(frac_val * len(g))))
    members = lambda sel: np.flatnonzero(np.isin(groups, sel))
    return members(g[n_te + n_va:]), members(g[n_te:n_te + n_va]), members(g[:n_te])


def setting(key, seed):
    """Split one direction into a training pool, a validation split and a test split.

    Splits are group-disjoint (actor, subject or scene) where groups exist. The views are
    standardized on the pool, and the pool is shuffled so that its prefixes form the
    student's labeled samples, the teacher's training samples and the unlabeled pairs.
    """
    D = load(key)
    rng = np.random.default_rng(seed)
    N = len(D["Y"])
    if D["groups"] is None:
        idx = rng.permutation(N)
        test, val, pool = idx[:int(.25 * N)], idx[int(.25 * N):int(.40 * N)], idx[int(.40 * N):]
    else:
        pool, val, test = group_split(D["groups"], rng)
        pool = pool[rng.permutation(len(pool))]
    std = lambda X: (X - X[pool].mean(0)) / (X[pool].std(0) + 1e-6)
    Xa, Xb = std(D["Xa"]), std(D["Xb"])
    return dict(name=D["name"], Xa=Xa, Xb=Xb, Y=D["Y"], pool=pool, val=val, test=test,
                Sigma=Xb[pool].T @ Xb[pool] / len(pool), penalty=max(1.0, Xb.shape[1]))
