"""MIMIC-CXR cohort: one frontal image per study with its 14 CheXpert labels.

PA is preferred over AP, uncertain and missing labels count as negative, and the
official split is kept. The training split is subsampled by subject to at most
60,000 studies. Writes data/mimic/cohort.npz.
"""
import csv
import gzip

import numpy as np

from cmkd.data import DATA

JPG = DATA / "mimic-cxr-jpg"
LABELS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum",
    "Fracture", "Lung Lesion", "Lung Opacity", "No Finding", "Pleural Effusion",
    "Pleural Other", "Pneumonia", "Pneumothorax", "Support Devices",
]
VIEWS = ("PA", "AP")
N_TRAIN_MAX = 60000
SEED = 20260915


def _read(name):
    with gzip.open(JPG / name, "rt") as f:
        return list(csv.DictReader(f))


def main():
    split_rows = _read("mimic-cxr-2.0.0-split.csv.gz")
    view = {r["dicom_id"]: r.get("ViewPosition", "") for r in _read("mimic-cxr-2.0.0-metadata.csv.gz")}
    chexpert = {r["study_id"]: r for r in _read("mimic-cxr-2.0.0-chexpert.csv.gz")}

    best = {}
    for r in split_rows:
        v = view.get(r["dicom_id"], "")
        if v not in VIEWS:
            continue
        rank = VIEWS.index(v)
        if r["study_id"] not in best or rank < best[r["study_id"]][0]:
            best[r["study_id"]] = (rank, r["dicom_id"], r["subject_id"], r["split"])

    study, dicom, subject, split, Y = [], [], [], [], []
    for sid, (_, d, sub, sp) in best.items():
        row = chexpert.get(sid)
        if row is None:
            continue
        study.append(sid)
        dicom.append(d)
        subject.append(sub)
        split.append(sp)
        Y.append([1.0 if row.get(k, "") not in ("", None) and float(row[k]) == 1.0 else 0.0
                  for k in LABELS])
    subject, split = np.asarray(subject), np.asarray(split)

    keep = np.ones(len(study), dtype=bool)
    train = np.flatnonzero(split == "train")
    if len(train) > N_TRAIN_MAX:
        subjects, counts = np.unique(subject[train], return_counts=True)
        per = dict(zip(subjects, counts.tolist()))
        np.random.default_rng(SEED).shuffle(subjects)
        chosen, total = set(), 0
        for s in subjects:
            if total >= N_TRAIN_MAX:
                break
            chosen.add(s)
            total += per[s]
        keep[train] = np.isin(subject[train], list(chosen))

    idx = np.flatnonzero(keep)
    out = DATA / "mimic"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "cohort.npz", study_id=np.asarray(study)[idx],
                        dicom_id=np.asarray(dicom)[idx], subject_id=subject[idx],
                        split=split[idx], Y=np.asarray(Y, dtype=np.float32)[idx])
    print(f"{len(idx)} studies -> {out / 'cohort.npz'}")


if __name__ == "__main__":
    main()
