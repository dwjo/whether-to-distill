"""Pool the VGGSound-50k features of MST-Distill into data/vggsound/features.npz.

Audio: (10, 128) per clip, averaged over time. Visual: (10, 7, 7, 512) per clip,
averaged over time and space. The archive is streamed, not extracted.
"""
import argparse
import io
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cmkd.data import DATA

ZIP = DATA / "vggsound" / "VGGS50K.zip"
_ZF = None


def _pool(clip):
    global _ZF
    if _ZF is None:
        _ZF = zipfile.ZipFile(ZIP)
    root = "VGGS50K_features_normed"
    a = np.load(io.BytesIO(_ZF.read(f"{root}/audio_features/{clip}_aFeature.npy")))
    v = np.load(io.BytesIO(_ZF.read(f"{root}/visual_features/{clip}_vFeature.npy")))
    return a.mean(axis=0).astype(np.float32), v.mean(axis=(0, 1, 2)).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    meta = zipfile.ZipFile(ZIP).read("VGGS50k_metadata.txt").decode("utf8").splitlines()
    clips, labels = [], []
    for line in meta:
        if line.strip():
            name, lab = line.rsplit("&", 1)
            clips.append(name)
            labels.append(int(lab))

    audio = np.zeros((len(clips), 128), dtype=np.float32)
    visual = np.zeros((len(clips), 512), dtype=np.float32)
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (a, v) in enumerate(ex.map(_pool, clips, chunksize=32)):
            audio[i], visual[i] = a, v
    np.savez_compressed(DATA / "vggsound" / "features.npz", audio=audio, visual=visual,
                        y=np.asarray(labels, dtype=np.int64))
    print(f"{len(clips)} clips -> {DATA / 'vggsound' / 'features.npz'}")


if __name__ == "__main__":
    main()
