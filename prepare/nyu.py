"""NYU-Depth V2 features for the RGB and depth views.

Both views pass through an ImageNet ResNet-34 up to layer3 (224 x 224 input) and are
average-pooled to 256 dimensions. Targets are the 40 classes covering at least 1% of
the labeled pixels of a frame, and frames are grouped by scene.
Writes data/nyu/features.npz.
"""
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from cmkd.data import DATA

MAT = DATA / "nyu" / "NYU-Depth-V2_data.mat"


def _min_max(x, axis):
    lo, hi = x.min(axis=axis, keepdims=True), x.max(axis=axis, keepdims=True)
    return (x - lo) / (hi - lo + 1e-8)


def _encoder():
    net = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
    return nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                         net.layer1, net.layer2, net.layer3).eval()


def _normalize(x):
    x = F.interpolate(x.clamp(0.0, 1.0), size=(224, 224), mode="bilinear", align_corners=False)
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std


def main(batch=16):
    with h5py.File(MAT, "r") as f:
        images = _min_max(np.asarray(f["images"][:], dtype=np.float32), (0, 2, 3))
        depths = _min_max(np.asarray(f["depths"][:], dtype=np.float32), (1, 2))
        labels = np.asarray(f["labels40"][:], dtype=np.int32)
        scenes = ["".join(chr(c) for c in f[r][:].ravel()) for r in f["scenes"][:].ravel()]
    images = np.transpose(images, (0, 1, 3, 2))
    depths = np.transpose(depths, (0, 2, 1))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = _encoder().to(dev)
    n = len(images)
    rgb, depth = np.zeros((n, 256), np.float32), np.zeros((n, 256), np.float32)
    pool = lambda z: z.half().float().mean(dim=(2, 3)).cpu().numpy()
    with torch.no_grad():
        for s in range(0, n, batch):
            x = torch.from_numpy(images[s:s + batch]).to(dev)
            d = torch.from_numpy(depths[s:s + batch]).to(dev).unsqueeze(1).repeat(1, 3, 1, 1)
            rgb[s:s + batch] = pool(enc(_normalize(x)))
            depth[s:s + batch] = pool(enc(_normalize(d)))

    Y = np.zeros((n, 40))
    for i in range(n):
        counts = np.bincount(labels[i].ravel(), minlength=41)[1:]
        if counts.sum() > 0:
            Y[i] = (counts / counts.sum() >= 0.01).astype(np.float64)
    names = {s: i for i, s in enumerate(sorted(set(scenes)))}
    scene = np.asarray([names[s] for s in scenes], dtype=int)

    (DATA / "nyu").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / "nyu" / "features.npz", rgb=rgb, depth=depth, Y=Y, scene=scene)
    print(f"{n} frames, {len(names)} scenes -> {DATA / 'nyu' / 'features.npz'}")


if __name__ == "__main__":
    main()
