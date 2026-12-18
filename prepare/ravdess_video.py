"""Encode the RAVDESS video frames of MST-Distill with a frozen CLIP ViT-B/16.

Each clip's 15 frames are embedded and averaged into data/ravdess/video_features.npy.
"""
import numpy as np
import torch
from transformers import AutoModel

from cmkd.data import DATA

MODEL = "openai/clip-vit-base-patch16"


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    frames = np.load(DATA / "ravdess" / "video_data.npy", mmap_mode="r")
    model = AutoModel.from_pretrained(MODEL, dtype=dtype).to(dev).eval()
    mean = torch.tensor([0.4815, 0.4578, 0.4082], device=dev, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor([0.2686, 0.2613, 0.2758], device=dev, dtype=dtype).view(1, 3, 1, 1)
    out = np.zeros((len(frames), model.config.projection_dim), dtype=np.float32)
    with torch.no_grad():
        for i in range(len(frames)):
            x = torch.from_numpy(np.asarray(frames[i])).to(dev, dtype).div_(255.0)
            f = model.get_image_features(pixel_values=(x - mean) / std)
            out[i] = f.mean(0).float().cpu().numpy()
    np.save(DATA / "ravdess" / "video_features.npy", out)
    print(f"{out.shape} -> {DATA / 'ravdess' / 'video_features.npy'}")


if __name__ == "__main__":
    main()
