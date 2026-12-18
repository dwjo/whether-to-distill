"""Frozen MIMIC-CXR features: MedSigLIP-448 for the image and Bio_ClinicalBERT for the report.

The report keeps its FINDINGS and IMPRESSION sections, or the whole text when neither
exists, and is mean-pooled over tokens. Writes data/mimic/features.npz.
"""
import re
import zipfile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from cmkd.data import DATA

IMAGE_MODEL = "google/medsiglip-448"
TEXT_MODEL = "emilyalsentzer/Bio_ClinicalBERT"
JPG = DATA / "mimic-cxr-jpg"
REPORTS = DATA / "mimic-cxr" / "mimic-cxr-reports.zip"
SECTION = re.compile(r"(FINDINGS|IMPRESSION)\s*:", re.I)


def sections(text):
    hits = list(SECTION.finditer(text))
    if not hits:
        return " ".join(text.split())
    parts = [text[m.start():(hits[i + 1].start() if i + 1 < len(hits) else len(text))]
             for i, m in enumerate(hits)]
    return " ".join(" ".join(parts).split())


class Images(Dataset):
    def __init__(self, cohort, size):
        self.c, self.size = cohort, size

    def __len__(self):
        return len(self.c["study_id"])

    def __getitem__(self, i):
        sub, study, dicom = (str(self.c[k][i]) for k in ("subject_id", "study_id", "dicom_id"))
        path = JPG / "files" / f"p{sub[:2]}" / f"p{sub}" / f"s{study}" / f"{dicom}.jpg"
        im = Image.open(path).convert("RGB").resize((self.size, self.size), Image.BILINEAR)
        return torch.from_numpy(np.asarray(im, dtype=np.uint8)).permute(2, 0, 1), i


def main(batch_image=64, batch_text=128, workers=8):
    dev = "cuda"
    c = dict(np.load(DATA / "mimic" / "cohort.npz", allow_pickle=True))
    n = len(c["study_id"])

    model = AutoModel.from_pretrained(IMAGE_MODEL, dtype=torch.float16).to(dev).eval()
    size = model.config.vision_config.image_size
    image = np.zeros((n, model.config.vision_config.hidden_size), dtype=np.float32)
    loader = DataLoader(Images(c, size), batch_size=batch_image, num_workers=workers,
                        pin_memory=True)
    with torch.no_grad():
        for x, idx in loader:
            x = (x.to(dev).half().div_(255.0) - 0.5) / 0.5
            image[idx.numpy()] = model.get_image_features(pixel_values=x).float().cpu().numpy()
    del model
    torch.cuda.empty_cache()

    tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
    model = AutoModel.from_pretrained(TEXT_MODEL, dtype=torch.float16).to(dev).eval()
    report = np.zeros((n, model.config.hidden_size), dtype=np.float32)
    have_report = np.zeros(n, dtype=bool)
    zf = zipfile.ZipFile(REPORTS)
    names = set(zf.namelist())
    texts, rows = [], []

    def flush():
        enc = tok(texts, padding=True, truncation=True, max_length=512,
                  return_tensors="pt").to(dev)
        with torch.no_grad():
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).half()
            report[np.asarray(rows)] = ((h * m).sum(1) / m.sum(1).clamp(min=1)).float().cpu().numpy()
        texts.clear()
        rows.clear()

    for i in range(n):
        sub, study = str(c["subject_id"][i]), str(c["study_id"][i])
        path = f"files/p{sub[:2]}/p{sub}/s{study}.txt"
        if path not in names:
            continue
        text = sections(zf.read(path).decode("utf8", "ignore"))
        if not text:
            continue
        have_report[i] = True
        texts.append(text)
        rows.append(i)
        if len(texts) >= batch_text:
            flush()
    if texts:
        flush()

    np.savez_compressed(DATA / "mimic" / "features.npz", image=image, report=report,
                        Y=c["Y"], subject_id=c["subject_id"], have_report=have_report)
    print(f"{n} studies, {have_report.sum()} with a report -> {DATA / 'mimic' / 'features.npz'}")


if __name__ == "__main__":
    main()
