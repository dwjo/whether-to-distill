# Whether to Distill Across Modalities: An Exact Gain Identity and a Decision Rule

Official code for the ICLR 2027 paper.

A student trained on `(1 - λ)·y + λ·t`, a mix of its labels `y` and a cross-modal teacher's outputs `t`, gains

```
G(λ) = 2λA − λ²D,
A = T(σ_y² − σ_yt) + β,    D = T(σ_y² − 2σ_yt + σ_t²) + δ.
```

Our rule estimates `A` and `D` from the student's own labeled samples and unlabeled cross-modal pairs. It returns `λ = 0` (do not distill) when `Â ≤ 0` or `D̂ ≤ 0`. Otherwise, it returns `[Â/D̂]_[0,1]` shrunk by a jackknife factor. It needs no extra labels and trains the student once.

## Repository structure

```
cmkd/          the rule (Algorithm 1), the ridge student and the data loaders
prepare/       feature extraction for RAVDESS, VGGSound-50k, NYU-Depth V2 and MIMIC-CXR
experiments/   experiments of Section 6 and the summary script
```

## Installation

```bash
conda create -n cmkd python=3.12 -y
conda activate cmkd
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA version if the default wheel does not.

## Data

Place the datasets under `data/`, or set `CMKD_DATA` to another directory.

| Dataset | Source | Files |
|---|---|---|
| UCI-HAR | [UCI repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) | `data/uci-har/UCI HAR Dataset/` |
| Parkinsons Telemonitoring | [UCI repository](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring) | `data/parkinsons/parkinsons_updrs.data` |
| RAVDESS | preprocessed data of [MST-Distill](https://github.com/Gray-OREO/MST-Distill) (`RAVDESS_preprocessed_npy`) | `data/ravdess/{audio,video,label}_data.npy` |
| VGGSound-50k | preprocessed data of [MST-Distill](https://github.com/Gray-OREO/MST-Distill) | `data/vggsound/VGGS50K.zip` |
| NYU-Depth V2 | preprocessed data of [MST-Distill](https://github.com/Gray-OREO/MST-Distill) | `data/nyu/NYU-Depth-V2_data.mat` |
| MIMIC-CXR | [MIMIC-CXR-JPG 2.1.0](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) and [MIMIC-CXR 2.1.0](https://physionet.org/content/mimic-cxr/2.1.0/) reports on PhysioNet | `data/mimic-cxr-jpg/`, `data/mimic-cxr/mimic-cxr-reports.zip` |

The MST-Distill README links its preprocessed data (Google Drive and Hugging Face). Then extract the frozen features:

```bash
python -m prepare.ravdess_video   # CLIP ViT-B/16 video embedding
python -m prepare.vggsound        # pooled audio and visual features
python -m prepare.nyu             # ResNet-34 layer3 features of RGB and depth
python -m prepare.mimic_cohort     # one frontal image per study with CheXpert labels
python -m prepare.mimic_features   # MedSigLIP-448 image and Bio_ClinicalBERT report features
```

UCI-HAR and Parkinsons need no preparation. MIMIC-CXR requires credentialed access on PhysioNet, and `google/medsiglip-448` requires accepting its terms on Hugging Face. To run without MIMIC-CXR, pass `--keys` without `mimic` and `mimic:rev`.

## Experiments

```bash
# Section 6.1 and 6.3: asymmetry and policy comparison
python -m experiments.ridge_student
python -m experiments.mlp_student
python -m experiments.teacher_families

# Section 6.3: comparison with a validation grid search at small label budgets
python -m experiments.ridge_student --budgets 25 75 150 --out results/ridge_small_budgets.json

# Section 6.4: controlled label noise
python -m experiments.label_noise

python -m experiments.summarize \
    --policy results/ridge_student.json results/mlp_student.json results/teacher_families.json \
    --sweep results/ridge_small_budgets.json \
    --noise results/label_noise.json
```

Each experiment accepts `--keys`, `--budgets` and `--seeds`. `mlp_student` also takes `--hidden` to set the student's architecture, for example `--hidden 2048 1024`.

## Using the rule

```python
from cmkd import decide

rule = decide(X_lab, y_lab, t_lab, X_pair, t_pair, Sigma, penalty,
              grid=(0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9))
weight = rule["weight"]
```

| Argument | Meaning |
|---|---|
| `X_lab`, `y_lab` | the student's standardized inputs and its labels, with `y` of shape `(n, k)` |
| `t_lab` | the teacher's outputs on the same samples |
| `X_pair`, `t_pair` | student-view inputs of unlabeled pairs and the teacher's outputs on them |
| `Sigma` | second moment of the student's inputs |
| `penalty` | the ridge penalty of the student |

Train the student once at `weight`. A weight of `0` means to train on the labels alone. For a neural student, pass the penalty of a ridge proxy on the same inputs (Algorithm 2).

## Acknowledgements

The preprocessed RAVDESS, VGGSound-50k and NYU-Depth V2 data and the NYU-Depth V2 layout come from [MST-Distill](https://github.com/Gray-OREO/MST-Distill). The video encoder is [CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16), and the NYU-Depth V2 encoder is the ImageNet ResNet-34 of [torchvision](https://github.com/pytorch/vision). The MIMIC-CXR encoders are [MedSigLIP-448](https://huggingface.co/google/medsiglip-448) and [Bio_ClinicalBERT](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT).

## Citation

```bibtex
@inproceedings{jo2027whether,
  title     = {Whether to Distill Across Modalities: An Exact Gain Identity and a Decision Rule},
  author    = {Jo, Dae Ung and Um, Daeho},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## License

The code is released under the [MIT License](LICENSE). The datasets and pretrained encoders keep their own licenses and terms of use.
