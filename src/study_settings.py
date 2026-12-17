"""Settings for the whole project. This is normally the only file you need to edit."""
import os
from pathlib import Path

# 1) WHERE THE DATASET IS. This folder must contain: imgs, lists, annotations
DATASET = Path(os.environ.get("TBX11K_DIR", r"https://www.kaggle.com/datasets/vbookshelf/tbx11k-simplified"))

PROJECT = Path(__file__).resolve().parent.parent
QUICK = os.environ.get("TB_QUICK") == "1"          # set by: python run_all.py --quick
_suffix = "_quick" if QUICK else ""
WORK = PROJECT / f"work{_suffix}"                  # small images and extracted features
RESULTS = PROJECT / f"results{_suffix}"            # numbers, predictions, figures, logs
FIGURES = RESULTS / "figures"
WEIGHTS = PROJECT / "work" / "weights"             # downloaded pretrained networks
REFERENCE = PROJECT / "reference_results"          # the numbers used in the paper

# 2) EXPERIMENT SETTINGS (do not change these if you want to reproduce the paper)
IMAGE_SIZE = 320        # size of the small working copies
NETWORK_SIZE = 224      # input size of the three networks
SEG_SIZE = 320          # input size of the lung segmentation network
MASK_THRESHOLD = 0.5    # a pixel is "lung" at or above this probability
SHARD = 32              # images saved per feature file
SEED = 42
FOLDS = 5
C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1)   # regularisation strengths tried
BOOTSTRAPS = 2000
TARGET_SENSITIVITY = 0.90

VIT, RESNET, EFFNET = "vit_base_patch16_224", "resnet50", "efficientnet_b0"
NETWORKS = {VIT: "ViT-B/16", RESNET: "ResNet50", EFFNET: "EfficientNet-B0"}
INPUTS = {"raw": "Whole image", "seg": "Lungs only", "bg": "Lungs removed", "sil": "Lung outline only"}

_gh = "https://github.com/rwightman/pytorch-image-models/releases/download"
WEIGHT_URLS = {
    VIT: f"{_gh}/v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth",
    RESNET: f"{_gh}/v0.1-rsb-weights/resnet50_a1_0-14fe96d1.pth",
    EFFNET: f"{_gh}/v0.1-weights/efficientnet_b0_ra-3dd342df.pth",
}
for _p in (WORK, RESULTS, FIGURES, WEIGHTS):
    _p.mkdir(parents=True, exist_ok=True)
