"""STEP 2. Segment the lungs, build the four inputs and run the three pretrained networks.

No network is trained here: the networks only turn each image into a list of numbers ("features").
The step can be stopped and started again. It continues where it left off.
"""
import contextlib
import csv
import time
import numpy as np
import timm
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import torchxrayvision as xrv
from PIL import Image
import study_settings as cfg

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
NORMALISE = {cfg.VIT: ((0.5,) * 3, (0.5,) * 3)}     # this ViT was trained with 0.5; the others use ImageNet values


def mixed_precision():
    """Half precision makes the networks faster. Processors without support use full precision."""
    if DEVICE == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    if getattr(torch.cpu, "_is_amx_tile_supported", lambda: False)():
        return torch.autocast("cpu", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def load_networks():
    nets = {}
    for name, url in cfg.WEIGHT_URLS.items():
        net = timm.create_model(name, pretrained=False)
        weights = torch.hub.load_state_dict_from_url(url, model_dir=str(cfg.WEIGHTS), map_location="cpu",
                                                     check_hash=True, weights_only=True)
        net.load_state_dict(weights)
        net.reset_classifier(0)                     # remove the last layer: output features, not classes
        nets[name] = net.eval().to(DEVICE)
    lungs = xrv.baseline_models.chestx_det.PSPNet().eval().to(DEVICE)
    return nets, lungs


def load_images(paths):
    """Greyscale images scaled to 0-1 using their own minimum and maximum."""
    arr = np.stack([np.asarray(Image.open(cfg.WORK / "images" / (p[:-4] + ".jpg"))) for p in paths])
    x = torch.from_numpy(arr).float()[:, None].to(DEVICE)
    lo, hi = x.amin((2, 3), True), x.amax((2, 3), True)
    return (x - lo) / (hi - lo).clamp(min=1)


def lung_masks(x, lungs):
    z = F.interpolate(x, size=(cfg.SEG_SIZE,) * 2, mode="bilinear", antialias=True, align_corners=False)
    z = TF.normalize(z.repeat(1, 3, 1, 1), *IMAGENET)
    with mixed_precision():
        out = torch.cat([lungs.model(part) for part in z.split(8)])
    prob = torch.sigmoid(out.float()[:, 4:6]).amax(1, keepdim=True)     # channels 4 and 5: left and right lung
    return F.interpolate(prob, size=x.shape[-2:], mode="bilinear", align_corners=False) >= cfg.MASK_THRESHOLD


def features(x, nets):
    x = F.interpolate(x, size=(cfg.NETWORK_SIZE,) * 2, mode="bilinear", antialias=True, align_corners=False)
    x = x.clamp(0, 1).repeat(1, 3, 1, 1)
    out = {}
    for name, net in nets.items():
        with mixed_precision():
            out[name] = net(TF.normalize(x, *NORMALISE.get(name, IMAGENET))).float().cpu().numpy().astype("f4")
    return out


def main():
    with open(cfg.WORK / "manifest.csv", encoding="utf-8") as f:
        paths = [r["path"] for r in csv.DictReader(f)]
    folder = cfg.WORK / "features"
    folder.mkdir(exist_ok=True)
    starts = [s for s in range(0, len(paths), cfg.SHARD) if not (folder / f"{s:05d}.npz").exists()]
    if not starts:
        print("  Features already extracted.")
        return
    print(f"  Running on: {DEVICE}. Image groups left: {len(starts)}")
    nets, lungs = load_networks()
    t0 = time.time()
    for n, s in enumerate(starts, 1):
        with torch.inference_mode():
            x = load_images(paths[s:s + cfg.SHARD])
            mask = lung_masks(x, lungs)
            small = mask[:, 0, ::2, ::2].cpu().numpy()      # masks are stored at half size
            # the two control inputs use the stored mask, so they can be rebuilt from the saved files
            stored = F.interpolate(torch.from_numpy(small).float()[:, None].to(DEVICE), size=x.shape[-2:], mode="bilinear") >= 0.5
            inputs = {"raw": x, "seg": x * mask, "bg": x * ~stored, "sil": stored.float()}
            out = {f"{u}_{k}": v for u, img in inputs.items() for k, v in features(img, nets).items()}
        tmp = folder / "unfinished.npz"
        np.savez(tmp, area=mask.float().mean((1, 2, 3)).cpu().numpy(), mask=np.packbits(small, axis=-1), **out)
        tmp.replace(folder / f"{s:05d}.npz")
        if n % 10 == 0 or n == len(starts):
            left = (time.time() - t0) / n * (len(starts) - n) / 60
            print(f"  group {n} of {len(starts)}, about {left:.0f} minutes left", flush=True)


if __name__ == "__main__":
    main()
