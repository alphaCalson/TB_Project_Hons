"""STEP 1. Make small greyscale copies of the X-rays and list them in work/manifest.csv.

The original images are only read. A hash (md5) of every file is stored to find identical copies.
"""
import collections
import csv
import hashlib
import io
import json
import random
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import study_settings as cfg


def read_list(name):
    with open(cfg.DATASET / "lists" / name, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def list_images():
    items = [(p, "train") for p in read_list("TBX11K_train.txt")] + [(p, "val") for p in read_list("TBX11K_val.txt")]
    for s in ("train", "val"):      # the external folder is split in two; we use both halves as one test set
        folder = cfg.DATASET / "imgs" / "extra" / "mc+shenzhen" / s
        items += [(f"extra/mc+shenzhen/{s}/{f.name}", "ext") for f in folder.glob("*.png")]
    if cfg.QUICK:                   # a small random sample, only to test that the code runs
        random.seed(0)
        by = collections.defaultdict(list)
        for p, s in sorted(items):
            by[s, p.split("/")[0], p[-6:] if s == "ext" else ""].append((p, s))
        items = [x for (s, g, _), v in sorted(by.items())
                 for x in random.sample(v, min(len(v), {"train": 100, "val": 40, "ext": 30}[s]))]
    return sorted(items)            # a fixed order keeps the results reproducible


def make_small_copy(item):
    path, split = item
    raw = (cfg.DATASET / "imgs" / path).read_bytes()
    out = cfg.WORK / "images" / (path[:-4] + ".jpg")
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        img = Image.open(io.BytesIO(raw)).convert("L")
        tmp = out.with_suffix(".tmp")
        img.resize((cfg.IMAGE_SIZE, cfg.IMAGE_SIZE), Image.LANCZOS).save(tmp, "JPEG", quality=95)
        tmp.replace(out)
    return path, split, hashlib.md5(raw).hexdigest()


def save_lesions():
    """Number, total area (share of the image) and type of the TB boxes on each image."""
    with open(cfg.DATASET / "annotations" / "json" / "TBX11K_trainval_only_tb.json", encoding="utf-8") as f:
        ann = json.load(f)
    name = {i["id"]: i["file_name"] for i in ann["images"]}
    out = {}
    for a in ann["annotations"]:
        item = out.setdefault(name[a["image_id"]], [0, 0.0, []])
        item[0] += 1
        item[1] += a["bbox"][2] * a["bbox"][3] / 512 / 512
        item[2].append(a["category_id"])        # 1 = active TB, 2 = latent/obsolete TB
    (cfg.WORK / "lesions.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"  TB images with boxes: {len(out)}, boxes in total: {sum(v[0] for v in out.values())}")


def main():
    items, rows = list_images(), []
    with ThreadPoolExecutor(8) as pool:
        for n, row in enumerate(pool.map(make_small_copy, items), 1):
            rows.append(row)
            if n % 1000 == 0 or n == len(items):
                print(f"  {n} of {len(items)} images")
    with open(cfg.WORK / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "split", "md5"])
        w.writerows(rows)
    copies = len(rows) - len({r[2] for r in rows})
    print(f"  Identical extra copies found: {copies}")
    save_lesions()


if __name__ == "__main__":
    main()
