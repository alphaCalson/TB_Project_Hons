"""STEP 0. Check that the dataset, packages and graphics card are ready."""
import importlib
import shutil
import sys
import study_settings as cfg


def main():
    ok = True
    print("Python", sys.version.split()[0])
    for m in ("numpy", "scipy", "sklearn", "PIL", "matplotlib", "torch", "torchvision", "timm", "torchxrayvision"):
        try:
            print(f"  {m:16s}", getattr(importlib.import_module(m), "__version__", "installed"))
        except Exception as e:
            ok = False
            print(f"  {m:16s} MISSING ({e})")
    try:
        import torch
        if torch.cuda.is_available():
            print("Graphics card:", torch.cuda.get_device_name(0))
        else:
            print("Graphics card: not available to PyTorch. The code will still work on the processor, but slowly.")
    except Exception:
        pass
    print("Dataset folder:", cfg.DATASET)
    for sub in ("imgs/tb", "imgs/sick", "imgs/health", "imgs/extra/mc+shenzhen", "lists/TBX11K_train.txt",
                "lists/TBX11K_val.txt", "annotations/json/TBX11K_trainval_only_tb.json"):
        found = (cfg.DATASET / sub).exists()
        ok &= found
        print("  ", "found  " if found else "MISSING", sub)
    free = shutil.disk_usage(cfg.PROJECT).free / 1e9
    print(f"Free disk space: {free:.0f} GB (the project needs about 2 GB)")
    if not ok:
        raise SystemExit("\nSomething is missing. If it is the dataset, correct DATASET in src/study_settings.py.")
    print("Everything is ready.")


if __name__ == "__main__":
    main()
