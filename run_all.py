"""Run the whole study.

    .venv\\Scripts\\python run_all.py --quick     small test (checks that everything works)
    .venv\\Scripts\\python run_all.py             full study
    .venv\\Scripts\\python run_all.py --from 3    start at step 3 (for example after changing the analysis)

Everything printed on the screen is also written to results/logs, with the date, the computer,
the package versions and a hash of every code and result file.
"""
import argparse
import datetime
import getpass
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [("step0_check_setup", "Check setup"), ("step1_prepare_images", "Prepare images"),
         ("step2_extract_features", "Segment lungs and extract features"), ("step3_main_analysis", "Main analysis"),
         ("step4_exploratory", "Exploratory analyses"), ("step5_figures", "Figures"), ("step6_compare", "Compare with the paper")]


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def versions():
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for m in ("numpy", "scipy", "scikit-learn", "pillow", "matplotlib", "torch", "torchvision", "timm", "torchxrayvision"):
        try:
            out[m] = version(m)
        except PackageNotFoundError:
            out[m] = "not installed"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small test run")
    ap.add_argument("--from", dest="first", type=int, default=0, choices=range(7), help="first step to run")
    a = ap.parse_args()
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore", TB_QUICK="1" if a.quick else "0")
    results = ROOT / ("results_quick" if a.quick else "results")
    logs = results / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    start = datetime.datetime.now().astimezone()
    name = start.strftime("run_%Y-%m-%d_%H-%M-%S")
    record = {"started": start.isoformat(timespec="seconds"), "quick_test": a.quick, "first_step": a.first, "user": getpass.getuser(),
              "computer": platform.node(), "system": platform.platform(), "processor": platform.processor(),
              "python": platform.python_version(), "packages": versions(), "steps": [], "finished_ok": False}
    with open(logs / f"{name}.txt", "w", encoding="utf-8") as log:
        def say(text):
            print(text, flush=True)
            log.write(text + "\n")
            log.flush()
        say(f"Run started {record['started']} on {record['computer']}")
        for i, (script, title) in enumerate(STEPS):
            if i < a.first:
                continue
            say(f"\n=== STEP {i}: {title} ===")
            t = time.time()
            p = subprocess.Popen([sys.executable, str(ROOT / "src" / f"{script}.py")], env=env, cwd=ROOT, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            for line in p.stdout:
                say(line.rstrip())
            p.wait()
            record["steps"].append({"step": script, "seconds": round(time.time() - t, 1), "ok": p.returncode == 0})
            if p.returncode:
                say(f"\nSTEP {i} STOPPED WITH AN ERROR. Read the message above and see the Problems section in README.md.")
                say(f"After fixing it, continue with: .venv\\Scripts\\python run_all.py {'--quick ' if a.quick else ''}--from {i}")
                break
        else:
            record["finished_ok"] = True
            say(f"\nALL STEPS FINISHED. Results are in: {results}")
    record["finished"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    record["code_sha256"] = {p.name: sha256(p) for p in [ROOT / "run_all.py", *sorted((ROOT / "src").glob("*.py"))]}
    record["result_sha256"] = {p.relative_to(results).as_posix(): sha256(p) for p in sorted(results.rglob("*"))
                               if p.is_file() and "logs" not in p.parts}
    (logs / f"{name}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    sys.exit(0 if record["finished_ok"] else 1)


if __name__ == "__main__":
    main()
