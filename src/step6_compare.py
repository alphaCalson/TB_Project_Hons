"""STEP 6. Compare your results with the numbers printed in the paper."""
import study_settings as cfg
from study_tools import load_json


def main():
    if cfg.QUICK:
        print("  Quick test: the sample is too small to compare with the paper. If you see this, the code works.")
        return
    a, b = load_json("main_results.json"), load_json("main_results.json", cfg.REFERENCE)
    e, f = load_json("exploratory_results.json"), load_json("exploratory_results.json", cfg.REFERENCE)
    rows = []
    for k, m in b["models"].items():
        u, n = k.split("_", 1)
        for s in ("test", "ext"):
            rows.append((f"AUC {cfg.INPUTS[u]}, {cfg.NETWORKS[n]}, {'internal' if s == 'test' else 'external'}",
                         a["models"][k][s]["auc"][0], m[s]["auc"][0]))
    for s in ("test", "ext"):
        rows.append((f"AUC eight simple statistics, {'internal' if s == 'test' else 'external'}",
                     e["image_statistics"]["outside_lungs"][s][0], f["image_statistics"]["outside_lungs"][s][0]))
    lines, worst = [f"{'Result':62s}{'yours':>8s}{'paper':>8s}{'diff':>8s}"], 0
    for name, mine, ref in rows:
        worst = max(worst, abs(mine - ref))
        lines.append(f"{name:62s}{mine:8.3f}{ref:8.3f}{mine - ref:+8.3f}")
    lines += ["", f"Largest difference: {worst:.4f}",
              "Differences up to about 0.01 are expected, because graphics cards and processors round numbers differently."
              if worst <= 0.01 else "Some differences are above 0.01. Use YOUR numbers in the paper, or find out why they differ."]
    text = "\n".join(lines)
    print(text)
    (cfg.RESULTS / "comparison_with_paper.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
