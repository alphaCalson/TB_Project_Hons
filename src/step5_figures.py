"""STEP 5. Draw the six figures of the paper from the saved results."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import roc_curve
import study_settings as cfg
from study_tools import load_json

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
NET_STYLE = {cfg.VIT: (BLUE, "o"), cfg.RESNET: (ORANGE, "s"), cfg.EFFNET: (GREEN, "^")}
MAIN_INPUTS = (("raw", BLUE, "-", "o"), ("seg", ORANGE, "--", "s"), ("bg", GREEN, "-.", "^"))
SETS = (("test", "Internal test"), ("ext", "External test"))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999"})


def save(fig, name):
    fig.savefig(cfg.FIGURES / name, dpi=300)
    plt.close(fig)


def fig1_design(counts):
    total = lambda s: sum(counts[s][g] for g in ("tb", "health", "sick", "extra"))
    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    ax.axis("off")
    ax.set(xlim=(0, 100), ylim=(0, 52))

    def box(x, y, w, h, text, face="#eef4fc", edge=BLUE):
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.3,rounding_size=1", fc=face, ec=edge))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.8, linespacing=1.35)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops={"arrowstyle": "-|>", "color": "#666666"})

    box(1, 36, 27, 14, "TBX11K\nlabelled images,\nduplicate files removed")
    box(1, 19, 27, 12, f"Development: {total('development'):,}\nInternal test: {total('internal_test'):,}")
    box(1, 2, 27, 12, f"External test: {total('external_test'):,}\nShenzhen, Montgomery", "#fdf1ea", ORANGE)
    box(36, 19, 23, 12, "Public lung\nsegmentation (PSPNet)")
    arrow(14.5, 35.5, 14.5, 31.7)
    arrow(28.6, 25, 35.4, 25)
    arrow(28.6, 8, 36, 18.4)
    for i, name in enumerate(("Whole image", "Lungs only", "Lungs removed*", "Lung outline only*")):
        y = 42 - i * 13.3
        box(65, y, 16, 7.5, name, "#eaf8f5", GREEN)
        arrow(59.6, 25, 64.4, y + 3.75)
        arrow(81.6, y + 3.75, 85.4, 25 + (1.5 - i) * 3)
    box(86, 12, 13, 26, "3 frozen\nnetworks\n+\nlogistic\nregression\n\nsame settings\nfor all inputs")
    ax.text(65, -1.2, "* control added after main results", fontsize=7, color="#666666", va="top")
    fig.tight_layout(pad=0.3)
    save(fig, "figure1_design.png")


def fig2_examples():
    with open(cfg.WORK / "manifest.csv", encoding="utf-8") as f:
        paths = [r["path"] for r in csv.DictReader(f)]

    def pick(wanted, rule):
        return wanted if wanted in paths else next(p for p in paths if rule(p))

    ext_tb = [p for p in paths if "CHNCXR" in p and p.endswith("_1.png")]
    chosen = (("TB", pick("tb/tb0003.png", lambda p: p.startswith("tb/"))),
              ("Sick, non-TB", pick("sick/s0100.png", lambda p: p.startswith("sick/"))),
              ("Healthy", pick("health/h0100.png", lambda p: p.startswith("health/"))),
              ("External TB", ext_tb[min(3, len(ext_tb) - 1)]))
    fig, axes = plt.subplots(4, 4, figsize=(6.2, 6.3))
    for n_row, (row, (label, p)) in enumerate(zip(axes, chosen)):
        x = np.asarray(Image.open(cfg.WORK / "images" / (p[:-4] + ".jpg"))).astype(float)
        x = (x - x.min()) / max(x.max() - x.min(), 1)
        k = paths.index(p)
        shard = np.load(cfg.WORK / "features" / f"{k // cfg.SHARD * cfg.SHARD:05d}.npz")
        m = np.unpackbits(shard["mask"], axis=-1)[k % cfg.SHARD]
        m = np.asarray(Image.fromarray(m * 255).resize((cfg.IMAGE_SIZE,) * 2, Image.BILINEAR)) >= 128
        for ax, img, title in zip(row, (x, x * m, x * ~m, m * 1.0), cfg.INPUTS.values()):
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            ax.set(xticks=[], yticks=[])
            for s in ax.spines.values():
                s.set_visible(False)
            if n_row == 0:
                ax.set_title(title, fontsize=9)
        row[0].set_ylabel(label)
    fig.tight_layout(pad=0.4)
    save(fig, "figure2_inputs.png")


def fig3_auc(models):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for ax, (s, title) in zip(axes, SETS):
        for i, u in enumerate(cfg.INPUTS):
            for j, (n, (colour, marker)) in enumerate(NET_STYLE.items()):
                auc, lo, hi = models[f"{u}_{n}"][s]["auc"]
                y = i + (j - 1) * 0.22
                ax.plot([lo, hi], [y, y], color=colour, lw=2)
                ax.plot(auc, y, marker, color=colour, ms=7, mec="white", label=cfg.NETWORKS[n] if i == 0 else None)
                ax.text(1.01, y, f"{auc:.2f}", va="center", fontsize=7.5, color="#444444")
        ax.axvline(0.5, color="#999999", lw=1, ls=":")
        ax.text(0.505, -0.52, "chance", fontsize=7.5, color="#666666")
        ax.set(xlim=(0.4, 1), ylim=(3.5, -0.6), xlabel="AUC (95% CI)")
        ax.grid(axis="x", color="#eeeeee")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=9.5, pad=8)
    axes[0].set_yticks(range(4), list(cfg.INPUTS.values()))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "figure3_auc.png")


def fig4_roc(models):
    with open(cfg.RESULTS / "predictions.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.5), sharey=True)
    for ax, (s, title) in zip(axes, SETS):
        part = [r for r in rows if r["set"] == s]
        y = [int(r["tb"]) for r in part]
        for u, colour, line, _ in MAIN_INPUTS:
            k = f"{u}_{cfg.VIT}"
            fpr, tpr, _ = roc_curve(y, [float(r[k]) for r in part])
            ax.plot(fpr, tpr, color=colour, ls=line, lw=2, label=f"{cfg.INPUTS[u]} ({models[k][s]['auc'][0]:.3f})")
        ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls=":")
        ax.set(xlim=(-0.01, 1), ylim=(0, 1.01), xlabel="1 − specificity", aspect="equal")
        ax.grid(color="#eeeeee")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=9.5)
        ax.legend(frameon=False, fontsize=8, loc="lower right", title="Input (AUC)", title_fontsize=8)
    axes[0].set_ylabel("Sensitivity")
    fig.tight_layout()
    save(fig, "figure4_roc.png")


def fig5_training_size(size):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2), sharey=True)
    for j, (ax, (_, title)) in enumerate(zip(axes, SETS)):
        for u, colour, _, marker in MAIN_INPUTS:
            v = np.array([size[f"{u}_{f}"] for f in ("0.05", "0.1", "0.25", "0.5", "1")])
            ax.errorbar(v[:, 0], v[:, 1 + j], v[:, 3 + j], color=colour, marker=marker, ms=6, lw=2, elinewidth=1,
                        capsize=2, mec="white", label=cfg.INPUTS[u])
        ax.set_xscale("log")
        ax.set_xticks(v[:, 0], [f"{int(n):,}" for n in v[:, 0]], fontsize=7.5)
        ax.minorticks_off()
        ax.axhline(0.5, color="#999999", ls=":", lw=1)
        ax.grid(axis="y", color="#eeeeee")
        ax.set(xlabel="Training images (log scale)", ylim=(None if cfg.QUICK else 0.45, 1.01))
        ax.set_title(title, loc="left", fontweight="bold", fontsize=9.5)
    axes[0].set_ylabel("AUC")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "figure5_training_size.png")


def fig6_statistics(stats):
    names = {"white_frac": "Near-white pixel share", "sharp_out": "Sharpness", "sd_out": "Contrast (SD)",
             "p95_out": "Bright level (95th pct.)", "black_frac": "Near-black pixel share", "median_out": "Median brightness",
             "p5_out": "Dark level (5th pct.)", "mean_out": "Mean brightness"}
    both = stats["outside_lungs"]
    rows = [("All 8 combined", both["test"][0], both["ext"][0])]
    rows += [(names[n], v["test"], v["ext"]) for n, v in sorted(stats["single"].items(), key=lambda t: -t[1]["dev"])]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for i, (_, a, b) in enumerate(rows):
        ax.plot([a, b], [i, i], color="#cccccc", zorder=1)
        ax.plot(a, i, "o", color=BLUE, ms=8, mec="white", label="Internal test" if i == 0 else None)
        ax.plot(b, i, "s", color=ORANGE, ms=7, mec="white", label="External test" if i == 0 else None)
    ax.axvline(0.5, color="#999999", ls=":", lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set(xlim=(0.2, 1), xlabel="AUC for TB")
    ax.grid(axis="x", color="#eeeeee")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "figure6_simple_statistics.png")


def main():
    r, e = load_json("main_results.json"), load_json("exploratory_results.json")
    fig1_design(r["counts"])
    fig2_examples()
    fig3_auc(r["models"])
    fig4_roc(r["models"])
    fig5_training_size(e["training_size"])
    fig6_statistics(e["image_statistics"])
    print("  Figures saved in", cfg.FIGURES)


if __name__ == "__main__":
    main()
