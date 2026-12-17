"""STEP 3. Train and test the 12 classifiers (4 inputs x 3 networks). Paper: sections 4.1, 4.2 and 4.8.

Planned before results were seen: inputs "raw" and "seg".
Added after the main results (post hoc controls): inputs "bg" and "sil".
"""
import csv
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
import study_settings as cfg
from study_tools import Data, bootstrap_indices, ci95, choose_and_train, fit_predict, save_json, threshold_for_sensitivity


def evaluate(d, models, preds):
    rng = np.random.default_rng(cfg.SEED)
    boot_auc = {}
    for s, idx in (("test", d.test), ("ext", d.ext)):
        y, g, samples = d.y[idx], d.group[idx], bootstrap_indices(d.y[idx], rng)
        for k in models:
            p, t = preds[k][s], models[k]["thr"]
            metric = {"auc": lambda i: roc_auc_score(y[i], p[i]),
                      "sens": lambda i: (p[i][y[i] == 1] >= t).mean(),
                      "spec": lambda i: (p[i][y[i] == 0] < t).mean()}
            r = {}
            for name, fn in metric.items():
                v = np.array([fn(i) for i in samples])
                r[name] = [float(fn(np.arange(len(y))))] + ci95(v)
                if name == "auc":
                    boot_auc[s, k] = v
            hit = p >= t
            r["confusion_TP_TN_FP_FN"] = [int((hit & (y == 1)).sum()), int((~hit & (y == 0)).sum()),
                                          int((hit & (y == 0)).sum()), int((~hit & (y == 1)).sum())]
            if s == "test":
                for c in ("health", "sick"):
                    r["spec_" + c] = float((~hit[g == c]).mean())
            else:
                r["spec_at_90_sens"] = float((p[y == 0] < threshold_for_sensitivity(y, p)).mean())
                for name, code in (("Shenzhen", "CHNCXR"), ("Montgomery", "MCUCXR")):
                    m = np.array([code in d.path[i] for i in idx])
                    r["auc_" + name] = float(roc_auc_score(y[m], p[m]))
            models[k][s] = r
    return boot_auc


def differences(d, models, preds, boot_auc):
    """Paired differences in AUC: both classifiers are scored on the same resampled images."""
    out = {}
    for s, idx in (("test", d.test), ("ext", d.ext)):
        out[s] = {}
        y, samples = d.y[idx], bootstrap_indices(d.y[idx], np.random.default_rng(cfg.SEED))
        for n in cfg.NETWORKS:
            a, b = f"seg_{n}", f"raw_{n}"
            out[s][f"{a} minus {b}"] = [models[a][s]["auc"][0] - models[b][s]["auc"][0]] + ci95(boot_auc[s, a] - boot_auc[s, b])
            a, b = f"bg_{n}", f"seg_{n}"            # added later, with its own random draw
            v = np.array([roc_auc_score(y[i], preds[a][s][i]) - roc_auc_score(y[i], preds[b][s][i]) for i in samples])
            out[s][f"{a} minus {b}"] = [models[a][s]["auc"][0] - models[b][s]["auc"][0]] + ci95(v)
    return out


def near_duplicates(d, preds):
    """Remove test images that look almost identical to a development image, then recompute AUC."""
    U = d.X[f"raw_{cfg.VIT}"]
    U = U - U[d.dev].mean(0)
    U = U / np.linalg.norm(U, axis=1, keepdims=True)
    keep = (U[d.test] @ U[d.dev].T).max(1) <= 0.95
    y = d.y[d.test]
    return {"removed": int((~keep).sum()), "removed_TB": int((~keep & (y == 1)).sum()),
            "auc_after": {k: float(roc_auc_score(y[keep], preds[k]["test"][keep])) for k in preds if k[:3] in ("raw", "seg")}}


def repeated_rows(d, C, repeats=20):
    """What happens if one row per lesion box is treated as one image (as in the Kaggle data.csv)?"""
    X = d.X[f"seg_{cfg.VIT}"]
    tb = np.where(d.group == "tb")[0]
    rows = np.repeat(tb, [d.lesions.get(d.path[i], [0])[0] for i in tb])
    neg = np.r_[d.dev, d.test]
    neg = neg[d.y[neg] == 0]
    n = min(1105, len(rows), len(neg))      # 1,105 rows per class, as in the honours data set
    res = []
    for r in range(repeats):
        g = np.random.default_rng(r)
        i = np.r_[g.choice(rows, n, False), g.choice(neg, n, False)]
        y, one = d.y[i], []
        for folds in (StratifiedKFold(5, shuffle=True, random_state=r).split(i, y),              # folds by row
                      StratifiedGroupKFold(5, shuffle=True, random_state=r).split(i, y, i)):     # folds by image
            p = np.zeros(len(i))
            for tr, va in folds:
                p[va] = fit_predict(C, X[i[tr]], y[tr], X[i[va]])
            one.append([roc_auc_score(y, p), ((p >= 0.5) == y).mean(), (p[y == 1] >= 0.5).mean(), (p[y == 0] < 0.5).mean()])
        res.append(one)
    res = np.array(res)
    diff = res[:, 0] - res[:, 1]
    return {"order": ["auc", "accuracy", "sensitivity", "specificity"], "by_row": res[:, 0].mean(0).tolist(),
            "by_image": res[:, 1].mean(0).tolist(), "difference": diff.mean(0).tolist(),
            "difference_min": diff.min(0).tolist(), "difference_max": diff.max(0).tolist()}


def main():
    d = Data()
    counts = {n: {g: int((d.group[i] == g).sum()) for g in ("tb", "health", "sick", "extra")} | {"TB_total": int(d.y[i].sum())}
              for n, i in (("development", d.dev), ("internal_test", d.test), ("external_test", d.ext))}
    print("  Images:", {k: sum(v[g] for g in ("tb", "health", "sick", "extra")) for k, v in counts.items()},
          "| duplicates removed:", d.n_duplicates)
    models, preds = {}, {}
    for u in cfg.INPUTS:
        for n in cfg.NETWORKS:
            k = f"{u}_{n}"
            models[k], preds[k] = choose_and_train(d.X[k], d)
            print(f"  trained {cfg.INPUTS[u]:18s} {cfg.NETWORKS[n]:16s} cross-validated AUC {np.mean(models[k]['cv']):.3f}", flush=True)
    boot_auc = evaluate(d, models, preds)
    save_json({"counts": counts, "duplicates_removed": d.n_duplicates, "models": models,
               "differences": differences(d, models, preds, boot_auc), "near_duplicates": near_duplicates(d, preds),
               "repeated_rows": repeated_rows(d, models[f"seg_{cfg.VIT}"]["C"])}, "main_results.json")
    with open(cfg.RESULTS / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["set", "file", "tb"] + list(preds))
        for s, idx in (("test", d.test), ("ext", d.ext)):
            for j, i in enumerate(idx):
                w.writerow([s, d.path[i], d.y[i]] + [repr(float(preds[k][s][j])) for k in preds])
    print("\n  AUC                                  internal   external")
    for k, m in models.items():
        u, n = k.split("_", 1)
        print(f"  {cfg.INPUTS[u]:18s} {cfg.NETWORKS[n]:16s} {m['test']['auc'][0]:8.3f} {m['ext']['auc'][0]:10.3f}")


if __name__ == "__main__":
    main()
