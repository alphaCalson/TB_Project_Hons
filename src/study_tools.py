"""Functions shared by the analysis steps."""
import csv
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import study_settings as cfg


class Data:
    """Images, labels, splits and extracted features.

    dev  = development images (published TBX11K training list)
    test = internal test images (published TBX11K validation list)
    ext  = external test images (Shenzhen and Montgomery County)
    """
    def __init__(self, features=True):
        with open(cfg.WORK / "manifest.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.path = [r["path"] for r in rows]
        self.split = np.array([r["split"] for r in rows])
        self.group = np.array([r["path"].split("/")[0] for r in rows])     # tb, sick, health, extra
        # Shenzhen and Montgomery file names end in _1 for TB and _0 for normal
        self.y = np.array([int(g == "tb" or (g == "extra" and p.endswith("_1.png")))
                           for g, p in zip(self.group, self.path)])
        # Keep one copy of byte-identical files. Development copies are kept first,
        # so a duplicate is removed from the test set and not from development.
        seen, keep = set(), np.zeros(len(rows), bool)
        for s in ("train", "val", "ext"):
            for i in np.where(self.split == s)[0]:
                if rows[i]["md5"] not in seen:
                    seen.add(rows[i]["md5"])
                    keep[i] = True
        self.n_duplicates = int((~keep).sum())
        self.dev, self.test, self.ext = (np.where(keep & (self.split == s))[0] for s in ("train", "val", "ext"))
        if features:
            files = sorted((cfg.WORK / "features").glob("[0-9]*.npz"))
            parts = [np.load(f) for f in files]
            self.X = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
            assert len(self.X["area"]) == len(rows), "Feature files do not match the images. Delete work/features and run step 2 again."
        with open(cfg.WORK / "lesions.json", encoding="utf-8") as f:
            self.lesions = json.load(f)


def classifier(C):
    """Standardise the features, then L2-regularised logistic regression."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))


def fit_predict(C, X_train, y_train, X_new):
    return classifier(C).fit(X_train, y_train).predict_proba(X_new)[:, 1]


def choose_and_train(X, d):
    """Choose C by 5-fold cross-validation in dev only, fix the threshold, then predict both test sets."""
    y = d.y[d.dev]
    folds = list(StratifiedKFold(cfg.FOLDS, shuffle=True, random_state=cfg.SEED).split(d.dev, y))
    best = None
    grid = {}
    for C in cfg.C_GRID:
        oof, aucs = np.zeros(len(d.dev)), []
        for tr, va in folds:
            oof[va] = fit_predict(C, X[d.dev[tr]], y[tr], X[d.dev[va]])
            aucs.append(roc_auc_score(y[va], oof[va]))
        grid[str(C)] = float(np.mean(aucs))
        if best is None or np.mean(aucs) > np.mean(best[1]):
            best = (C, aucs, oof)
    C, aucs, oof = best
    thr = threshold_for_sensitivity(y, oof)
    model = classifier(C).fit(X[d.dev], y)
    pred = {"test": model.predict_proba(X[d.test])[:, 1], "ext": model.predict_proba(X[d.ext])[:, 1]}
    return {"C": C, "grid": grid, "cv": [float(a) for a in aucs], "thr": float(thr)}, pred


def threshold_for_sensitivity(y, p):
    """Highest threshold that still finds at least 90% of the TB images."""
    pos = np.sort(p[y == 1])
    return pos[int(np.floor((1 - cfg.TARGET_SENSITIVITY) * len(pos) + 1e-9))]


def bootstrap_indices(y, rng):
    """Resample TB and non-TB images separately, with replacement."""
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return [np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(cfg.BOOTSTRAPS)]


def ci95(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def auc_ci(y, p, rng):
    """AUC with a bootstrap 95% confidence interval: [auc, low, high]."""
    v = [roc_auc_score(y[i], p[i]) for i in bootstrap_indices(y, rng)]
    return [float(roc_auc_score(y, p))] + ci95(v)


def save_json(obj, name):
    with open(cfg.RESULTS / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


def load_json(name, folder=None):
    with open((folder or cfg.RESULTS) / name, encoding="utf-8") as f:
        return json.load(f)
