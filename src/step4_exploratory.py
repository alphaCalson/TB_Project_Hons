"""STEP 4. Exploratory analyses added after the main results. Paper: sections 4.2 to 4.7."""
import csv
import numpy as np
from PIL import Image
from scipy.ndimage import laplace
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import study_settings as cfg
from study_tools import Data, auc_ci, fit_predict, load_json, save_json

OUTSIDE = ["mean_out", "sd_out", "p5_out", "median_out", "p95_out", "black_frac", "white_frac", "sharp_out"]
GEOMETRY = ["lung_area", "lung_top", "lung_bottom", "lung_width", "lung_height", "lung_asym"]


def load_predictions(d):
    with open(cfg.RESULTS / "predictions.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: {s: np.array([float(r[k]) for r in rows if r["set"] == s]) for s in ("test", "ext")}
            for k in rows[0] if k not in ("set", "file", "tb")}


def calibration(d, preds):
    out = {}
    for u in ("raw", "seg"):
        for s, idx in (("test", d.test), ("ext", d.ext)):
            p = np.clip(preds[f"{u}_{cfg.VIT}"][s], 1e-6, 1 - 1e-6)
            y = d.y[idx]
            slope = LogisticRegression(C=1e6).fit(np.log(p / (1 - p))[:, None], y).coef_[0, 0]
            out[f"{u}_{s}"] = {"brier": float(brier_score_loss(y, p)), "slope": float(slope),
                               "median_p_nonTB": float(np.median(p[y == 0]))}
    return out


def within_external(d, C, rng):
    """Cross-validation inside the external set: can these features detect TB there at all?"""
    y = d.y[d.ext]
    china = np.array(["CH" in d.path[i] for i in d.ext])
    out = {}
    for u in cfg.INPUTS:
        for n in cfg.NETWORKS:
            k, p = f"{u}_{n}", np.zeros(len(d.ext))
            X = d.X[k][d.ext]
            for tr, va in StratifiedKFold(5, shuffle=True, random_state=cfg.SEED).split(X, y * 2 + china):
                p[va] = fit_predict(C[k], X[tr], y[tr], X[va])
            out[k] = auc_ci(y, p, rng)
    return out


def train_on_external(d, C, rng):
    out = {}
    for u in ("raw", "seg", "bg"):
        k = f"{u}_{cfg.VIT}"
        out[k] = auc_ci(d.y[d.test], fit_predict(C[k], d.X[k][d.ext], d.y[d.ext], d.X[k][d.test]), rng)
    return out


def training_size(d, C):
    """AUC when only part of the development set is used for training (10 random samples each)."""
    out, y = {}, d.y[d.dev]
    for u in ("raw", "seg", "bg"):
        k = f"{u}_{cfg.VIT}"
        X = d.X[k]
        for share in (0.05, 0.1, 0.25, 0.5, 1):
            v = []
            for r in range(10 if share < 1 else 1):
                g = np.random.default_rng(r)
                i = np.concatenate([g.choice(d.dev[y == c], int(round(share * (y == c).sum())), False) for c in (0, 1)])
                p = fit_predict(C[k], X[i], d.y[i], X[np.r_[d.test, d.ext]])
                v.append([roc_auc_score(d.y[d.test], p[:len(d.test)]), roc_auc_score(d.y[d.ext], p[len(d.test):])])
            out[f"{u}_{share}"] = [int(round(share * len(d.dev)))] + np.mean(v, 0).tolist() + np.std(v, 0).tolist()
    return out


def image_statistics(d):
    """Eight simple measurements outside the lungs and six measurements of the lung outline."""
    masks = np.unpackbits(d.X["mask"], axis=-1)
    T = []
    for i, p in enumerate(d.path):
        x = np.asarray(Image.open(cfg.WORK / "images" / (p[:-4] + ".jpg"))).astype("f4")
        m = np.asarray(Image.fromarray(masks[i] * 255).resize((cfg.IMAGE_SIZE,) * 2, Image.BILINEAR)) >= 128
        o = x[~m]                                             # only pixels OUTSIDE the lungs
        r, c = np.where(m.any(1))[0], np.where(m.any(0))[0]
        if len(r) == 0:
            r = c = np.array([0])
        left, right, S = m[:, :160].sum(), m[:, 160:].sum(), cfg.IMAGE_SIZE
        T.append([o.mean(), o.std(), np.percentile(o, 5), np.median(o), np.percentile(o, 95), (o < 10).mean(), (o > 245).mean(),
                  np.abs(laplace(x))[~m].mean(),
                  m.mean(), r[0] / S, r[-1] / S, (c[-1] - c[0]) / S, (r[-1] - r[0]) / S, abs(int(left) - int(right)) / max(left + right, 1)])
    return np.array(T, dtype=float)


def statistics_models(d):
    T, names, rng = image_statistics(d), OUTSIDE + GEOMETRY, np.random.default_rng(cfg.SEED)
    out = {"single": {}}
    for title, cols in (("outside_lungs", OUTSIDE), ("lung_outline", GEOMETRY)):
        X = T[:, [names.index(c) for c in cols]]
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1,
                                           class_weight="balanced", random_state=0).fit(X[d.dev], d.y[d.dev])
        out[title] = {s: auc_ci(d.y[i], m.predict_proba(X[i])[:, 1], rng) for s, i in (("test", d.test), ("ext", d.ext))}
    for j, n in enumerate(OUTSIDE):
        sign = 1 if roc_auc_score(d.y[d.dev], T[d.dev, j]) >= 0.5 else -1      # direction fixed in development data
        out["single"][n] = {s: float(roc_auc_score(d.y[i], sign * T[i, j])) for s, i in (("dev", d.dev), ("test", d.test), ("ext", d.ext))}
    white = T[:, names.index("white_frac")] > 0
    out["any_white_pixel"] = {g: float(white[d.dev][d.group[d.dev] == g].mean()) for g in ("tb", "sick", "health")} | {
        "external_TB": float(white[d.ext][d.y[d.ext] == 1].mean()), "external_normal": float(white[d.ext][d.y[d.ext] == 0].mean())}
    return out


def class_pairs(d, C):
    """Can the classes be separated from each other, with and without lungs?"""
    out = {}
    for u in ("raw", "seg", "bg"):
        k = f"{u}_{cfg.VIT}"
        for a, b in (("tb", "health"), ("tb", "sick"), ("sick", "health")):
            tr, te = (i[np.isin(d.group[i], (a, b))] for i in (d.dev, d.test))
            p = fit_predict(C[k], d.X[k][tr], d.group[tr] == a, d.X[k][te])
            out[f"{u}: {a} vs {b}"] = float(roc_auc_score(d.group[te] == a, p))
    return out


def lesion_subgroups(d, preds, thr):
    y = d.y[d.test] == 1
    info = [d.lesions.get(d.path[i], [0, 0.0, []]) for i in d.test[y]]
    area = np.array([v[1] for v in info])
    cut = np.quantile(area[area > 0], [1 / 3, 2 / 3])
    masks = {"active_only": np.array([set(v[2]) == {1} for v in info]), "latent_only": np.array([set(v[2]) == {2} for v in info]),
             "smallest_third": (area > 0) & (area <= cut[0]), "largest_third": area > cut[1]}
    return {u: {n: [int((preds[f"{u}_{cfg.VIT}"]["test"][y] >= thr[f"{u}_{cfg.VIT}"])[m].sum()), int(m.sum())] for n, m in masks.items()}
            for u in ("raw", "seg", "bg")}


def screening(models):
    """Expected results if 1,000 people were screened."""
    out = {}
    for u in ("raw", "seg"):
        for s in ("test", "ext"):
            sens, spec = models[f"{u}_{cfg.VIT}"][s]["sens"][0], models[f"{u}_{cfg.VIT}"][s]["spec"][0]
            for prev in (0.01, 0.05):
                tp, fp = 1000 * prev * sens, 1000 * (1 - prev) * (1 - spec)
                out[f"{u}_{s}_prevalence_{prev}"] = {"TB_found": tp, "TB_missed": 1000 * prev - tp, "false_alarms": fp,
                                                    "referred": tp + fp, "PPV": tp / (tp + fp)}
    return out


def main():
    d, main_ = Data(), load_json("main_results.json")
    models = main_["models"]
    C, thr = {k: m["C"] for k, m in models.items()}, {k: m["thr"] for k, m in models.items()}
    preds, rng = load_predictions(d), np.random.default_rng(cfg.SEED)
    res = {}
    for name, fn in (("calibration", lambda: calibration(d, preds)),
                     ("within_external", lambda: within_external(d, C, rng)),
                     ("trained_on_external", lambda: train_on_external(d, C, rng)),
                     ("training_size", lambda: training_size(d, C)),
                     ("image_statistics", lambda: statistics_models(d)),
                     ("class_pairs", lambda: class_pairs(d, C)),
                     ("lesion_subgroups", lambda: lesion_subgroups(d, preds, thr)),
                     ("screening_per_1000", lambda: screening(models))):
        res[name] = fn()
        print("  done:", name, flush=True)
    save_json(res, "exploratory_results.json")
    s = res["image_statistics"]["outside_lungs"]
    print(f"  Eight simple numbers from outside the lungs: AUC {s['test'][0]:.3f} internal, {s['ext'][0]:.3f} external")


if __name__ == "__main__":
    main()
