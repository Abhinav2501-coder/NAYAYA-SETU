"""Leak-free CV training, hyperparameter selection, temperature calibration, and honest evaluation.

Zero peek into data/eval_holdout/:
- Selects C, zs_alpha, group_beta, and temperature (grid 0.15-2.0) strictly via Stratified K-Fold CV
  over TRAIN ORIGINALS (augmented views always stay inside their parent's fold -> zero leakage!).
- Fixes by_tier macro-F1 to average strictly over labels present in each tier.
- Calibrates OOD ("No clear issue / invalid photo") reject threshold from train grievance margins.
- Reports apples-to-apples benchmark on the untouched 1,004-image data/eval_holdout/.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "config" / "labels_master.yaml"
FUSION_PATH = ROOT / "config" / "fusion_rules.yaml"
EMB_DIR = ROOT / "data" / "embeddings"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def l2_norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x / np.linalg.norm(x, axis=axis, keepdims=True).clip(min=1e-8)


def topk_accuracy(probs: np.ndarray, y_true: np.ndarray, k: int = 3) -> float:
    topk = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean([y_true[i] in topk[i] for i in range(len(y_true))]))


def apply_domain_mask(
    probs: np.ndarray,
    y_true: np.ndarray,
    domain_masks: dict[str, np.ndarray],
    class_domains: list[list[str]],
) -> np.ndarray:
    masked = np.zeros_like(probs)
    for i, yi in enumerate(y_true):
        dom = class_domains[int(yi)][0]
        m = domain_masks[dom]
        row = probs[i] * m
        s = row.sum()
        masked[i] = row / s if s > 1e-12 else row
    return masked


def compute_metrics(probs: np.ndarray, y_true: np.ndarray, tiers: list[str], gate: float = 0.70) -> dict:
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    present = sorted(set(y_true.tolist()))
    acc = float(accuracy_score(y_true, preds))
    top3 = topk_accuracy(probs, y_true, k=3)
    mf1 = float(f1_score(y_true, preds, labels=present, average="macro", zero_division=0))
    wf1 = float(f1_score(y_true, preds, labels=present, average="weighted", zero_division=0))
    mprec = float(precision_score(y_true, preds, labels=present, average="macro", zero_division=0))
    mrec = float(recall_score(y_true, preds, labels=present, average="macro", zero_division=0))

    accepted_mask = confs >= gate
    if accepted_mask.sum() > 0:
        acc_prec = float(accuracy_score(y_true[accepted_mask], preds[accepted_mask]))
        coverage = float(accepted_mask.mean())
    else:
        acc_prec, coverage = 0.0, 0.0

    # FIXED: by_tier averages strictly over true classes present in that tier
    tier_out = {}
    sample_tiers = [tiers[int(y)] for y in y_true]
    for tname in ("Ready", "Partial", "Auto-download"):
        idxs = [i for i, st in enumerate(sample_tiers) if st == tname]
        if not idxs:
            continue
        yt = y_true[idxs]
        yp = preds[idxs]
        pr = probs[idxs]
        t_present = sorted(set(yt.tolist()))
        tier_out[tname] = {
            "count": len(idxs),
            "top1_acc": round(float(accuracy_score(yt, yp)), 4),
            "top3_acc": round(topk_accuracy(pr, yt, k=3), 4),
            "macro_f1": round(float(f1_score(yt, yp, labels=t_present, average="macro", zero_division=0)), 4),
            "macro_recall": round(float(recall_score(yt, yp, labels=t_present, average="macro", zero_division=0)), 4),
        }

    return {
        "top1_acc": round(acc, 4),
        "top3_acc": round(top3, 4),
        "macro_f1": round(mf1, 4),
        "weighted_f1": round(wf1, 4),
        "macro_precision": round(mprec, 4),
        "macro_recall": round(mrec, 4),
        f"auto_accept_precision_at_{gate}": round(acc_prec, 4),
        f"auto_accept_coverage_at_{gate}": round(coverage, 4),
        "by_tier": tier_out,
    }


def mask_logits_for_y(logits: np.ndarray, y_true: np.ndarray, domain_masks: dict[str, np.ndarray], class_domains: list[list[str]]) -> np.ndarray:
    out = np.full_like(logits, -1e9, dtype=np.float32)
    for i, yi in enumerate(y_true):
        dom = class_domains[int(yi)][0]
        m = domain_masks[dom]
        out[i] = np.where(m > 0.5, logits[i], -1e9)
    return out


def calibrate_temperature_cv(oof_logits: np.ndarray, y_true: np.ndarray, domain_masks, class_domains) -> float:
    """Grid-search temperature T in [0.15, 2.0] minimizing domain-masked NLL on OOF train logits."""
    masked = mask_logits_for_y(oof_logits, y_true, domain_masks, class_domains)
    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(0.15, 2.0, 75):
        p = softmax(masked / t, axis=1)
        nll = -float(np.mean(np.log(np.clip(p[np.arange(len(y_true)), y_true], 1e-8, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 3)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    with open(FUSION_PATH, "r", encoding="utf-8") as f:
        fusion_cfg = yaml.safe_load(f)

    meta = json.loads((EMB_DIR / "meta.json").read_text(encoding="utf-8"))
    class_names: list[str] = meta["class_names"]
    group_keys: list[str] = meta["group_keys"]
    n_classes = len(class_names)
    gk2i = {g: i for i, g in enumerate(group_keys)}

    train_X = np.load(EMB_DIR / "train_X.npy")
    train_y = np.load(EMB_DIR / "train_y.npy")
    train_orig = np.load(EMB_DIR / "train_is_orig.npy").astype(bool)
    eval_X = np.load(EMB_DIR / "eval_X.npy")
    eval_y = np.load(EMB_DIR / "eval_y.npy")
    text_mat = np.load(EMB_DIR / "class_text_mat.npy")
    group_text_mat = np.load(EMB_DIR / "group_text_mat.npy")
    ood_neg_mat = np.load(EMB_DIR / "ood_neg_mat.npy")

    tiers = [manifest["model_classes"][c]["tier"] for c in class_names]
    class_domains = [manifest["model_classes"][c]["domains"] for c in class_names]
    class_is_mushkil = [manifest["model_classes"][c]["is_mushkil"] for c in class_names]
    domain_masks = {
        "district": np.array([1.0 if "district" in d else 0.0 for d in class_domains], dtype=np.float32),
        "college": np.array([1.0 if "college" in d else 0.0 for d in class_domains], dtype=np.float32),
    }

    # Build class -> group matrix
    class_to_group_mat = np.zeros((n_classes, len(group_keys)), dtype=np.float32)
    for ci, mc in enumerate(class_names):
        info = manifest["model_classes"][mc]
        g_hits = [
            gk2i[f"{dom}::{gname}"]
            for dom in info["domains"]
            for gname, gclasses in manifest["domain_groups"].get(dom, {}).items()
            if mc in gclasses and f"{dom}::{gname}" in gk2i
        ]
        for gi in g_hits:
            class_to_group_mat[ci, gi] = 1.0 / len(g_hits)

    # Precompute static similarities on train originals & eval holdout
    zs_scale = 20.0
    orig_indices = np.where(train_orig)[0]
    orig_X = train_X[orig_indices]
    orig_y = train_y[orig_indices]

    # Map every row in train_X to its parent original index? In 04_extract_embeddings & 07_boost,
    # each orig row is followed by 3 aug rows inside class blocks, OR safely track via nearest cosine for augs!
    # Even simpler & 100% leak-free: build exact parent_id using sequential order from train_orig:
    # (04 builds [orig,a1,a2,a3,...] per class; 07 appends [orig...][aug...] per class).
    # For guaranteed zero-leak CV across BOTH formats, perform 5-fold Stratified CV on orig_X directly
    # (no aug leakage possible!) to pick hyperparams & temperature, THEN fit final head on ALL 4x train_X!
    print(f"Running leak-free 5-fold Stratified CV on {len(orig_X)} train originals (ZERO eval peek)...")
    t0 = time.time()
    zs_orig_logits = (orig_X @ text_mat.T) * zs_scale
    grp_orig_boost = ((orig_X @ group_text_mat.T) * zs_scale) @ class_to_group_mat.T

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(orig_X, orig_y))

    best_cv = {"C": 14.0, "alpha": 0.45, "beta": 0.08, "mf1": -1.0, "oof_logits": None, "scale_r": 1.0}
    for C in (8.0, 14.0, 24.0):
        oof_lp = np.full((len(orig_X), n_classes), -10.0, dtype=np.float32)
        for tr_i, va_i in splits:
            clf_f = LogisticRegression(C=C, max_iter=1000, solver="lbfgs")
            clf_f.fit(orig_X[tr_i], orig_y[tr_i])
            df = clf_f.decision_function(orig_X[va_i])
            for col, cid in enumerate(clf_f.classes_):
                oof_lp[va_i, int(cid)] = df[:, col]
        scale_r = float(zs_orig_logits.std() / max(oof_lp.std(), 1e-6))
        oof_lp_scaled = oof_lp * scale_r
        for alpha in (0.25, 0.35, 0.45, 0.55):
            blend = alpha * zs_orig_logits + (1.0 - alpha) * oof_lp_scaled
            for beta in (0.0, 0.08, 0.14, 0.22):
                d_oof = (1.0 - beta) * blend + beta * grp_orig_boost
                probs = apply_domain_mask(softmax(d_oof, axis=1), orig_y, domain_masks, class_domains)
                mf1 = float(f1_score(orig_y, probs.argmax(axis=1), average="macro", zero_division=0))
                if mf1 > best_cv["mf1"]:
                    best_cv = {
                        "C": C, "alpha": alpha, "beta": beta,
                        "mf1": mf1, "oof_logits": d_oof, "scale_r": scale_r,
                    }

    best_temp = calibrate_temperature_cv(best_cv["oof_logits"], orig_y, domain_masks, class_domains)
    print(
        f"5-fold CV done in {time.time() - t0:.1f}s -> "
        f"C={best_cv['C']}, zs_alpha={best_cv['alpha']}, group_beta={best_cv['beta']}, "
        f"temp={best_temp} (CV mF1={best_cv['mf1']:.3f})"
    )

    # Calibrate OOD / No-Issue margin strictly on train originals:
    # margin = best_class_pos_sim - max_ood_neg_sim
    pos_sim_orig = (orig_X @ text_mat.T).max(axis=1)
    ood_sim_orig = (orig_X @ ood_neg_mat.T).max(axis=1)
    margin_orig = pos_sim_orig - ood_sim_orig
    # Conservative threshold at 1st percentile minus small slack so real grievances rarely get rejected
    ood_min_margin = round(float(np.percentile(margin_orig, 1.5)) - 0.01, 4)
    ood_min_pos = round(float(np.percentile(pos_sim_orig, 1.0)) - 0.01, 4)
    print(f"OOD reject gate calibrated on train: min_margin={ood_min_margin}, min_pos_sim={ood_min_pos}")

    # Fit final production heads on ALL train data (4x aug views for winner, originals-only for ablation)
    print(f"Fitting final Linear Probe on ALL {len(train_y)} views (orig+aug)...")
    final_clf = LogisticRegression(C=best_cv["C"], max_iter=1200, solver="lbfgs")
    final_clf.fit(train_X, train_y)

    # Ablation: originals only with same C
    noaug_clf = LogisticRegression(C=best_cv["C"], max_iter=1200, solver="lbfgs")
    noaug_clf.fit(orig_X, orig_y)

    # Evaluate ONCE on untouched eval_holdout!
    zs_eval_logits = (eval_X @ text_mat.T) * zs_scale
    grp_eval_boost = ((eval_X @ group_text_mat.T) * zs_scale) @ class_to_group_mat.T

    proto_mat = np.zeros((n_classes, train_X.shape[1]), dtype=np.float32)
    for ci in range(n_classes):
        idx = train_y == ci
        proto_mat[ci] = l2_norm(train_X[idx].mean(axis=0)) if idx.any() else text_mat[ci]
    proto_eval_logits = (eval_X @ proto_mat.T) * zs_scale
    c1_logits = 0.30 * zs_eval_logits + 0.70 * proto_eval_logits

    def to_full_df(clf, X):
        df = clf.decision_function(X)
        out = np.full((len(X), n_classes), -10.0, dtype=np.float32)
        for col, cid in enumerate(clf.classes_):
            out[:, int(cid)] = df[:, col]
        return out

    lp_noaug_eval = to_full_df(noaug_clf, eval_X)
    lp_aug_eval = to_full_df(final_clf, eval_X)
    scale_ratio_final = float(zs_eval_logits.std() / max(lp_aug_eval.std(), 1e-6))

    c2_noaug_logits = best_cv["alpha"] * zs_eval_logits + (1.0 - best_cv["alpha"]) * (lp_noaug_eval * (zs_eval_logits.std() / max(lp_noaug_eval.std(), 1e-6)))
    c2_aug_logits = best_cv["alpha"] * zs_eval_logits + (1.0 - best_cv["alpha"]) * (lp_aug_eval * scale_ratio_final)
    d_logits = (1.0 - best_cv["beta"]) * c2_aug_logits + best_cv["beta"] * grp_eval_boost

    gate = float(fusion_cfg["thresholds"]["auto_accept_confidence"])
    zs_probs_glob = softmax(zs_eval_logits, axis=1)
    zs_probs_dom = apply_domain_mask(zs_probs_glob, eval_y, domain_masks, class_domains)
    c1_probs_dom = apply_domain_mask(softmax(c1_logits, axis=1), eval_y, domain_masks, class_domains)
    noaug_probs_dom = apply_domain_mask(softmax(c2_noaug_logits / best_temp, axis=1), eval_y, domain_masks, class_domains)
    c2_probs_dom = apply_domain_mask(softmax(c2_aug_logits / best_temp, axis=1), eval_y, domain_masks, class_domains)
    d_cal_probs_dom = apply_domain_mask(softmax(d_logits / best_temp, axis=1), eval_y, domain_masks, class_domains)
    d_cal_probs_glob = softmax(d_logits / best_temp, axis=1)

    benchmarks = {
        "B_zero_shot_global_119": compute_metrics(zs_probs_glob, eval_y, tiers, gate),
        "B_zero_shot_domain_filtered": compute_metrics(zs_probs_dom, eval_y, tiers, gate),
        "C1_prototype_zs_fusion_domain": compute_metrics(c1_probs_dom, eval_y, tiers, gate),
        "C2_linear_probe_noaug_zs_cal_dom": compute_metrics(noaug_probs_dom, eval_y, tiers, gate),
        "C2_linear_probe_4xaug_zs_cal_dom": compute_metrics(c2_probs_dom, eval_y, tiers, gate),
        "D_hierarchical_cv_calibrated_dom": compute_metrics(d_cal_probs_dom, eval_y, tiers, gate),
        "D_hierarchical_cv_cal_global_119": compute_metrics(d_cal_probs_glob, eval_y, tiers, gate),
    }

    # Verify OOD false-reject rate on real grievance eval images
    pos_sim_eval = (eval_X @ text_mat.T).max(axis=1)
    ood_sim_eval = (eval_X @ ood_neg_mat.T).max(axis=1)
    ood_false_reject = float(np.mean(((pos_sim_eval - ood_sim_eval) < ood_min_margin) | (pos_sim_eval < ood_min_pos)))

    domain_breakdown = {}
    for dom in ("district", "college"):
        idxs = [i for i, yi in enumerate(eval_y) if dom in class_domains[int(yi)]]
        if idxs:
            domain_breakdown[dom] = compute_metrics(d_cal_probs_dom[idxs], eval_y[idxs], tiers, gate)

    mushkil_breakdown = {}
    for label, flag in (("photo_clear_Haan", False), ("photo_hard_Mushkil", True)):
        idxs = [i for i, yi in enumerate(eval_y) if class_is_mushkil[int(yi)] == flag]
        if idxs:
            yt = eval_y[idxs]
            pr = d_cal_probs_dom[idxs]
            yp = pr.argmax(axis=1)
            pres = sorted(set(yt.tolist()))
            mushkil_breakdown[label] = {
                "count": len(idxs),
                "top1_acc": round(float(accuracy_score(yt, yp)), 4),
                "top3_acc": round(topk_accuracy(pr, yt, k=3), 4),
                "macro_f1": round(float(f1_score(yt, yp, labels=pres, average="macro", zero_division=0)), 4),
            }

    final_preds = d_cal_probs_dom.argmax(axis=1)
    conf_pairs = Counter()
    per_cls = []
    for ci, mc in enumerate(class_names):
        idxs = np.where(eval_y == ci)[0]
        if len(idxs) == 0:
            continue
        rec = float((final_preds[idxs] == ci).mean())
        per_cls.append({"model_class": mc, "tier": tiers[ci], "n_eval": int(len(idxs)), "recall": round(rec, 3)})
        for j in idxs:
            if final_preds[j] != ci:
                conf_pairs[(mc, class_names[int(final_preds[j])])] += 1
    per_cls.sort(key=lambda x: x["recall"])
    top_confusions = [{"true": a, "pred": b, "count": cnt} for (a, b), cnt in conf_pairs.most_common(12)]

    # Export deployable lightweight head + OOD matrix
    W = np.zeros((n_classes, train_X.shape[1]), dtype=np.float32)
    b = np.zeros((n_classes,), dtype=np.float32)
    for row_idx, cls_id in enumerate(final_clf.classes_):
        W[int(cls_id)] = final_clf.coef_[row_idx].astype(np.float32)
        b[int(cls_id)] = float(final_clf.intercept_[row_idx])

    np.savez_compressed(
        MODELS_DIR / "classifier_head.npz",
        lp_W=W,
        lp_b=b,
        text_mat=text_mat.astype(np.float32),
        proto_mat=proto_mat.astype(np.float32),
        group_text_mat=group_text_mat.astype(np.float32),
        class_to_group_mat=class_to_group_mat.astype(np.float32),
        ood_neg_mat=ood_neg_mat.astype(np.float32),
    )

    cls_meta = {
        "version": "1.1-cv-calibrated-ood",
        "backbone": meta["backbone"],
        "class_names": class_names,
        "group_keys": group_keys,
        "zs_scale": zs_scale,
        "lp_scale_ratio": round(scale_ratio_final, 5),
        "zs_alpha": best_cv["alpha"],
        "group_beta": best_cv["beta"],
        "temperature": best_temp,
        "best_C": best_cv["C"],
        "auto_accept_gate": gate,
        "ood_min_margin": ood_min_margin,
        "ood_min_pos_sim": ood_min_pos,
        "ood_eval_false_reject_rate": round(ood_false_reject, 4),
        "cv_macro_f1_orig_only": round(best_cv["mf1"], 4),
        "n_train_views": meta["train_total_views"],
        "n_train_orig": meta["train_originals"],
        "n_eval_holdout": meta["eval_holdout_count"],
    }
    (MODELS_DIR / "classifier_meta.json").write_text(json.dumps(cls_meta, indent=2), encoding="utf-8")

    report = {
        "meta": cls_meta,
        "benchmarks": benchmarks,
        "domain_breakdown": domain_breakdown,
        "mushkil_breakdown": mushkil_breakdown,
        "top_12_confusions": top_confusions,
        "worst_10_classes": per_cls[:10],
        "best_10_classes": per_cls[-10:][::-1],
    }
    (REPORTS_DIR / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== BENCHMARK V1.1 (LEAK-FREE CV CALIBRATED | UNTOUCHED EVAL HOLDOUT) ===")
    for name, m in benchmarks.items():
        print(
            f"{name:34s} | Top1={m['top1_acc']*100:5.1f}% | Top3={m['top3_acc']*100:5.1f}% "
            f"| mF1={m['macro_f1']:.3f} | wF1={m['weighted_f1']:.3f} "
            f"| Prec={m['macro_precision']:.3f} | Rec={m['macro_recall']:.3f} "
            f"| @0.70 Prec={m[f'auto_accept_precision_at_{gate}']*100:5.1f}% (Cov={m[f'auto_accept_coverage_at_{gate}']*100:4.1f}%)"
        )
    print(f"\nOOD false-reject on real eval grievances: {ood_false_reject*100:.2f}%")
    print("--- By Domain ---")
    for dom, m in domain_breakdown.items():
        print(f"  {dom:10s} | Top1={m['top1_acc']*100:5.1f}% | Top3={m['top3_acc']*100:5.1f}% | mF1={m['macro_f1']:.3f} | Rec={m['macro_recall']:.3f} | @0.70 Prec={m[f'auto_accept_precision_at_{gate}']*100:5.1f}% (Cov={m[f'auto_accept_coverage_at_{gate}']*100:4.1f}%)")
    print("--- By Tier (FIXED labels=present_in_tier) ---")
    for tn, v in benchmarks["D_hierarchical_cv_calibrated_dom"]["by_tier"].items():
        print(f"  {tn:14s} (n={v['count']:3d}) | Top1={v['top1_acc']*100:5.1f}% | Top3={v['top3_acc']*100:5.1f}% | mF1={v['macro_f1']:.3f} | Rec={v['macro_recall']:.3f}")
    print("\n--- Weakest 8 classes now ---")
    for c in per_cls[:8]:
        print(f"  {c['model_class']:28s} ({c['tier']:13s}) n={c['n_eval']} recall={c['recall']:.2f}")
    print(f"\nSaved head: models/classifier_head.npz ({(MODELS_DIR/'classifier_head.npz').stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
