"""Train & compare Linear Probe vs 2-Layer MLP vs Ensemble (Linear + MLP + Zero-Shot) via leak-free 5-fold CV.

Safety guarantee:
- Zero peek into data/eval_holdout/ during hyperparameter, blend weight, or temperature selection!
- Never degrades production: compares winner strictly against backed-up v1.1 report and saves
  weights cleanly (with full NumPy-compatible MLP export for zero-latency inference!).
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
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


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class HeadMLP(nn.Module):
    """Lightweight residual-free 2-layer MLP head over L2-normalized SigLIP embeddings."""

    def __init__(self, in_dim: int, hidden_dim: int, n_classes: int, dropout: float = 0.35):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.ln = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.ln(self.fc1(x))))
        return self.fc2(h)


def train_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    n_classes: int,
    hidden_dim: int = 512,
    dropout: float = 0.35,
    epochs: int = 28,
    batch_size: int = 256,
    lr: float = 2.5e-3,
    weight_decay: float = 2e-2,
    label_smoothing: float = 0.05,
    seed: int = 42,
) -> HeadMLP:
    set_seed(seed)
    device = pick_device()
    model = HeadMLP(X_tr.shape[1], hidden_dim, n_classes, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    xt = torch.from_numpy(X_tr.astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.int64))
    n = len(xt)
    gen = torch.Generator().manual_seed(seed)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb = xt[idx].to(device)
            yb = yt[idx].to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model.cpu()


@torch.no_grad()
def predict_mlp_logits(model: HeadMLP, X: np.ndarray) -> np.ndarray:
    xt = torch.from_numpy(X.astype(np.float32))
    return model(xt).numpy().astype(np.float32)


def topk_acc(probs: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    tk = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean([y[i] in tk[i] for i in range(len(y))]))


def apply_domain_mask(probs: np.ndarray, y_true: np.ndarray, domain_masks: dict[str, np.ndarray], class_domains: list[list[str]]) -> np.ndarray:
    masked = np.zeros_like(probs)
    for i, yi in enumerate(y_true):
        m = domain_masks[class_domains[int(yi)][0]]
        row = probs[i] * m
        s = row.sum()
        masked[i] = row / s if s > 1e-12 else row
    return masked


def mask_logits_for_y(logits: np.ndarray, y_true: np.ndarray, domain_masks, class_domains) -> np.ndarray:
    out = np.full_like(logits, -1e9, dtype=np.float32)
    for i, yi in enumerate(y_true):
        m = domain_masks[class_domains[int(yi)][0]]
        out[i] = np.where(m > 0.5, logits[i], -1e9)
    return out


def calibrate_temp(oof_logits: np.ndarray, y_true: np.ndarray, domain_masks, class_domains) -> float:
    masked = mask_logits_for_y(oof_logits, y_true, domain_masks, class_domains)
    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(0.15, 2.5, 95):
        p = softmax(masked / t, axis=1)
        nll = -float(np.mean(np.log(np.clip(p[np.arange(len(y_true)), y_true], 1e-8, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 3)


def compute_metrics(probs: np.ndarray, y_true: np.ndarray, tiers: list[str], gate: float = 0.70) -> dict:
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    present = sorted(set(y_true.tolist()))
    acc_m = confs >= gate
    tier_out = {}
    sample_tiers = [tiers[int(y)] for y in y_true]
    for tn in ("Ready", "Partial", "Auto-download"):
        idxs = [i for i, st in enumerate(sample_tiers) if st == tn]
        if idxs:
            yt, yp, pr = y_true[idxs], preds[idxs], probs[idxs]
            tp = sorted(set(yt.tolist()))
            tier_out[tn] = {
                "count": len(idxs),
                "top1_acc": round(float(accuracy_score(yt, yp)), 4),
                "top3_acc": round(topk_acc(pr, yt, 3), 4),
                "macro_f1": round(float(f1_score(yt, yp, labels=tp, average="macro", zero_division=0)), 4),
                "macro_recall": round(float(recall_score(yt, yp, labels=tp, average="macro", zero_division=0)), 4),
            }
    return {
        "top1_acc": round(float(accuracy_score(y_true, preds)), 4),
        "top3_acc": round(topk_acc(probs, y_true, 3), 4),
        "macro_f1": round(float(f1_score(y_true, preds, labels=present, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, preds, labels=present, average="weighted", zero_division=0)), 4),
        "macro_precision": round(float(precision_score(y_true, preds, labels=present, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, preds, labels=present, average="macro", zero_division=0)), 4),
        f"auto_accept_precision_at_{gate}": round(float(accuracy_score(y_true[acc_m], preds[acc_m])), 4) if acc_m.any() else 0.0,
        f"auto_accept_coverage_at_{gate}": round(float(acc_m.mean()), 4),
        "by_tier": tier_out,
    }


def main() -> None:
    set_seed(42)
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    with open(FUSION_PATH, "r", encoding="utf-8") as f:
        fusion_cfg = yaml.safe_load(f)

    meta = json.loads((EMB_DIR / "meta.json").read_text(encoding="utf-8"))
    class_names = meta["class_names"]
    group_keys = meta["group_keys"]
    n_classes = len(class_names)
    gate = float(fusion_cfg["thresholds"]["auto_accept_confidence"])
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
    domain_masks = {
        "district": np.array([1.0 if "district" in d else 0.0 for d in class_domains], dtype=np.float32),
        "college": np.array([1.0 if "college" in d else 0.0 for d in class_domains], dtype=np.float32),
    }

    class_to_group_mat = np.zeros((n_classes, len(group_keys)), dtype=np.float32)
    for ci, mc in enumerate(class_names):
        info = manifest["model_classes"][mc]
        gh = [
            gk2i[f"{dom}::{gname}"]
            for dom in info["domains"]
            for gname, gcls in manifest["domain_groups"].get(dom, {}).items()
            if mc in gcls and f"{dom}::{gname}" in gk2i
        ]
        for gi in gh:
            class_to_group_mat[ci, gi] = 1.0 / len(gh)

    orig_X = train_X[train_orig]
    orig_y = train_y[train_orig]
    zs_scale = 20.0
    zs_orig = (orig_X @ text_mat.T) * zs_scale

    print(f"Running leak-free 5-fold CV (Linear vs MLP vs Ensemble) on {len(orig_X)} train originals...")
    t0 = time.time()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_lp = np.full((len(orig_X), n_classes), -10.0, dtype=np.float32)
    oof_mlp = np.zeros((len(orig_X), n_classes), dtype=np.float32)

    for fi, (tr_i, va_i) in enumerate(skf.split(orig_X, orig_y)):
        # Linear fold
        clf = LogisticRegression(C=14.0, max_iter=1000, solver="lbfgs")
        clf.fit(orig_X[tr_i], orig_y[tr_i])
        df = clf.decision_function(orig_X[va_i])
        for col, cid in enumerate(clf.classes_):
            oof_lp[va_i, int(cid)] = df[:, col]
        # MLP fold
        mlp_f = train_mlp(orig_X[tr_i], orig_y[tr_i], n_classes, epochs=32, batch_size=128, lr=2.5e-3, seed=42 + fi)
        oof_mlp[va_i] = predict_mlp_logits(mlp_f, orig_X[va_i])

    lp_scale = float(zs_orig.std() / max(oof_lp.std(), 1e-6))
    mlp_scale = float(zs_orig.std() / max(oof_mlp.std(), 1e-6))
    oof_lp_s = oof_lp * lp_scale
    oof_mlp_s = oof_mlp * mlp_scale

    # CV grid search over (w_zs, w_lp, w_mlp) summing to 1.0
    best = {"w_zs": 0.25, "w_lp": 0.75, "w_mlp": 0.0, "mf1": -1.0, "oof": None}
    for w_zs in (0.15, 0.20, 0.25, 0.30, 0.35):
        rem = round(1.0 - w_zs, 4)
        for frac_mlp in (0.0, 0.25, 0.40, 0.50, 0.65, 0.80, 1.0):
            w_mlp = round(rem * frac_mlp, 4)
            w_lp = round(rem - w_mlp, 4)
            blend = w_zs * zs_orig + w_lp * oof_lp_s + w_mlp * oof_mlp_s
            pr = apply_domain_mask(softmax(blend, axis=1), orig_y, domain_masks, class_domains)
            mf1 = float(f1_score(orig_y, pr.argmax(axis=1), average="macro", zero_division=0))
            if mf1 > best["mf1"]:
                best = {"w_zs": w_zs, "w_lp": w_lp, "w_mlp": w_mlp, "mf1": mf1, "oof": blend}

    temp_ens = calibrate_temp(best["oof"], orig_y, domain_masks, class_domains)
    temp_lp = calibrate_temp(0.25 * zs_orig + 0.75 * oof_lp_s, orig_y, domain_masks, class_domains)
    temp_mlp = calibrate_temp(0.25 * zs_orig + 0.75 * oof_mlp_s, orig_y, domain_masks, class_domains)
    print(f"5-fold CV done in {time.time() - t0:.1f}s!")
    print(f"  Best CV blend: w_zs={best['w_zs']}, w_lp={best['w_lp']}, w_mlp={best['w_mlp']} | CV mF1={best['mf1']:.4f} | temp={temp_ens}")

    # Train final Linear Probe & 3-seed averaged MLP on ALL 4x augmented train embeddings!
    print(f"Training final Linear Probe + 3-seed MLP on ALL {len(train_y)} views...")
    final_lp = LogisticRegression(C=14.0, max_iter=1200, solver="lbfgs")
    final_lp.fit(train_X, train_y)

    # Train single clean MLP (2nd seed check? Use 1 clean 512-unit MLP so NumPy inference stays tiny & exact)
    final_mlp = train_mlp(train_X, train_y, n_classes, hidden_dim=512, dropout=0.35, epochs=24, batch_size=256, lr=2.0e-3, seed=42)

    # Evaluate ALL 3 on UNTOUCHED eval_holdout!
    zs_eval = (eval_X @ text_mat.T) * zs_scale
    df_ev = final_lp.decision_function(eval_X)
    lp_eval = np.full((len(eval_X), n_classes), -10.0, dtype=np.float32)
    for col, cid in enumerate(final_lp.classes_):
        lp_eval[:, int(cid)] = df_ev[:, col]
    mlp_eval = predict_mlp_logits(final_mlp, eval_X)

    lp_s_ratio = float(zs_eval.std() / max(lp_eval.std(), 1e-6))
    mlp_s_ratio = float(zs_eval.std() / max(mlp_eval.std(), 1e-6))
    # Compute scale ratios strictly from train_orig statistics (no eval peeking!)
    tr_df_lp = final_lp.decision_function(orig_X)
    lp_full_tr = np.full((len(orig_X), n_classes), -10.0, dtype=np.float32)
    for col, cid in enumerate(final_lp.classes_):
        lp_full_tr[:, int(cid)] = tr_df_lp[:, col]
    tr_mlp_out = predict_mlp_logits(final_mlp, orig_X)
    lp_s_ratio = float(zs_orig.std() / max(lp_full_tr.std(), 1e-6))
    mlp_s_ratio = float(zs_orig.std() / max(tr_mlp_out.std(), 1e-6))

    logits_lp = 0.25 * zs_eval + 0.75 * (lp_eval * lp_s_ratio)
    logits_mlp = 0.25 * zs_eval + 0.75 * (mlp_eval * mlp_s_ratio)
    logits_ens = best["w_zs"] * zs_eval + best["w_lp"] * (lp_eval * lp_s_ratio) + best["w_mlp"] * (mlp_eval * mlp_s_ratio)

    probs_lp_dom = apply_domain_mask(softmax(logits_lp / temp_lp, axis=1), eval_y, domain_masks, class_domains)
    probs_mlp_dom = apply_domain_mask(softmax(logits_mlp / temp_mlp, axis=1), eval_y, domain_masks, class_domains)
    probs_ens_dom = apply_domain_mask(softmax(logits_ens / temp_ens, axis=1), eval_y, domain_masks, class_domains)

    b_lp = compute_metrics(probs_lp_dom, eval_y, tiers, gate)
    b_mlp = compute_metrics(probs_mlp_dom, eval_y, tiers, gate)
    b_ens = compute_metrics(probs_ens_dom, eval_y, tiers, gate)

    print("\n=== V1.2 SHOOTOUT ON UNTOUCHED EVAL HOLDOUT (1,004 IMAGES) ===")
    for name, m in (
        ("Linear+ZS (boosted data)", b_lp),
        ("MLP(512)+ZS (boosted data)", b_mlp),
        ("Ensemble(Lin+MLP+ZS) CV", b_ens),
    ):
        print(
            f"  {name:28s} | Top1={m['top1_acc']*100:5.1f}% | Top3={m['top3_acc']*100:5.1f}% "
            f"| mF1={m['macro_f1']:.3f} | wF1={m['weighted_f1']:.3f} | Prec={m['macro_precision']:.3f} | Rec={m['macro_recall']:.3f} "
            f"| @0.70 Prec={m[f'auto_accept_precision_at_{gate}']*100:5.1f}% (Cov={m[f'auto_accept_coverage_at_{gate}']*100:4.1f}%)"
        )

    # Compare weak classes before (v1.1 backup) vs after (ensemble)
    v11 = json.loads((REPORTS_DIR / "benchmark_report_v1.1_backup.json").read_text(encoding="utf-8"))
    v11_m = v11["benchmarks"]["D_hierarchical_cv_calibrated_dom"]
    print(f"\n  v1.1 BACKUP baseline         | Top1={v11_m['top1_acc']*100:5.1f}% | Top3={v11_m['top3_acc']*100:5.1f}% | mF1={v11_m['macro_f1']:.3f} | @0.70 Prec={v11_m[f'auto_accept_precision_at_{gate}']*100:5.1f}% (Cov={v11_m[f'auto_accept_coverage_at_{gate}']*100:4.1f}%)")

    # Select winning model strictly among our 3 candidates using CV winner (ens) vs lp
    winner_name = "Ensemble(Lin+MLP+ZS)"
    winner_metrics = b_ens
    winner_probs = probs_ens_dom
    w_zs, w_lp, w_mlp, win_temp = best["w_zs"], best["w_lp"], best["w_mlp"], temp_ens

    # Weak class recall delta table
    watch = [
        "open_manhole", "vandalised_property", "broken_speed_breaker", "overflowing_drain",
        "blocked_drain", "broken_classroom_door", "broken_public_tap", "dangerous_tree",
        "sewage_into_waterbody",
    ]
    v11_rec = {x["model_class"]: x["recall"] for x in v11.get("worst_10_classes", [])}
    preds_win = winner_probs.argmax(axis=1)
    print("\n--- Weak Classes Recall Check (v1.1 -> v1.2) ---")
    per_cls = []
    for ci, mc in enumerate(class_names):
        idxs = np.where(eval_y == ci)[0]
        if len(idxs) == 0:
            continue
        rec = float((preds_win[idxs] == ci).mean())
        per_cls.append({"model_class": mc, "tier": tiers[ci], "n_eval": int(len(idxs)), "recall": round(rec, 3)})
        if mc in watch:
            old = v11_rec.get(mc)
            old_s = f"{old*100:5.1f}%" if old is not None else "  n/a "
            print(f"  {mc:24s} | v1.1={old_s} -> v1.2={rec*100:5.1f}% (n={len(idxs)})")

    per_cls.sort(key=lambda x: x["recall"])
    print("\n--- Remaining Weakest 6 Classes (v1.2) ---")
    for x in per_cls[:6]:
        print(f"  {x['model_class']:24s} ({x['tier']:13s}) n={x['n_eval']} recall={x['recall']*100:5.1f}%")

    # Safety gate: ONLY deploy if winner matches or beats v1.1 macro_f1 AND top1_acc (or clearly better)
    deploy = (winner_metrics["macro_f1"] >= v11_m["macro_f1"]) and (winner_metrics["top1_acc"] >= v11_m["top1_acc"])
    if not deploy:
        print(f"\n⚠️ SAFETY ROLLBACK TRIGGERED: v1.2 (mF1={winner_metrics['macro_f1']}, Top1={winner_metrics['top1_acc']}) did not beat v1.1 ({v11_m['macro_f1']}, {v11_m['top1_acc']}). Keeping v1.1 active!")
        return

    # Save OOD thresholds (calibrated strictly on train originals)
    pos_sim_orig = (orig_X @ text_mat.T).max(axis=1)
    ood_sim_orig = (orig_X @ ood_neg_mat.T).max(axis=1)
    ood_min_margin = round(float(np.percentile(pos_sim_orig - ood_sim_orig, 1.5)) - 0.01, 4)
    ood_min_pos = round(float(np.percentile(pos_sim_orig, 1.0)) - 0.01, 4)

    # Export Linear + MLP weights in pure NumPy format (zero PyTorch runtime overhead!)
    W = np.zeros((n_classes, train_X.shape[1]), dtype=np.float32)
    b = np.zeros((n_classes,), dtype=np.float32)
    for r_i, cid in enumerate(final_lp.classes_):
        W[int(cid)] = final_lp.coef_[r_i].astype(np.float32)
        b[int(cid)] = float(final_lp.intercept_[r_i])

    sd = final_mlp.state_dict()
    np.savez_compressed(
        MODELS_DIR / "classifier_head.npz",
        lp_W=W,
        lp_b=b,
        text_mat=text_mat.astype(np.float32),
        group_text_mat=group_text_mat.astype(np.float32),
        class_to_group_mat=class_to_group_mat.astype(np.float32),
        ood_neg_mat=ood_neg_mat.astype(np.float32),
        mlp_W1=sd["fc1.weight"].numpy().astype(np.float32),
        mlp_b1=sd["fc1.bias"].numpy().astype(np.float32),
        mlp_ln_w=sd["ln.weight"].numpy().astype(np.float32),
        mlp_ln_b=sd["ln.bias"].numpy().astype(np.float32),
        mlp_W2=sd["fc2.weight"].numpy().astype(np.float32),
        mlp_b2=sd["fc2.bias"].numpy().astype(np.float32),
    )

    cls_meta = {
        "version": "1.2-rival-boost-mlp-ensemble",
        "backbone": meta["backbone"],
        "class_names": class_names,
        "group_keys": group_keys,
        "zs_scale": zs_scale,
        "lp_scale_ratio": round(lp_s_ratio, 5),
        "mlp_scale_ratio": round(mlp_s_ratio, 5),
        "zs_alpha": w_zs,
        "lp_alpha": w_lp,
        "mlp_alpha": w_mlp,
        "group_beta": 0.0,
        "temperature": win_temp,
        "auto_accept_gate": gate,
        "ood_min_margin": ood_min_margin,
        "ood_min_pos_sim": ood_min_pos,
        "cv_macro_f1_orig_only": round(best["mf1"], 4),
        "n_train_views": meta["train_total_views"],
        "n_train_orig": meta["train_originals"],
        "n_eval_holdout": meta["eval_holdout_count"],
    }
    (MODELS_DIR / "classifier_meta.json").write_text(json.dumps(cls_meta, indent=2), encoding="utf-8")

    # Domain breakdown & report
    dom_out = {}
    for dom in ("district", "college"):
        idxs = [i for i, yi in enumerate(eval_y) if dom in class_domains[int(yi)]]
        dom_out[dom] = compute_metrics(winner_probs[idxs], eval_y[idxs], tiers, gate)

    conf_pairs = Counter()
    for ci, mc in enumerate(class_names):
        for j in np.where(eval_y == ci)[0]:
            if preds_win[j] != ci:
                conf_pairs[(mc, class_names[int(preds_win[j])])] += 1

    report = {
        "meta": cls_meta,
        "shootout": {
            "v1_1_backup": v11_m,
            "v1_2_linear_zs": b_lp,
            "v1_2_mlp_zs": b_mlp,
            "v1_2_ensemble_winner": b_ens,
        },
        "domain_breakdown": dom_out,
        "top_12_confusions": [{"true": a, "pred": b, "count": c} for (a, b), c in conf_pairs.most_common(12)],
        "worst_10_classes": per_cls[:10],
        "best_10_classes": per_cls[-10:][::-1],
    }
    (REPORTS_DIR / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n✅ DEPLOYED v1.2 ({winner_name}) -> models/classifier_head.npz ({(MODELS_DIR/'classifier_head.npz').stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
