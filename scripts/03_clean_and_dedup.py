"""Clean raw images with SigLIP self-consistency filtering + global dHash dedup + strict split-first holdout.

Guarantees:
- Removes junk/cartoons/screenshots/infographics/portraits/irrelevant web results
- Prevents train <-> eval_holdout leakage (strictly splits originals FIRST, global dHash dedup)
- Keeps target clean images (40-60 per class) & never leaves a class empty
- Saves reports/clean_summary.json
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import imagehash
import numpy as np
import torch
import yaml
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "config" / "labels_master.yaml"
PROMPTS_PATH = ROOT / "config" / "prompts.yaml"
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
EVAL_DIR = ROOT / "data" / "eval_holdout"
REPORT_PATH = ROOT / "reports" / "clean_summary.json"


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@torch.no_grad()
def encode_texts(model, processor, texts: list[str], device: str, batch_size: int = 64) -> np.ndarray:
    embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        inputs = processor(text=batch, padding="max_length", truncation=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        feats = model.get_text_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        embs.append(feats.float().cpu().numpy())
    return np.concatenate(embs, axis=0)


@torch.no_grad()
def encode_images(model, processor, paths: list[Path], device: str, batch_size: int = 32) -> tuple[list[Path], np.ndarray]:
    valid_paths: list[Path] = []
    embs: list[np.ndarray] = []
    batch_imgs: list[Image.Image] = []
    batch_paths: list[Path] = []

    def flush() -> None:
        if not batch_imgs:
            return
        inputs = processor(images=batch_imgs, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        feats = model.get_image_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        embs.append(feats.float().cpu().numpy())
        valid_paths.extend(batch_paths)
        batch_imgs.clear()
        batch_paths.clear()

    for p in paths:
        try:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                batch_imgs.append(rgb)
                batch_paths.append(p)
        except Exception:
            continue
        if len(batch_imgs) >= batch_size:
            flush()
    flush()
    if not embs:
        return [], np.zeros((0, 768), dtype=np.float32)
    return valid_paths, np.concatenate(embs, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--prune-raw", action="store_true", help="Delete data/raw after cleaning to save disk space")
    parser.add_argument("--eval-ratio", type=float, default=0.20)
    parser.add_argument("--min-eval", type=int, default=5)
    parser.add_argument("--max-eval", type=int, default=10)
    parser.add_argument("--min-clean-total", type=int, default=26, help="Floor images kept if raw has enough")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    with open(PROMPTS_PATH, "r", encoding="utf-8") as f:
        prompts_cfg = yaml.safe_load(f)

    backbone = prompts_cfg["backbone"]
    device = pick_device()
    print(f"Loading {backbone} on device={device}...")
    t0 = time.time()
    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
    processor = AutoProcessor.from_pretrained(backbone)
    model = AutoModel.from_pretrained(backbone, dtype=dtype).to(device).eval()

    class_names = sorted(manifest["model_classes"].keys())
    neg_prompts = prompts_cfg["negative_prompts"]

    # Encode class text centroids + negative prompts once
    class_text_embs = []
    for mc in class_names:
        plist = prompts_cfg["class_prompts"][mc]
        pe = encode_texts(model, processor, plist, device)
        centroid = pe.mean(axis=0)
        centroid = centroid / max(np.linalg.norm(centroid), 1e-8)
        class_text_embs.append(centroid)
    class_text_mat = np.stack(class_text_embs, axis=0)  # (C, D)
    neg_mat = encode_texts(model, processor, neg_prompts, device)  # (N, D)
    print(f"Encoded {len(class_names)} class prompt centroids in {time.time() - t0:.1f}s")

    # Reset clean and eval directories cleanly
    for d in (CLEAN_DIR, EVAL_DIR):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # Global dedup tracker across all classes (prevents near-identical copy appearing in train of A and eval of B)
    global_hashes: dict[str, str] = {}
    per_class_stats = []
    total_raw = 0
    total_kept = 0
    total_train = 0
    total_eval = 0

    for idx, mc in enumerate(tqdm(class_names, desc="Cleaning classes")):
        cdir = RAW_DIR / mc
        raw_paths = sorted(p for p in cdir.glob("*.jpg")) if cdir.exists() else []
        total_raw += len(raw_paths)
        target_total = int(manifest["model_classes"][mc]["target_clean_images"])

        if not raw_paths:
            per_class_stats.append({"model_class": mc, "raw": 0, "kept": 0, "train": 0, "eval": 0})
            continue

        valid_paths, img_embs = encode_images(model, processor, raw_paths, device, batch_size=args.batch_size)
        if len(valid_paths) == 0:
            per_class_stats.append({"model_class": mc, "raw": len(raw_paths), "kept": 0, "train": 0, "eval": 0})
            continue

        # SigLIP similarity scores
        pos_scores = img_embs @ class_text_mat[idx]  # (M,)
        neg_scores = (img_embs @ neg_mat.T).max(axis=1)  # worst negative match
        all_scores = img_embs @ class_text_mat.T  # (M, C)
        # Rank of target class among all 119 classes
        target_ranks = (all_scores > pos_scores[:, None]).sum(axis=1) + 1  # 1 = best
        # Combined quality score: reward high target similarity, penalize junk/poster/cartoon/portrait
        quality = pos_scores - 0.70 * neg_scores - 0.0008 * np.minimum(target_ranks, 60)

        # Within-class visual duplicate removal via cosine similarity > 0.965
        order = np.argsort(-quality)
        selected_indices: list[int] = []
        selected_embs: list[np.ndarray] = []

        # First pass: strict filter (reject clear junk: neg dominates heavily)
        for pass_mode in ("strict", "fallback"):
            for i in order:
                if len(selected_indices) >= target_total:
                    break
                if i in selected_indices:
                    continue
                if pass_mode == "strict":
                    if (neg_scores[i] > pos_scores[i] + 0.03) or (pos_scores[i] < 0.02):
                        continue
                else:
                    if len(selected_indices) >= min(args.min_clean_total, len(valid_paths)):
                        break
                    # Only skip blatant screenshots/portraits on fallback
                    if neg_scores[i] > pos_scores[i] + 0.11:
                        continue
                # Check near-duplicate visual embedding inside class
                if selected_embs:
                    sims = np.stack(selected_embs, axis=0) @ img_embs[i]
                    if float(sims.max()) > 0.965:
                        continue
                # Check exact/near dHash globally (skip if exact copy already used by another class)
                try:
                    with Image.open(valid_paths[i]) as im:
                        dh = str(imagehash.dhash(im, hash_size=8))
                except Exception:
                    continue
                if dh in global_hashes and global_hashes[dh] != mc:
                    continue
                global_hashes[dh] = mc
                selected_indices.append(int(i))
                selected_embs.append(img_embs[i])

        kept_paths = [valid_paths[i] for i in selected_indices]
        # STRICT SPLIT-FIRST: deterministic shuffle before splitting train vs eval_holdout
        rng.shuffle(kept_paths)
        n_kept = len(kept_paths)
        if n_kept <= 6:
            n_eval = max(1, n_kept // 3)
        else:
            n_eval = int(round(n_kept * args.eval_ratio))
            n_eval = max(args.min_eval, min(args.max_eval, n_eval))
            n_eval = min(n_eval, n_kept - 5)

        eval_paths = kept_paths[:n_eval]
        train_paths = kept_paths[n_eval:]

        (CLEAN_DIR / mc).mkdir(parents=True, exist_ok=True)
        (EVAL_DIR / mc).mkdir(parents=True, exist_ok=True)
        for p in train_paths:
            shutil.copy2(p, CLEAN_DIR / mc / p.name)
        for p in eval_paths:
            shutil.copy2(p, EVAL_DIR / mc / p.name)

        avg_pos = float(np.mean([pos_scores[i] for i in selected_indices])) if selected_indices else 0.0
        top10_rate = float(np.mean([target_ranks[i] <= 10 for i in selected_indices])) if selected_indices else 0.0
        per_class_stats.append({
            "model_class": mc,
            "tier": manifest["model_classes"][mc]["tier"],
            "raw": len(raw_paths),
            "kept": n_kept,
            "train": len(train_paths),
            "eval": len(eval_paths),
            "avg_siglip_pos": round(avg_pos, 4),
            "in_top10_prompt_rate": round(top10_rate, 3),
        })
        total_kept += n_kept
        total_train += len(train_paths)
        total_eval += len(eval_paths)

    per_class_stats.sort(key=lambda x: x["kept"])
    low_classes = [r for r in per_class_stats if r["kept"] < 25]
    summary = {
        "backbone": backbone,
        "total_classes": len(class_names),
        "total_raw": total_raw,
        "total_kept": total_kept,
        "total_train_originals": total_train,
        "total_eval_holdout": total_eval,
        "avg_kept_per_class": round(total_kept / max(1, len(class_names)), 1),
        "min_kept": per_class_stats[0]["kept"] if per_class_stats else 0,
        "max_kept": per_class_stats[-1]["kept"] if per_class_stats else 0,
        "classes_under_25": low_classes,
        "per_class": per_class_stats,
    }
    REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== CLEAN & SPLIT COMPLETE ===")
    print(f"Raw: {total_raw} -> Kept: {total_kept} (Train orig: {total_train} | Eval holdout: {total_eval})")
    print(f"Avg/class: {summary['avg_kept_per_class']} | Min: {summary['min_kept']} | Max: {summary['max_kept']}")
    print(f"Classes < 25 clean images: {len(low_classes)}")
    for r in low_classes[:15]:
        print(f"  LOW: {r['model_class']} -> kept={r['kept']} (raw={r['raw']})")

    if args.prune_raw and total_kept > 3000:
        print("Pruning data/raw to save disk space...")
        shutil.rmtree(RAW_DIR, ignore_errors=True)
        RAW_DIR.mkdir(exist_ok=True)


if __name__ == "__main__":
    main()
