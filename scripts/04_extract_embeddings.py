"""Extract cached SigLIP-base-patch16-224 embeddings with 4x domain-safe TRAIN-ONLY augmentation.

Rules enforced:
- data/clean/ -> TRAIN ONLY -> 1 original + 3 realistic domain-safe augmented views = 4x views per image
- data/eval_holdout/ -> UNTOUCHED originals only (1 view, zero augmentation leakage)
- Class-aware augmentation guards:
    * NEVER vertical flip (gravity matters)
    * NO aggressive color jitter on color-sensitive labels (dirty_tap_water, spoiled_food, mould, algae...)
    * NO strong brightness shift on daylight-sensitive labels (light_off_night, streetlight_on_daytime...)
- Saves compact .npy / .json arrays in data/embeddings/ (no 20k augmented JPEGs bloating disk!)
"""

from __future__ import annotations

import argparse
import io
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "config" / "labels_master.yaml"
PROMPTS_PATH = ROOT / "config" / "prompts.yaml"
CLEAN_DIR = ROOT / "data" / "clean"
EVAL_DIR = ROOT / "data" / "eval_holdout"
EMB_DIR = ROOT / "data" / "embeddings"


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def mild_crop_zoom(im: Image.Image, rng: random.Random, min_frac: float = 0.80, max_frac: float = 0.94) -> Image.Image:
    w, h = im.size
    frac = rng.uniform(min_frac, max_frac)
    cw, ch = max(32, int(w * frac)), max(32, int(h * frac))
    left = rng.randint(0, max(0, w - cw))
    top = rng.randint(0, max(0, h - ch))
    return im.crop((left, top, left + cw, top + ch)).resize((w, h), Image.Resampling.BILINEAR)


def jpeg_roundtrip(im: Image.Image, rng: random.Random) -> Image.Image:
    q = rng.randint(52, 78)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def make_augmented_views(im: Image.Image, aug_profile: dict, rng: random.Random, n_aug: int = 3) -> list[Image.Image]:
    """Generate n_aug realistic phone-camera augmented views respecting class safety guards."""
    views: list[Image.Image] = []

    # View 1: Horizontal flip + mild crop (angle / distance variation)
    v1 = ImageOps.mirror(im) if aug_profile.get("horizontal_flip", True) else im.copy()
    if aug_profile.get("mild_crop", True) and rng.random() < 0.85:
        v1 = mild_crop_zoom(v1, rng, 0.82, 0.94)
    views.append(v1)

    # View 2: Mild rotation (±8 deg) + safe brightness/contrast simulation
    v2 = im.copy()
    if aug_profile.get("mild_rotation", True):
        angle = rng.uniform(-8.0, 8.0)
        v2 = v2.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(128, 128, 128))
        v2 = mild_crop_zoom(v2, rng, 0.88, 0.94)  # trim tiny corners
    if aug_profile.get("brightness_shift", True):
        v2 = ImageEnhance.Brightness(v2).enhance(rng.uniform(0.84, 1.18))
        v2 = ImageEnhance.Contrast(v2).enhance(rng.uniform(0.88, 1.16))
    if aug_profile.get("color_jitter", True):
        v2 = ImageEnhance.Color(v2).enhance(rng.uniform(0.86, 1.14))
    views.append(v2)

    # View 3: Mobile phone artifact view (mild blur/sharpness + JPEG compression + flip/crop)
    v3 = ImageOps.mirror(im) if (aug_profile.get("horizontal_flip", True) and rng.random() < 0.5) else im.copy()
    if aug_profile.get("jpeg_noise", True):
        if rng.random() < 0.45:
            v3 = v3.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.0)))
        else:
            v3 = ImageEnhance.Sharpness(v3).enhance(rng.uniform(0.75, 1.35))
        v3 = jpeg_roundtrip(v3, rng)
    if aug_profile.get("mild_crop", True) and rng.random() < 0.7:
        v3 = mild_crop_zoom(v3, rng, 0.80, 0.93)
    views.append(v3)

    return views[:n_aug]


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
def encode_pil_list(model, processor, images: list[Image.Image], device: str, batch_size: int = 48) -> np.ndarray:
    if not images:
        return np.zeros((0, 768), dtype=np.float32)
    embs = []
    for i in range(0, len(images), batch_size):
        batch = images[i : i + batch_size]
        inputs = processor(images=batch, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        feats = model.get_image_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        embs.append(feats.float().cpu().numpy())
    return np.concatenate(embs, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-aug", type=int, default=3, help="Augmented views per train image (total = 1 + n_aug)")
    parser.add_argument("--batch-size", type=int, default=48)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    EMB_DIR.mkdir(parents=True, exist_ok=True)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    with open(PROMPTS_PATH, "r", encoding="utf-8") as f:
        prompts_cfg = yaml.safe_load(f)

    backbone = prompts_cfg["backbone"]
    device = pick_device()
    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
    print(f"Loading {backbone} on {device} (dtype={dtype})...")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(backbone)
    model = AutoModel.from_pretrained(backbone, dtype=dtype).to(device).eval()

    class_names = sorted(manifest["model_classes"].keys())
    c2i = {c: i for i, c in enumerate(class_names)}

    # 1. Text prompt centroids (classes + groups)
    class_text_mat = []
    for mc in class_names:
        pe = encode_texts(model, processor, prompts_cfg["class_prompts"][mc], device)
        c = pe.mean(axis=0)
        class_text_mat.append(c / max(np.linalg.norm(c), 1e-8))
    class_text_mat = np.stack(class_text_mat, axis=0).astype(np.float32)

    group_keys = sorted(prompts_cfg["group_prompts"].keys())
    group_text_mat = []
    for gk in group_keys:
        pe = encode_texts(model, processor, prompts_cfg["group_prompts"][gk], device)
        c = pe.mean(axis=0)
        group_text_mat.append(c / max(np.linalg.norm(c), 1e-8))
    group_text_mat = np.stack(group_text_mat, axis=0).astype(np.float32)

    # Save logit_scale & logit_bias from SigLIP if present (for calibrated similarity)
    logit_scale = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 10.0
    logit_bias = float(model.logit_bias.item()) if hasattr(model, "logit_bias") else 0.0

    # 2. Extract TRAIN embeddings (1 original + n_aug domain-safe augmented views)
    train_embs_list, train_y_list, train_is_orig = [], [], []
    eval_embs_list, eval_y_list, eval_paths_rel = [], [], []

    for mc in tqdm(class_names, desc=f"Extracting embeddings (1+{args.n_aug}x train aug)"):
        info = manifest["model_classes"][mc]
        aug_profile = info["aug_profile"]
        cid = c2i[mc]

        # Train split
        tdir = CLEAN_DIR / mc
        tpaths = sorted(tdir.glob("*.jpg")) if tdir.exists() else []
        pil_batch: list[Image.Image] = []
        orig_flags: list[int] = []
        for p in tpaths:
            try:
                with Image.open(p) as im:
                    rgb = im.convert("RGB")
                pil_batch.append(rgb)
                orig_flags.append(1)
                if args.n_aug > 0:
                    aug_views = make_augmented_views(rgb, aug_profile, rng, n_aug=args.n_aug)
                    pil_batch.extend(aug_views)
                    orig_flags.extend([0] * len(aug_views))
            except Exception:
                continue
        if pil_batch:
            emb = encode_pil_list(model, processor, pil_batch, device, batch_size=args.batch_size)
            train_embs_list.append(emb)
            train_y_list.extend([cid] * len(emb))
            train_is_orig.extend(orig_flags)

        # Eval holdout split (strictly UNTOUCHED originals only)
        edir = EVAL_DIR / mc
        epaths = sorted(edir.glob("*.jpg")) if edir.exists() else []
        epils: list[Image.Image] = []
        valid_epaths: list[str] = []
        for p in epaths:
            try:
                with Image.open(p) as im:
                    epils.append(im.convert("RGB"))
                valid_epaths.append(f"{mc}/{p.name}")
            except Exception:
                continue
        if epils:
            eemb = encode_pil_list(model, processor, epils, device, batch_size=args.batch_size)
            eval_embs_list.append(eemb)
            eval_y_list.extend([cid] * len(eemb))
            eval_paths_rel.extend(valid_epaths)

    train_X = np.concatenate(train_embs_list, axis=0).astype(np.float32)
    train_y = np.asarray(train_y_list, dtype=np.int32)
    train_orig = np.asarray(train_is_orig, dtype=np.uint8)
    eval_X = np.concatenate(eval_embs_list, axis=0).astype(np.float32)
    eval_y = np.asarray(eval_y_list, dtype=np.int32)

    np.save(EMB_DIR / "train_X.npy", train_X)
    np.save(EMB_DIR / "train_y.npy", train_y)
    np.save(EMB_DIR / "train_is_orig.npy", train_orig)
    np.save(EMB_DIR / "eval_X.npy", eval_X)
    np.save(EMB_DIR / "eval_y.npy", eval_y)
    np.save(EMB_DIR / "class_text_mat.npy", class_text_mat)
    np.save(EMB_DIR / "group_text_mat.npy", group_text_mat)

    meta = {
        "backbone": backbone,
        "device": device,
        "class_names": class_names,
        "group_keys": group_keys,
        "logit_scale": logit_scale,
        "logit_bias": logit_bias,
        "n_aug_per_train_image": args.n_aug,
        "train_total_views": int(len(train_y)),
        "train_originals": int(train_orig.sum()),
        "eval_holdout_count": int(len(eval_y)),
        "eval_paths": eval_paths_rel,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (EMB_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== EMBEDDING EXTRACTION COMPLETE ===")
    print(f"Elapsed: {meta['elapsed_seconds']}s | Device: {device}")
    print(f"Train views: {meta['train_total_views']} ({meta['train_originals']} orig + {meta['train_total_views'] - meta['train_originals']} aug)")
    print(f"Eval holdout (untouched): {meta['eval_holdout_count']}")
    print(f"Disk saved in data/embeddings/: {sum(p.stat().st_size for p in EMB_DIR.iterdir())/1e6:.1f} MB")


if __name__ == "__main__":
    main()
