"""Targeted boost for the 8 lowest-recall classes + sharper prompts + OOD negative centroids.

Guarantees ZERO leakage into data/eval_holdout/:
- Checks dHash & cosine similarity against ALL existing images in data/clean/<cls> AND data/eval_holdout/<cls>.
- Only adds verified new unique images to data/clean/<cls>/ (train split ONLY).
- Keeps data/eval_holdout/ 100% untouched for honest apples-to-apples before/after comparison!
- Updates config/prompts.yaml with sharper distinguishing prompts & OOD / no-issue prompts.
- Incrementally computes embeddings ONLY for newly added train images (plus refreshed text/OOD centroids)
  in ~20-40 seconds on Apple Silicon MPS!
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import random
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import imagehash
import numpy as np
import requests
import torch
import yaml
from ddgs import DDGS
from PIL import Image, ImageEnhance, ImageFilter, ImageFile, ImageOps
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

ImageFile.LOAD_TRUNCATED_IMAGES = True
warnings.filterwarnings("ignore")
logging.getLogger("primp").setLevel(logging.ERROR)
logging.getLogger("ddgs").setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "config" / "labels_master.yaml"
PROMPTS_PATH = ROOT / "config" / "prompts.yaml"
CLEAN_DIR = ROOT / "data" / "clean"
EVAL_DIR = ROOT / "data" / "eval_holdout"
EMB_DIR = ROOT / "data" / "embeddings"
REPORTS_DIR = ROOT / "reports"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
}
SKIP_DOMAINS = (
    "shutterstock.com", "gettyimages.com", "istockphoto.com",
    "alamy.com", "dreamstime.com", "123rf.com", "vecteezy.com",
    "depositphotos.com", "svg",
)

# Targeted sharper queries & distinguishing prompts for weak 8 classes + top confusion pairs
WEAK_BOOST_QUERIES = {
    "vandalised_property": [
        "damaged broken statue public monument India",
        "vandalized public property smashed bus shelter bench",
        "broken vandalized street wall statue defaced",
        "defaced broken public sculpture India",
    ],
    "broken_speed_breaker": [
        "damaged concrete speed bump asphalt road",
        "broken crumbling speed breaker hump road India",
        "cracked unmarked speed breaker street",
        "worn out broken road hump pavement",
    ],
    "blocked_drain": [
        "roadside storm drain choked plastic trash garbage",
        "clogged street gutter grate blocked debris India",
        "blocked rainwater drain full of leaves plastic",
        "choked concrete sidewalk drain cover",
    ],
    "open_manhole": [
        "open sewer manhole hole on asphalt road India",
        "uncovered circular manhole hazard street",
        "missing manhole lid open pit street",
        "broken collapsed manhole cover road",
    ],
    "broken_public_tap": [
        "broken rusty public handpump water tap India",
        "damaged community drinking water tap leaking",
        "broken iron faucet standpost street India",
        "disconnected broken roadside water tap pipe",
    ],
    "broken_tactile_paving": [
        "cracked broken yellow tactile paving tiles sidewalk",
        "damaged tactile warning strip pavement blind",
        "loose missing yellow braille sidewalk blocks",
        "broken tactile floor tiles station footpath",
    ],
    "damaged_divider": [
        "broken smashed concrete road median divider India",
        "cracked fallen highway concrete divider blocks",
        "damaged central road barrier median strip",
        "broken painted black yellow road divider",
    ],
    "damaged_village_road": [
        "muddy potholed unpaved village kuccha road India",
        "rural dirt road broken monsoon mud tracks India",
        "damaged gram panchayat village lane road",
        "broken rural countryside road gravel potholes",
    ],
}

SHARPENED_PROMPTS = {
    "vandalised_property": [
        "a photo of a vandalised broken public statue or monument",
        "a photo of smashed damaged public property like a defaced sculpture or bench",
        "civic damage showing intentional vandalism to public infrastructure",
        "broken vandalized municipal property with spray paint or smashed concrete",
    ],
    "broken_speed_breaker": [
        "a photo of a broken crumbling speed bump or speed breaker on an asphalt road",
        "a close up of a damaged unmarked road hump in India",
        "a cracked deteriorated concrete speed breaker across a street",
        "worn out uneven speed breaker hazard on road surface",
    ],
    "blocked_drain": [
        "a photo of a roadside storm drain or gutter clogged with plastic bottles and garbage",
        "a choked urban street drain grate blocked by trash and silt",
        "a concrete drainage channel jammed with waste and debris",
        "blocked municipal roadside drain preventing water flow",
    ],
    "open_manhole": [
        "a photo of an open uncovered circular manhole pit on an asphalt road",
        "a street hazard showing a missing manhole cover exposing a dark hole",
        "a broken cracked sewer manhole lid in the middle of the road",
        "dangerous open underground sewer shaft on street India",
    ],
    "broken_public_tap": [
        "a photo of a broken public street water tap or hand pump in India",
        "a damaged leaking community standpost faucet outdoors",
        "a rusted broken roadside drinking water tap with missing knob",
        "broken municipal handpump pipe on village or city street",
    ],
    "broken_tactile_paving": [
        "a photo of cracked broken yellow tactile paving tiles on a footpath",
        "damaged blind accessibility warning strip blocks on a sidewalk",
        "loose missing yellow tactile floor tiles at a public walkway",
        "broken raised dot tactile pavement blocks for visually impaired",
    ],
    "damaged_divider": [
        "a photo of a broken smashed concrete road divider median in the middle of a street",
        "damaged black and yellow painted highway median barrier blocks",
        "cracked knocked down concrete central divider separating traffic lanes",
        "broken road median curb on an Indian highway or city road",
    ],
    "damaged_village_road": [
        "a photo of a muddy unpaved damaged village kuccha dirt road in rural India",
        "a rural countryside road with mud ruts puddles and broken gravel",
        "poor condition village lane surrounded by farms or rural houses",
        "unpaved rural mud road after rain in an Indian village",
    ],
    # Disambiguating top confusion pairs
    "damaged_school_building": [
        "a photo of a dilapidated school building with classroom verandah and cracked roof",
        "damaged government primary school or anganwadi building in India",
        "crumbling school exterior wall with blackboard or painted educational murals",
    ],
    "damaged_panchayat_building": [
        "a photo of a damaged village gram panchayat office building in India",
        "dilapidated rural municipal office building with peeling paint and cracks",
        "small cracked rural government office premises with signboard",
    ],
    "broken_gate_wall": [
        "a photo of a broken rusted iron compound gate or collapsed entrance wall",
        "damaged metal campus boundary gate hanging off hinges",
        "broken concrete boundary wall attached to an entrance gate",
    ],
    "broken_railing": [
        "a photo of a broken bent metal staircase handrail or balcony railing",
        "missing rusted steel balustrade bars along indoor or outdoor stairs",
        "damaged safety handrail on a staircase or ramp",
    ],
    "choked_nullah": [
        "a photo of a wide open canal or nullah filled with floating plastic waste and black silt",
        "a heavily polluted large urban drainage canal choked with garbage in India",
        "wide open water channel overflowing with solid waste and weeds",
    ],
    "spoiled_food": [
        "a close up photo of moldy rotten stale cooked food or bread on a plate",
        "discoloured spoiled food with fungus inside a bowl or tray",
        "bad inedible stale meal showing visible decay or mold",
    ],
    "unhygienic_kitchen": [
        "a photo of a filthy greasy dirty commercial kitchen floor stove and stained walls",
        "messy unhygienic canteen cooking area with grime and clutter",
        "unsanitary restaurant kitchen interior needing cleaning",
    ],
}

# Dedicated OOD / No-Issue / Invalid photo prompts (checked before accepting a prediction)
OOD_NEGATIVE_PROMPTS = [
    "a clean normal undamaged empty asphalt road in good condition",
    "a clean well maintained empty classroom or office or hostel room",
    "a clean spotless bathroom toilet sink or kitchen",
    "a portrait selfie headshot photo of a smiling person or group of people",
    "a screenshot of a mobile phone app website code or document page",
    "a meme cartoon drawing logo illustration or poster graphic",
    "a plain blank solid color wall or completely dark black empty image",
    "a random everyday object like a coffee mug laptop pen book or food selfie",
]


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def fetch_urls(queries: list[str], target: int = 80) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for q in queries:
        if len(urls) >= target:
            break
        try:
            with DDGS() as d:
                res = list(d.images(q, max_results=35))
            for r in res:
                u = (r.get("image") or "").strip()
                if u and u.startswith(("http://", "https://")) and u not in seen:
                    low = u.lower()
                    if not any(b in low for b in SKIP_DOMAINS):
                        seen.add(u)
                        urls.append(u)
            time.sleep(0.55)
        except Exception:
            time.sleep(1.5)
    return urls


def dl_bytes(url: str) -> bytes | None:
    try:
        r = requests.get(url, headers=HEADERS, timeout=(4, 7), stream=True)
        if r.status_code != 200:
            return None
        ct = (r.headers.get("Content-Type") or "").lower()
        if "html" in ct or "svg" in ct or "gif" in ct:
            return None
        buf = io.BytesIO()
        total = 0
        for ch in r.iter_content(16384):
            total += len(ch)
            if total > 5_000_000:
                return None
            buf.write(ch)
        if total < 5000:
            return None
        buf.seek(0)
        with Image.open(buf) as im:
            im.load()
            if getattr(im, "n_frames", 1) > 1:
                return None
            if min(im.size) < 180 or max(im.size) / max(1, min(im.size)) > 2.8:
                return None
            im = im.convert("RGB")
            if max(im.size) > 512:
                im.thumbnail((512, 512), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            im.save(out, format="JPEG", quality=85, optimize=True)
            return out.getvalue()
    except Exception:
        return None


def make_aug(im: Image.Image, aug_profile: dict, rng: random.Random) -> list[Image.Image]:
    def mild_crop(img, lo, hi):
        w, h = img.size
        f = rng.uniform(lo, hi)
        cw, ch = max(32, int(w * f)), max(32, int(h * f))
        l = rng.randint(0, max(0, w - cw))
        t = rng.randint(0, max(0, h - ch))
        return img.crop((l, t, l + cw, t + ch)).resize((w, h), Image.Resampling.BILINEAR)

    v1 = ImageOps.mirror(im)
    if rng.random() < 0.85:
        v1 = mild_crop(v1, 0.82, 0.94)
    v2 = mild_crop(im.rotate(rng.uniform(-8, 8), resample=Image.Resampling.BILINEAR, fillcolor=(128, 128, 128)), 0.88, 0.94)
    if aug_profile.get("brightness_shift", True):
        v2 = ImageEnhance.Brightness(v2).enhance(rng.uniform(0.84, 1.18))
        v2 = ImageEnhance.Contrast(v2).enhance(rng.uniform(0.88, 1.16))
    if aug_profile.get("color_jitter", True):
        v2 = ImageEnhance.Color(v2).enhance(rng.uniform(0.86, 1.14))
    v3 = ImageOps.mirror(im) if rng.random() < 0.5 else im.copy()
    if rng.random() < 0.45:
        v3 = v3.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.0)))
    buf = io.BytesIO()
    v3.save(buf, format="JPEG", quality=rng.randint(52, 78))
    buf.seek(0)
    v3 = Image.open(buf).convert("RGB")
    return [v1, v2, v3]


@torch.no_grad()
def encode_texts(model, processor, texts: list[str], device: str) -> np.ndarray:
    inputs = processor(text=texts, padding="max_length", truncation=True, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    feats = model.get_text_features(**inputs)
    if not isinstance(feats, torch.Tensor):
        feats = feats.pooler_output
    feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return feats.float().cpu().numpy()


@torch.no_grad()
def encode_pils(model, processor, pils: list[Image.Image], device: str, batch_size: int = 48) -> np.ndarray:
    out = []
    for i in range(0, len(pils), batch_size):
        inputs = processor(images=pils[i : i + batch_size], return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        feats = model.get_image_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        out.append(feats.float().cpu().numpy())
    return np.concatenate(out, axis=0)


def main() -> None:
    rng = random.Random(2026)
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    with open(PROMPTS_PATH, "r", encoding="utf-8") as f:
        prompts_cfg = yaml.safe_load(f)

    # 1. Update prompts.yaml with sharpened prompts + OOD negative prompts
    for mc, plist in SHARPENED_PROMPTS.items():
        prompts_cfg["class_prompts"][mc] = plist
    prompts_cfg["ood_negative_prompts"] = OOD_NEGATIVE_PROMPTS
    with open(PROMPTS_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(prompts_cfg, f, sort_keys=False, allow_unicode=True)
    print(f"Updated prompts.yaml: {len(SHARPENED_PROMPTS)} sharpened classes + {len(OOD_NEGATIVE_PROMPTS)} OOD prompts")

    # 2. Load SigLIP on MPS
    device = pick_device()
    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
    backbone = prompts_cfg["backbone"]
    processor = AutoProcessor.from_pretrained(backbone)
    model = AutoModel.from_pretrained(backbone, dtype=dtype).to(device).eval()

    meta = json.loads((EMB_DIR / "meta.json").read_text(encoding="utf-8"))
    class_names: list[str] = meta["class_names"]
    c2i = {c: i for i, c in enumerate(class_names)}

    # Refresh class_text_mat & compute OOD negative matrix
    new_text_mat = []
    for mc in class_names:
        pe = encode_texts(model, processor, prompts_cfg["class_prompts"][mc], device)
        c = pe.mean(axis=0)
        new_text_mat.append(c / max(np.linalg.norm(c), 1e-8))
    new_text_mat = np.stack(new_text_mat, axis=0).astype(np.float32)
    ood_neg_mat = encode_texts(model, processor, OOD_NEGATIVE_PROMPTS, device).astype(np.float32)
    np.save(EMB_DIR / "class_text_mat.npy", new_text_mat)
    np.save(EMB_DIR / "ood_neg_mat.npy", ood_neg_mat)
    print("Saved refreshed class_text_mat.npy and ood_neg_mat.npy")

    # 3. Load existing train arrays to append new weak-class train views cleanly
    train_X = np.load(EMB_DIR / "train_X.npy")
    train_y = np.load(EMB_DIR / "train_y.npy")
    train_orig = np.load(EMB_DIR / "train_is_orig.npy")
    new_X_chunks, new_y_chunks, new_orig_chunks = [], [], []
    boost_stats = {}

    # 4. Fetch, verify against BOTH train & eval_holdout, filter via SigLIP, append to TRAIN ONLY
    for mc, queries in WEAK_BOOST_QUERIES.items():
        cid = c2i[mc]
        cdir = CLEAN_DIR / mc
        edir = EVAL_DIR / mc
        cdir.mkdir(parents=True, exist_ok=True)

        existing_hashes: list[imagehash.ImageHash] = []
        existing_train_pils: list[Image.Image] = []
        for p in list(cdir.glob("*.jpg")) + list(edir.glob("*.jpg")):
            try:
                with Image.open(p) as im:
                    existing_hashes.append(imagehash.dhash(im, hash_size=8))
                    if p.parent == cdir:
                        existing_train_pils.append(im.convert("RGB"))
            except Exception:
                continue

        # Also prevent visual near-dups against eval_holdout using existing eval embeddings!
        eval_mask = np.load(EMB_DIR / "eval_y.npy") == cid
        eval_cls_embs = np.load(EMB_DIR / "eval_X.npy")[eval_mask]

        urls = fetch_urls(queries, target=95)
        cand_bytes: list[bytes] = []
        cand_pils: list[Image.Image] = []
        with ThreadPoolExecutor(max_workers=10) as ex:
            for b in ex.map(dl_bytes, urls):
                if b is None:
                    continue
                try:
                    with Image.open(io.BytesIO(b)) as im:
                        rgb = im.convert("RGB")
                        dh = imagehash.dhash(rgb, hash_size=8)
                        if any(dh - h <= 6 for h in existing_hashes):
                            continue
                        existing_hashes.append(dh)
                        cand_bytes.append(b)
                        cand_pils.append(rgb)
                except Exception:
                    continue
                if len(cand_pils) >= 65:
                    break

        if not cand_pils:
            boost_stats[mc] = {"added_orig": 0, "candidates": 0}
            continue

        cembs = encode_pils(model, processor, cand_pils, device)
        pos_s = cembs @ new_text_mat[cid]
        ood_s = (cembs @ ood_neg_mat.T).max(axis=1)
        eval_max_sim = (cembs @ eval_cls_embs.T).max(axis=1) if len(eval_cls_embs) else np.zeros(len(cembs))
        quality = pos_s - 0.65 * ood_s
        order = np.argsort(-quality)

        added_pils: list[Image.Image] = []
        added_orig_embs: list[np.ndarray] = []
        for i in order:
            if len(added_pils) >= 28:
                break
            if pos_s[i] < 0.04 or ood_s[i] > pos_s[i] + 0.02:
                continue
            # Strict anti-leakage guard: reject any web image too visually close to eval_holdout!
            if eval_max_sim[i] > 0.90:
                continue
            if added_orig_embs and float((np.stack(added_orig_embs) @ cembs[i]).max()) > 0.955:
                continue
            name = f"boost_{hashlib.md5(cand_bytes[i]).hexdigest()[:12]}.jpg"
            (cdir / name).write_bytes(cand_bytes[i])
            added_pils.append(cand_pils[i])
            added_orig_embs.append(cembs[i])

        # Build 4x train views (1 orig + 3 aug) ONLY for newly added train images
        if added_pils:
            aug_profile = manifest["model_classes"][mc]["aug_profile"]
            all_aug_pils = []
            for rgb in added_pils:
                all_aug_pils.extend(make_aug(rgb, aug_profile, rng))
            aug_embs = encode_pils(model, processor, all_aug_pils, device)
            orig_arr = np.stack(added_orig_embs, axis=0).astype(np.float32)
            new_X_chunks.extend([orig_arr, aug_embs.astype(np.float32)])
            new_y_chunks.extend([
                np.full(len(orig_arr), cid, dtype=np.int32),
                np.full(len(aug_embs), cid, dtype=np.int32),
            ])
            new_orig_chunks.extend([
                np.ones(len(orig_arr), dtype=np.uint8),
                np.zeros(len(aug_embs), dtype=np.uint8),
            ])

        boost_stats[mc] = {
            "candidates": len(cand_pils),
            "added_orig_to_train": len(added_pils),
            "added_views_4x": len(added_pils) * 4,
            "total_train_orig_now": len(list(cdir.glob("*.jpg"))),
        }
        print(f"  BOOST {mc:24s}: +{len(added_pils):2d} clean orig (+{len(added_pils)*4:3d} views) | train orig now={boost_stats[mc]['total_train_orig_now']}")

    if new_X_chunks:
        train_X = np.concatenate([train_X] + new_X_chunks, axis=0).astype(np.float32)
        train_y = np.concatenate([train_y] + new_y_chunks, axis=0).astype(np.int32)
        train_orig = np.concatenate([train_orig] + new_orig_chunks, axis=0).astype(np.uint8)
        np.save(EMB_DIR / "train_X.npy", train_X)
        np.save(EMB_DIR / "train_y.npy", train_y)
        np.save(EMB_DIR / "train_is_orig.npy", train_orig)
        meta["train_total_views"] = int(len(train_y))
        meta["train_originals"] = int(train_orig.sum())
        (EMB_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    (REPORTS_DIR / "weak_boost_summary.json").write_text(json.dumps(boost_stats, indent=2), encoding="utf-8")
    total_added = sum(v.get("added_orig_to_train", 0) for v in boost_stats.values())
    print(f"\nDONE! Added {total_added} strictly non-leaking clean images (+{total_added*4} train views) across {len(WEAK_BOOST_QUERIES)} weak classes.")
    print(f"Train total views now: {meta['train_total_views']} ({meta['train_originals']} orig) | Eval holdout UNTOUCHED: {meta['eval_holdout_count']}")


if __name__ == "__main__":
    main()
