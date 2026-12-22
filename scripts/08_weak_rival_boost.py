"""Rival-filtered targeted boost for remaining weak classes (ZERO leakage into eval_holdout/).

Key improvement over v1.1 boost:
- Every candidate image must beat its closest CONFUSION RIVAL classes in SigLIP similarity space
  (e.g. open_manhole must beat overflowing_drain, blocked_drain, pothole).
- Refreshes class_text_mat.npy with sharpened disambiguating prompts.
- Keeps data/eval_holdout/ 100% untouched (both dHash and cosine <= 0.90 guard).
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import random
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
import requests
import torch
import yaml
from ddgs import DDGS
from PIL import Image, ImageEnhance, ImageFilter, ImageFile, ImageOps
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

# Target class -> (queries, rival_classes, extra_clean_cap)
RIVAL_BOOST_CFG = {
    "open_manhole": (
        [
            "open uncovered sewer manhole pit round hole street India",
            "missing manhole lid dark hole asphalt road hazard",
            "uncovered concrete manhole chamber street empty dry",
            "open manhole cover removed street pavement",
        ],
        ["overflowing_drain", "blocked_drain", "pothole", "waterlogging"],
        24,
    ),
    "vandalised_property": (
        [
            "defaced broken public statue monument vandalism India",
            "smashed broken public park bench graffiti vandalism",
            "vandalized bus shelter shattered glass public property",
            "spray paint vandalized public wall sculpture damaged",
        ],
        ["illegal_posters", "damaged_park_equipment", "collapsed_wall"],
        22,
    ),
    "broken_speed_breaker": (
        [
            "cracked broken asphalt speed bump road hump close up",
            "damaged concrete speed breaker yellow black paint road",
            "worn out crumbling speed bump street no cars",
            "broken speed hump road surface India",
        ],
        ["illegal_parking", "pothole", "road_crack", "damaged_footpath"],
        22,
    ),
    "overflowing_drain": (
        [
            "sewage water actively overflowing gushing out manhole road street India",
            "dirty black drain water flooding spilling onto asphalt street",
            "overflowing open sewer drain liquid flooding lane",
            "wastewater overflowing gutter onto city road",
        ],
        ["blocked_drain", "open_manhole", "waterlogging"],
        22,
    ),
    "blocked_drain": (
        [
            "dry storm drain grate clogged solid plastic bottles garbage",
            "roadside gutter choked with trash silt leaves solid waste",
            "clogged street drain grill full of plastic wrappers",
            "blocked concrete drainage channel stuffed with litter",
        ],
        ["overflowing_drain", "choked_nullah", "open_manhole"],
        20,
    ),
    "broken_classroom_door": (
        [
            "broken wooden classroom door damaged hinge lock panel school",
            "cracked smashed wooden room door frame college",
            "damaged school classroom door latch broken wood",
            "broken door handle wooden door interior classroom",
        ],
        ["broken_stall_door", "broken_window", "broken_furniture"],
        20,
    ),
    "broken_public_tap": (
        [
            "broken rusty roadside public handpump standpost tap India",
            "damaged municipal drinking water tap faucet broken knob",
            "broken street community water tap pipe outdoors India",
            "rusted broken iron hand pump village street",
        ],
        ["illegal_water_connection", "dry_tap", "broken_tap_flush"],
        20,
    ),
    "dangerous_tree": (
        [
            "dead dry leaning tree tilted over house road risk falling",
            "hollow rotting dangerous tree trunk leaning dangerously",
            "precariously leaning large tree threatening building wire",
            "dead leafless tree ready to fall street",
        ],
        ["fallen_tree", "overgrown_vegetation", "wires_touching_trees"],
        20,
    ),
    "sewage_into_waterbody": (
        [
            "drain pipe discharging black sewage wastewater directly into river lake",
            "dirty sewer outlet pouring effluent into pond waterbody India",
            "raw sewage stream flowing into clean river bank",
            "wastewater outflow pipe polluting lake water",
        ],
        ["polluted_waterbody", "choked_nullah", "industrial_pollution"],
        20,
    ),
}

UPDATED_PROMPTS = {
    "open_manhole": [
        "a photo of an open uncovered round manhole hole exposing a dark pit on a road",
        "a missing manhole cover leaving a dangerous open circular shaft in the street",
        "an open underground sewer chamber with cover removed, not overflowing water",
    ],
    "overflowing_drain": [
        "a photo of dirty sewage water actively spilling and overflowing out of a drain onto the street",
        "liquid wastewater gushing and flooding out from an overflowing sewer onto an asphalt road",
        "active sewage overflow spreading foul water across a lane in India",
    ],
    "blocked_drain": [
        "a photo of a storm drain or gutter grate physically choked and stuffed with plastic bottles and solid trash",
        "solid litter leaves and silt clogging a roadside drainage grate blocking water flow",
        "a blocked concrete street gutter jammed full of garbage bags and debris",
    ],
    "vandalised_property": [
        "a photo of intentionally vandalised smashed public property such as a broken statue monument or defaced bench",
        "damaged public infrastructure with smashed fixtures or defaced civic statue",
        "vandalism on a public bus shelter statue or municipal sign",
    ],
    "broken_speed_breaker": [
        "a close up photo of a broken crumbling painted speed bump or speed breaker hump across an asphalt road",
        "a damaged worn out concrete road hump with cracked yellow and black stripes",
        "a deteriorated broken speed breaker in the middle of an Indian street",
    ],
    "broken_classroom_door": [
        "a photo of a broken wooden classroom door with damaged hinge panel or broken lock",
        "a cracked or detached wooden room door inside a school or college building",
        "damaged classroom door frame or splintered door wood",
    ],
    "broken_public_tap": [
        "a photo of a broken outdoor public drinking water tap or rusted iron hand pump on an Indian street",
        "a damaged municipal standpost faucet with broken handle or disconnected nozzle",
        "a broken community water tap outdoors",
    ],
    "dangerous_tree": [
        "a photo of a standing dead dry or heavily leaning tree at risk of falling onto a road or building",
        "a tilted hollow rotting tree trunk still standing upright but dangerously leaning",
        "hazardous leaning tree threatening houses power lines or cars",
    ],
    "sewage_into_waterbody": [
        "a photo of a concrete drain pipe pouring dark sewage wastewater directly into a river or lake",
        "raw wastewater outlet actively discharging foul liquid into a pond or river",
        "sewage stream entering a waterbody from a pipe outfall in India",
    ],
}


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def fetch_urls(queries: list[str], target: int = 85) -> list[str]:
    urls, seen = [], set()
    for q in queries:
        if len(urls) >= target:
            break
        try:
            with DDGS() as d:
                res = list(d.images(q, max_results=32))
            for r in res:
                u = (r.get("image") or "").strip()
                if u and u.startswith(("http://", "https://")) and u not in seen:
                    if not any(b in u.lower() for b in SKIP_DOMAINS):
                        seen.add(u)
                        urls.append(u)
            time.sleep(0.5)
        except Exception:
            time.sleep(1.2)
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
    rng = random.Random(2027)
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    with open(PROMPTS_PATH, "r", encoding="utf-8") as f:
        prompts_cfg = yaml.safe_load(f)

    for mc, plist in UPDATED_PROMPTS.items():
        prompts_cfg["class_prompts"][mc] = plist
    with open(PROMPTS_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(prompts_cfg, f, sort_keys=False, allow_unicode=True)

    meta = json.loads((EMB_DIR / "meta.json").read_text(encoding="utf-8"))
    class_names: list[str] = meta["class_names"]
    c2i = {c: i for i, c in enumerate(class_names)}

    device = pick_device()
    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
    processor = AutoProcessor.from_pretrained(prompts_cfg["backbone"])
    model = AutoModel.from_pretrained(prompts_cfg["backbone"], dtype=dtype).to(device).eval()

    # Refresh class_text_mat
    new_text_mat = []
    for mc in class_names:
        pe = encode_texts(model, processor, prompts_cfg["class_prompts"][mc], device)
        c = pe.mean(axis=0)
        new_text_mat.append(c / max(np.linalg.norm(c), 1e-8))
    new_text_mat = np.stack(new_text_mat, axis=0).astype(np.float32)
    ood_neg_mat = np.load(EMB_DIR / "ood_neg_mat.npy")
    np.save(EMB_DIR / "class_text_mat.npy", new_text_mat)

    train_X = np.load(EMB_DIR / "train_X.npy")
    train_y = np.load(EMB_DIR / "train_y.npy")
    train_orig = np.load(EMB_DIR / "train_is_orig.npy")
    eval_X = np.load(EMB_DIR / "eval_X.npy")
    eval_y = np.load(EMB_DIR / "eval_y.npy")

    new_X_chunks, new_y_chunks, new_orig_chunks = [], [], []
    stats = {}

    for mc, (queries, rivals, cap) in RIVAL_BOOST_CFG.items():
        cid = c2i[mc]
        rival_ids = [c2i[r] for r in rivals if r in c2i]
        cdir = CLEAN_DIR / mc
        edir = EVAL_DIR / mc
        existing_hashes = []
        for p in list(cdir.glob("*.jpg")) + list(edir.glob("*.jpg")):
            try:
                with Image.open(p) as im:
                    existing_hashes.append(imagehash.dhash(im, hash_size=8))
            except Exception:
                continue

        eval_cls_embs = eval_X[eval_y == cid]
        urls = fetch_urls(queries, target=90)
        cand_bytes, cand_pils = [], []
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
                if len(cand_pils) >= 60:
                    break

        if not cand_pils:
            stats[mc] = {"added": 0, "candidates": 0}
            continue

        cembs = encode_pils(model, processor, cand_pils, device)
        pos_s = cembs @ new_text_mat[cid]
        rival_s = (cembs @ new_text_mat[rival_ids].T).max(axis=1)
        ood_s = (cembs @ ood_neg_mat.T).max(axis=1)
        eval_sim = (cembs @ eval_cls_embs.T).max(axis=1) if len(eval_cls_embs) else np.zeros(len(cembs))
        # Reward images that clearly BEAT their closest rival class!
        score = (pos_s - rival_s) + 0.5 * pos_s - 0.4 * ood_s
        order = np.argsort(-score)

        added_pils, added_embs = [], []
        # Strict rival pass first, gentle fallback if fewer than 10 passed
        for mode in ("strict_rival", "soft_rival"):
            for i in order:
                if len(added_pils) >= cap:
                    break
                if i in [x for x in []]:
                    pass
                if eval_sim[i] > 0.90 or pos_s[i] < 0.04 or ood_s[i] > pos_s[i] + 0.01:
                    continue
                if mode == "strict_rival" and pos_s[i] < rival_s[i] - 0.002:
                    continue
                if mode == "soft_rival":
                    if len(added_pils) >= 12:
                        break
                    if pos_s[i] < rival_s[i] - 0.025:
                        continue
                if added_embs and float((np.stack(added_embs) @ cembs[i]).max()) > 0.95:
                    continue
                name = f"rboost_{hashlib.md5(cand_bytes[i]).hexdigest()[:12]}.jpg"
                if (cdir / name).exists():
                    continue
                (cdir / name).write_bytes(cand_bytes[i])
                added_pils.append(cand_pils[i])
                added_embs.append(cembs[i])

        if added_pils:
            aug_profile = manifest["model_classes"][mc]["aug_profile"]
            aug_pils = []
            for rgb in added_pils:
                aug_pils.extend(make_aug(rgb, aug_profile, rng))
            aug_embs = encode_pils(model, processor, aug_pils, device)
            orig_arr = np.stack(added_embs, axis=0).astype(np.float32)
            new_X_chunks.extend([orig_arr, aug_embs.astype(np.float32)])
            new_y_chunks.extend([np.full(len(orig_arr), cid, np.int32), np.full(len(aug_embs), cid, np.int32)])
            new_orig_chunks.extend([np.ones(len(orig_arr), np.uint8), np.zeros(len(aug_embs), np.uint8)])

        stats[mc] = {
            "candidates": len(cand_pils),
            "added_orig": len(added_pils),
            "total_train_orig": len(list(cdir.glob("*.jpg"))),
        }
        print(f"  RIVAL-BOOST {mc:24s}: +{len(added_pils):2d} clean orig | total train orig={stats[mc]['total_train_orig']}")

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

    (REPORTS_DIR / "rival_boost_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    tot = sum(v["added_orig"] for v in stats.values())
    print(f"\nDONE! Added {tot} rival-filtered clean images (+{tot*4} views). Train total={meta['train_total_views']} ({meta['train_originals']} orig).")


if __name__ == "__main__":
    main()
