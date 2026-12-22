"""Fetch clean, deduplicated, resized (<=512px JPEG) images for all 119 Nyaya Setu model classes.

Uses DDGS multi-query image search (real Indian civic/campus photos) with polite rate limiting,
in-memory PIL validation, per-class dHash deduplication, and Bing (icrawler) fallback for any
class that falls short. Resumable: re-running only tops up under-filled classes.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import random
import re
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import imagehash
import requests
import yaml
from ddgs import DDGS
from PIL import Image, ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True
warnings.filterwarnings("ignore")
logging.getLogger("primp").setLevel(logging.ERROR)
logging.getLogger("ddgs").setLevel(logging.ERROR)
logging.getLogger("icrawler").setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "config" / "labels_master.yaml"
RAW_DIR = ROOT / "data" / "raw"
REPORT_PATH = ROOT / "reports" / "fetch_summary.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
}

SKIP_DOMAIN_SUBSTR = (
    "shutterstock.com",
    "gettyimages.com",
    "istockphoto.com",
    "alamy.com",
    "dreamstime.com",
    "123rf.com",
    "vecteezy.com",
    "depositphotos.com",
    "pinterest.com/pin",
    "svg",
)

search_lock = threading.Lock()
last_search_ts = 0.0


def rate_limited_ddgs(query: str, max_results: int) -> list[str]:
    """Thread-safe polite DDGS image query with retries."""
    global last_search_ts
    for attempt in range(3):
        with search_lock:
            wait = 0.45 + random.uniform(0.05, 0.35) - (time.time() - last_search_ts)
            if wait > 0:
                time.sleep(wait)
            last_search_ts = time.time()
        try:
            with DDGS() as ddgs:
                results = list(ddgs.images(query, max_results=max_results))
            urls = []
            for r in results:
                u = (r.get("image") or "").strip()
                if not u or not u.startswith(("http://", "https://")):
                    continue
                low = u.lower()
                if any(bad in low for bad in SKIP_DOMAIN_SUBSTR) or low.endswith(".svg"):
                    continue
                urls.append(u)
            return urls
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return []


def download_and_validate(url: str, max_side: int = 512, min_side: int = 160) -> tuple[bytes, str] | None:
    """Download image bytes, validate dimensions/aspect/content, resize <=512px JPEG, return (bytes, dhash)."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=(4, 7), stream=True, allow_redirects=True)
        if resp.status_code != 200:
            return None
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/html" in ctype or "svg" in ctype or "gif" in ctype:
            return None
        buf = io.BytesIO()
        total = 0
        for chunk in resp.iter_content(chunk_size=16384):
            total += len(chunk)
            if total > 5_000_000:  # skip >5MB images to save bandwidth/time
                return None
            buf.write(chunk)
        if total < 4000:
            return None
        buf.seek(0)
        with Image.open(buf) as im:
            im.load()
            if getattr(im, "n_frames", 1) > 1:
                return None
            w, h = im.size
            if min(w, h) < min_side:
                return None
            ratio = max(w, h) / max(1, min(w, h))
            if ratio > 3.0:
                return None
            if im.mode not in ("RGB", "L"):
                im = im.convert("RGB")
            elif im.mode == "L":
                im = im.convert("RGB")
            if max(w, h) > max_side:
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            dh = str(imagehash.dhash(im, hash_size=8))
            out = io.BytesIO()
            im.save(out, format="JPEG", quality=85, optimize=True)
            return out.getvalue(), dh
    except Exception:
        return None


def existing_hashes(folder: Path) -> tuple[int, list[imagehash.ImageHash]]:
    hashes: list[imagehash.ImageHash] = []
    files = sorted(folder.glob("*.jpg"))
    for p in files:
        try:
            with Image.open(p) as im:
                hashes.append(imagehash.dhash(im, hash_size=8))
        except Exception:
            p.unlink(missing_ok=True)
    return len(list(folder.glob("*.jpg"))), hashes


def is_dup(dh_str: str, seen: list[imagehash.ImageHash], max_dist: int = 5) -> bool:
    dh = imagehash.hex_to_hash(dh_str)
    for h in seen:
        if dh - h <= max_dist:
            return True
    seen.append(dh)
    return False


def bing_fallback(class_dir: Path, queries: list[str], need: int, seen_hashes: list[imagehash.ImageHash]) -> int:
    """Use icrawler Bing fallback into a temp subfolder and validate/merge."""
    if need <= 0:
        return 0
    try:
        from icrawler.builtin import BingImageCrawler
    except Exception:
        return 0
    tmp_dir = class_dir / "_bing_tmp"
    tmp_dir.mkdir(exist_ok=True)
    added = 0
    for q in queries[:2]:
        if added >= need:
            break
        try:
            crawler = BingImageCrawler(
                feeder_threads=1,
                parser_threads=1,
                downloader_threads=3,
                storage={"root_dir": str(tmp_dir)},
                log_level=logging.CRITICAL,
            )
            crawler.crawl(keyword=q, max_num=min(need + 10, 40), min_size=(160, 160))
        except Exception:
            continue
        for p in list(tmp_dir.iterdir()):
            if not p.is_file():
                continue
            try:
                with Image.open(p) as im:
                    im.load()
                    if min(im.size) < 160:
                        continue
                    im = im.convert("RGB")
                    if max(im.size) > 512:
                        im.thumbnail((512, 512), Image.Resampling.LANCZOS)
                    dh = str(imagehash.dhash(im, hash_size=8))
                    if is_dup(dh, seen_hashes, max_dist=5):
                        continue
                    name = f"b_{hashlib.md5(p.read_bytes()).hexdigest()[:12]}.jpg"
                    out_path = class_dir / name
                    if not out_path.exists():
                        im.save(out_path, format="JPEG", quality=85, optimize=True)
                        added += 1
            except Exception:
                pass
            finally:
                p.unlink(missing_ok=True)
    try:
        tmp_dir.rmdir()
    except Exception:
        pass
    return added


def fetch_one_class(mc: str, info: dict, target_raw: int, dl_threads: int, use_bing: bool) -> dict:
    class_dir = RAW_DIR / mc
    class_dir.mkdir(parents=True, exist_ok=True)
    count, seen_hashes = existing_hashes(class_dir)
    if count >= target_raw:
        return {"model_class": mc, "count": count, "added": 0, "tier": info["tier"], "skipped": True}

    queries: list[str] = list(info["search_queries"])
    # Ensure we always have clean fallback query variants
    readable = mc.replace("_", " ")
    if len(queries) < 3:
        queries.append(f"{readable} photo")
    if len(queries) < 4:
        queries.append(f"{readable} street OR building India")

    urls: list[str] = []
    seen_urls: set[str] = set()
    per_q = max(30, int(target_raw * 0.75))
    for q in queries:
        if len(urls) >= target_raw * 2.2:
            break
        found = rate_limited_ddgs(q, max_results=per_q)
        for u in found:
            if u not in seen_urls:
                seen_urls.add(u)
                urls.append(u)

    added = 0
    needed = target_raw - count
    if urls and needed > 0:
        with ThreadPoolExecutor(max_workers=dl_threads) as ex:
            futs = {ex.submit(download_and_validate, u): u for u in urls[: max(needed * 3, 60)]}
            for fut in as_completed(futs):
                if added >= needed:
                    break
                res = fut.result()
                if res is None:
                    continue
                img_bytes, dh_str = res
                if is_dup(dh_str, seen_hashes, max_dist=5):
                    continue
                digest = hashlib.md5(img_bytes).hexdigest()[:12]
                out_path = class_dir / f"d_{digest}.jpg"
                if out_path.exists():
                    continue
                out_path.write_bytes(img_bytes)
                added += 1

    count += added
    if use_bing and count < max(42, int(target_raw * 0.72)):
        b_added = bing_fallback(class_dir, queries, target_raw - count, seen_hashes)
        added += b_added
        count += b_added

    return {"model_class": mc, "count": count, "added": added, "tier": info["tier"], "skipped": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4, help="Parallel classes")
    parser.add_argument("--dl-threads", type=int, default=8, help="Download threads per class")
    parser.add_argument("--scale", type=float, default=1.55, help="Raw candidate multiplier over target_clean")
    parser.add_argument("--min-raw", type=int, default=55, help="Minimum raw candidate target per class")
    parser.add_argument("--classes", type=str, default="", help="Optional comma-separated subset of classes")
    parser.add_argument("--no-bing", action="store_true")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)

    classes = manifest["model_classes"]
    if args.classes:
        wanted = {c.strip() for c in args.classes.split(",") if c.strip()}
        classes = {k: v for k, v in classes.items() if k in wanted}

    items = list(classes.items())
    results = []
    print(f"Fetching raw candidates for {len(items)} unique model classes (workers={args.workers})...")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        fut_map = {
            ex.submit(
                fetch_one_class,
                mc,
                info,
                max(args.min_raw, int(info["target_clean_images"] * args.scale)),
                args.dl_threads,
                not args.no_bing,
            ): mc
            for mc, info in items
        }
        for fut in tqdm(as_completed(fut_map), total=len(fut_map), desc="Classes"):
            try:
                results.append(fut.result())
            except Exception as e:
                mc = fut_map[fut]
                results.append({"model_class": mc, "count": 0, "added": 0, "error": str(e)})

    results.sort(key=lambda x: x["count"])
    total_imgs = sum(r["count"] for r in results)
    under_40 = [r for r in results if r["count"] < 40]
    elapsed = time.time() - t0
    summary = {
        "total_classes": len(results),
        "total_raw_images": total_imgs,
        "avg_per_class": round(total_imgs / max(1, len(results)), 1),
        "min_count": results[0]["count"] if results else 0,
        "max_count": results[-1]["count"] if results else 0,
        "classes_under_40": under_40,
        "elapsed_seconds": round(elapsed, 1),
        "per_class": results,
    }
    REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE in {elapsed:.1f}s | Total raw images: {total_imgs} | Avg/class: {summary['avg_per_class']}")
    print(f"Min: {summary['min_count']} | Max: {summary['max_count']} | Classes < 40: {len(under_40)}")
    if under_40:
        for r in under_40[:15]:
            print(f"  LOW: {r['model_class']} -> {r['count']}")


if __name__ == "__main__":
    main()
