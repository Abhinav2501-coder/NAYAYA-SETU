"""End-to-end verification of Nyaya Setu Vision API v1.1 (UI, privacy, Shield Mode, OOD gate, boosted classes)."""

from __future__ import annotations

import json
import resource
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.api import app

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "eval_holdout"


def main() -> None:
    client = TestClient(app)

    print("1. GET / (Live Demo UI) & GET /health ...")
    ui = client.get("/")
    assert ui.status_code == 200 and "Nyaya Setu" in ui.text, ui.status_code
    r = client.get("/health")
    assert r.status_code == 200, r.text
    print("   UI HTTP 200 OK |", json.dumps(r.json()))

    print("\n2. POST /analyze-image on real unseen holdout photos (incl. boosted weak classes) ...")
    samples = [
        ("district", "pothole", None),
        ("district", "vandalised_property", None),
        ("district", "broken_speed_breaker", None),
        ("district", "blocked_drain", None),
        ("district", "open_manhole", None),
        ("district", "waterlogging", None),
        ("district", "light_off_night", "2026-12-22 22:15:00"),
        ("college", "dirty_toilet", None),
        ("college", "broken_furniture", None),
    ]
    latencies = []
    for dom, mc, ts in samples:
        files = sorted((EVAL_DIR / mc).glob("*.jpg")) if (EVAL_DIR / mc).exists() else []
        if not files:
            continue
        with open(files[0], "rb") as f:
            data = {"domain": dom, "include_blurred_base64": "false"}
            if ts:
                data["timestamp_override"] = ts
            res = client.post("/analyze-image", files={"file": (files[0].name, f, "image/jpeg")}, data=data)
        assert res.status_code == 200, res.text
        out = res.json()
        latencies.append(out["latency_ms"])
        top3 = [f"{p['label']}({p['confidence']:.2f})" for p in out["top_predictions"]]
        print(f"   [{dom:8s}] true={mc:21s} -> status={out['status']:25s} | top3={top3} | {out['latency_ms']}ms")

    print("\n3. OOD / Invalid photo reject gate tests ...")
    tmp = ROOT / "reports" / "_tmp_ood.jpg"
    # Test 3a: plain solid blank wall image
    Image.new("RGB", (320, 240), (235, 235, 235)).save(tmp, "JPEG")
    with open(tmp, "rb") as f:
        res_blank = client.post("/analyze-image", files={"file": ("blank.jpg", f, "image/jpeg")}, data={"domain": "district"}).json()
    print(f"   Blank wall -> status={res_blank['status']} | ood={res_blank.get('ood_check')}")

    # Test 3b: synthetic screenshot-like text block image
    shot = Image.new("RGB", (400, 300), (255, 255, 255))
    draw = ImageDraw.Draw(shot)
    draw.rectangle((0, 0, 400, 40), fill=(30, 64, 175))
    for y in range(60, 270, 22):
        draw.text((24, y), "SETTINGS  PRIVACY  NOTIFICATIONS  ACCOUNT  HELP", fill=(20, 20, 20))
    shot.save(tmp, "JPEG")
    with open(tmp, "rb") as f:
        res_shot = client.post("/analyze-image", files={"file": ("shot.jpg", f, "image/jpeg")}, data={"domain": "college"}).json()
    print(f"   Screenshot -> status={res_shot['status']} | ood={res_shot.get('ood_check')}")

    print("\n4. Sensitive category Shield Mode test ...")
    with open(tmp, "rb") as f:
        res_s = client.post(
            "/analyze-image",
            files={"file": ("s.jpg", f, "image/jpeg")},
            data={"domain": "college", "category_hint": "ragging", "text_draft": "ragging in hostel"},
        ).json()
    assert res_s["status"] == "SHIELD_MODE_HUMAN_REVIEW" and res_s["classification_skipped"] is True
    print(f"   OK -> {res_s['status']} | {res_s['reasons']}")

    print("\n5. Illegal policy + text-draft boost test ...")
    pfiles = sorted((EVAL_DIR / "illegal_parking").glob("*.jpg"))
    if pfiles:
        with open(pfiles[0], "rb") as f:
            res_p = client.post(
                "/analyze-image",
                files={"file": ("park.jpg", f, "image/jpeg")},
                data={"domain": "district", "text_draft": "vehicles parked illegally on footpath"},
            ).json()
        top_lbl = res_p["primary_prediction"]["label"] if res_p.get("primary_prediction") else None
        print(f"   OK -> status={res_p['status']} | top={top_lbl} | review={res_p['needs_human_review']}")

    tmp.unlink(missing_ok=True)
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    print(f"\n=== E2E v1.1 SUMMARY ===\n  Avg latency: {sum(latencies)/max(1,len(latencies)):.1f} ms | Peak RSS: {rss_mb:.0f} MB")


if __name__ == "__main__":
    main()
