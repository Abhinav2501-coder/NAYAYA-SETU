"""Privacy Gate: Face detection & irreversible blur, SHA-256 fingerprint, dHash, and Shield Mode blocklist.

Enforces Nyaya Setu rules:
1. Sensitive categories (harassment, ragging, corruption, discrimination, staff misconduct, etc.)
   NEVER enter image classification -> routed straight to Shield Mode human review.
2. Any visible face/person head is irreversibly blurred BEFORE classification, storage, hashing,
   or optional Tier-2 VLM escalation.
"""

from __future__ import annotations

import base64
import hashlib
import io
from pathlib import Path
from typing import Any

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps

try:
    cv2.setLogLevel(0)  # Silence benign OpenCV graph-engine warnings
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
YUNET_PATH = ROOT / "models" / "face_detection_yunet_2023mar.onnx"


class PrivacyGate:
    def __init__(self, config: dict[str, Any]):
        self.cfg = config.get("privacy", {})
        self.blur_enabled = bool(self.cfg.get("blur_faces_before_classify", True))
        self.blur_scale = float(self.cfg.get("blur_kernel_scale", 0.35))
        self.blur_min_k = int(self.cfg.get("blur_min_kernel", 31))
        self.conf_thresh = float(self.cfg.get("face_confidence_threshold", 0.55))
        self.sensitive_terms = {
            c.lower().strip() for c in config.get("sensitive_blocklist", {}).get("categories", [])
        }
        self._yunet_available = YUNET_PATH.exists() and hasattr(cv2, "FaceDetectorYN")
        self._haar = None
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            try:
                self._haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            except Exception:
                self._haar = None

    def is_sensitive_category(self, category_hint: str | None, text_draft: str | None) -> tuple[bool, str | None]:
        """Check whether complaint category hint or text explicitly marks a Shield Mode sensitive case."""
        if category_hint:
            norm = category_hint.lower().strip().replace(" ", "_").replace("-", "_")
            for term in self.sensitive_terms:
                if term in norm:
                    return True, f"Sensitive category blocked from image classification: '{term}'"
        if text_draft:
            low = text_draft.lower()
            strict_words = (
                "ragging", "harassment", "sexual harassment", "bribe", "bribery",
                "corruption", "caste discrimination", "staff misconduct", "molest",
            )
            for w in strict_words:
                if w in low:
                    return True, f"Sensitive keyword detected ('{w}') -> Shield Mode human review"
        return False, None

    def _detect_faces(self, bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        h, w = bgr.shape[:2]
        boxes: list[tuple[int, int, int, int]] = []
        if self._yunet_available:
            try:
                det = cv2.FaceDetectorYN.create(
                    str(YUNET_PATH),
                    "",
                    (w, h),
                    score_threshold=self.conf_thresh,
                    nms_threshold=0.3,
                    top_k=50,
                )
                _, faces = det.detect(bgr)
                if faces is not None:
                    for f in faces:
                        x, y, fw, fh = int(f[0]), int(f[1]), int(f[2]), int(f[3])
                        boxes.append((max(0, x), max(0, y), min(w - max(0, x), fw), min(h - max(0, y), fh)))
                return boxes
            except Exception:
                pass
        # Fallback: OpenCV Haar cascade (only on OpenCV builds providing it)
        if self._haar is not None:
            try:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                det_faces = self._haar.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(24, 24))
                for (x, y, fw, fh) in det_faces:
                    boxes.append((int(x), int(y), int(fw), int(fh)))
            except Exception:
                pass
        return boxes

    def _irreversible_blur_roi(self, bgr: np.ndarray, x: int, y: int, fw: int, fh: int) -> None:
        h, w = bgr.shape[:2]
        # Pad slightly to cover full head/chin/eyes
        pad_x = int(fw * 0.18)
        pad_y = int(fh * 0.22)
        x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
        x2, y2 = min(w, x + fw + pad_x), min(h, y + fh + pad_y)
        if x2 <= x1 or y2 <= y1:
            return
        roi = bgr[y1:y2, x1:x2]
        # Pixelate down to 8x8 blocks then upscale + strong Gaussian blur
        small = cv2.resize(roi, (max(4, min(10, roi.shape[1] // 10)), max(4, min(10, roi.shape[0] // 10))), interpolation=cv2.INTER_LINEAR)
        pixelated = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
        k = max(self.blur_min_k, int(max(fw, fh) * self.blur_scale))
        if k % 2 == 0:
            k += 1
        bgr[y1:y2, x1:x2] = cv2.GaussianBlur(pixelated, (k, k), 0)

    def sanitize_image(self, image_bytes: bytes, max_side: int = 640, include_base64: bool = False) -> dict[str, Any]:
        """EXIF-orient, blur faces irreversibly, resize <=max_side, compute SHA-256 + dHash on blurred image."""
        raw_exif_time: str | None = None
        with Image.open(io.BytesIO(image_bytes)) as im:
            try:
                exif = im.getexif()
                if exif:
                    # 36867 = DateTimeOriginal, 306 = DateTime
                    raw_exif_time = exif.get(36867) or exif.get(306)
                    if raw_exif_time is not None:
                        raw_exif_time = str(raw_exif_time)
            except Exception:
                raw_exif_time = None
            im = ImageOps.exif_transpose(im).convert("RGB")
            if max(im.size) > max_side:
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            rgb = np.array(im)

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        faces_blurred = 0
        if self.blur_enabled:
            boxes = self._detect_faces(bgr)
            for (x, y, fw, fh) in boxes:
                self._irreversible_blur_roi(bgr, x, y, fw, fh)
            faces_blurred = len(boxes)

        clean_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        blurred_pil = Image.fromarray(clean_rgb)

        # Save stripped JPEG (EXIF removed so GPS/device metadata isn't leaked in preview/VLM)
        out = io.BytesIO()
        blurred_pil.save(out, format="JPEG", quality=86, optimize=True)
        blurred_bytes = out.getvalue()

        sha256_hex = hashlib.sha256(blurred_bytes).hexdigest()
        dhash_hex = str(imagehash.dhash(blurred_pil, hash_size=8))
        mean_luma = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean())

        result: dict[str, Any] = {
            "pil_image": blurred_pil,
            "blurred_bytes": blurred_bytes,
            "width": blurred_pil.width,
            "height": blurred_pil.height,
            "faces_blurred": faces_blurred,
            "detector_used": "yunet" if self._yunet_available else "haar",
            "sha256": sha256_hex,
            "dhash": dhash_hex,
            "exif_datetime": raw_exif_time,
            "mean_brightness": round(mean_luma, 1),
        }
        if include_base64:
            result["blurred_image_base64"] = "data:image/jpeg;base64," + base64.b64encode(blurred_bytes).decode("ascii")
        return result
