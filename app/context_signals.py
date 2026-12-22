"""Auxiliary context signal rules for Nyaya Setu's 20 'Mushkil' (photo-hard) labels.

Combines:
- EXIF timestamp / brightness (day vs night checks for streetlights & unlit areas)
- Citizen text/voice draft keyword overlap boost
- Mandatory officer review flags for 'illegal_*' policy classes
- Optional OCR hook note for expired_extinguisher / unlabelled_chemicals
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import numpy as np


def _parse_hour(dt_str: str | None) -> int | None:
    if not dt_str:
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(dt_str[:19], fmt).hour
        except Exception:
            continue
    m = re.search(r"(\d{2}):\d{2}:\d{2}", dt_str)
    if m:
        h = int(m.group(1))
        if 0 <= h <= 23:
            return h
    return None


class ContextSignalEngine:
    def __init__(self, fusion_cfg: dict[str, Any], manifest: dict[str, Any]):
        self.cfg = fusion_cfg
        self.exif_cfg = fusion_cfg.get("exif_rules", {})
        self.mushkil_cfg = fusion_cfg.get("mushkil_rules", {})
        self.text_cfg = fusion_cfg.get("text_boost", {})
        self.model_classes = manifest.get("model_classes", {})
        self.illegal_set = set(self.mushkil_cfg.get("policy_illegal_always_review", []))
        self.text_confirm_set = set(self.mushkil_cfg.get("text_confirm_recommended", []))
        self.ocr_classes = set(self.mushkil_cfg.get("ocr_sensitive", {}).keys())

    def infer_lighting(self, exif_datetime: str | None, mean_brightness: float) -> tuple[str, str]:
        hour = _parse_hour(exif_datetime)
        night_hours = set(self.exif_cfg.get("night_hours", [19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5]))
        day_hours = set(self.exif_cfg.get("day_hours", [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]))
        low_l = float(self.exif_cfg.get("low_brightness_threshold", 75.0))
        high_l = float(self.exif_cfg.get("high_brightness_threshold", 115.0))

        if hour is not None:
            if hour in night_hours:
                return "night", f"EXIF hour={hour:02d}:xx (night)"
            if hour in day_hours:
                return "day", f"EXIF hour={hour:02d}:xx (day)"
        if mean_brightness <= low_l:
            return "night", f"Dark frame brightness={mean_brightness:.0f}"
        if mean_brightness >= high_l:
            return "day", f"Bright frame brightness={mean_brightness:.0f}"
        return "unknown", f"Ambiguous lighting brightness={mean_brightness:.0f}"

    def apply_logit_adjustments(
        self,
        logits: np.ndarray,
        class_names: list[str],
        exif_datetime: str | None,
        mean_brightness: float,
        text_draft: str | None,
    ) -> tuple[np.ndarray, list[str]]:
        adj = logits.astype(np.float32).copy()
        notes: list[str] = []

        # 1. Day/Night lighting check for streetlight / unlit classes
        lighting, light_reason = self.infer_lighting(exif_datetime, mean_brightness)
        time_rules = self.mushkil_cfg.get("time_sensitive", {})
        for idx, mc in enumerate(class_names):
            rule = time_rules.get(mc)
            if not rule or "prefer" not in rule:
                continue
            prefer = rule["prefer"]
            if lighting == prefer:
                adj[idx] += float(rule.get("boost", 0.08)) * 5.0
            elif lighting in ("day", "night") and lighting != prefer:
                adj[idx] += float(rule.get("penalty_mismatch", -0.15)) * 5.0
        if lighting != "unknown":
            notes.append(f"Lighting context: {light_reason}")

        # 2. Optional text/voice draft keyword fusion
        if text_draft and text_draft.strip():
            tokens = set(re.findall(r"[a-z]{3,}", text_draft.lower()))
            max_b = float(self.text_cfg.get("max_boost", 0.14)) * 8.0
            per_b = float(self.text_cfg.get("per_keyword_boost", 0.05)) * 8.0
            boosted = 0
            for idx, mc in enumerate(class_names):
                info = self.model_classes.get(mc, {})
                kws = set(re.findall(r"[a-z]{3,}", " ".join([mc.replace("_", " ")] + info.get("descriptions", [])).lower()))
                kws -= {"the", "and", "for", "with", "near", "from", "not", "broken", "damaged", "dirty", "area", "open", "on", "in"}
                overlap = tokens & kws
                if overlap:
                    adj[idx] += min(max_b, len(overlap) * per_b)
                    boosted += 1
            if boosted:
                notes.append(f"Text-draft fusion boosted {boosted} matching class(es)")

        return adj, notes

    def check_human_review_flags(self, top_model_class: str, confidence: float, gate: float) -> tuple[bool, list[str]]:
        reasons: list[str] = []
        needs_review = False

        if confidence < gate:
            needs_review = True
            reasons.append(f"Confidence {confidence:.2f} below FCAW auto-accept gate ({gate:.2f})")

        if top_model_class in self.illegal_set:
            needs_review = True
            reasons.append("Policy rule: 'illegal' status cannot be decided by AI photo alone; officer verifies permits/zone")

        if top_model_class in self.ocr_classes:
            needs_review = True
            reasons.append("OCR/label inspection recommended (e.g., expiry date or chemical bottle label)")

        if top_model_class in self.text_confirm_set:
            needs_review = True
            reasons.append("Mushkil class: confirm operational fault with citizen text/voice report")

        if self.model_classes.get(top_model_class, {}).get("is_mushkil") and not reasons:
            needs_review = True
            reasons.append("Flagged as photo-hard (Mushkil) in label master -> officer confirms")

        return needs_review, reasons
