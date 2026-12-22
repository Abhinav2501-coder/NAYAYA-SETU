"""Shared singleton Vision Engine for Nyaya Setu (SigLIP-base-patch16-224 + trained fused head).

Low-load design:
- Single backbone in RAM (~1.0-1.5 GB total on Apple Silicon MPS FP16 / CPU)
- Zero-code District <-> College domain config swap
- Strict face blur & SHA-256 hashing BEFORE classification
- Soft hierarchical group weighting + EXIF/text context fusion + FCAW 0.70 gate
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from scipy.special import softmax
from transformers import AutoModel, AutoProcessor

from app.context_signals import ContextSignalEngine
from app.privacy import PrivacyGate
from app.vlm_fallback import VLMFallback

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "config" / "labels_master.yaml"
FUSION_PATH = ROOT / "config" / "fusion_rules.yaml"
HEAD_NPZ = ROOT / "models" / "classifier_head.npz"
HEAD_META = ROOT / "models" / "classifier_meta.json"


def _pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class NyayaVisionEngine:
    def __init__(self) -> None:
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            self.manifest = yaml.safe_load(f)
        with open(FUSION_PATH, "r", encoding="utf-8") as f:
            self.fusion_cfg = yaml.safe_load(f)

        self.head_meta = json.loads(HEAD_META.read_text(encoding="utf-8"))
        arrays = np.load(HEAD_NPZ)
        self.lp_W = arrays["lp_W"].astype(np.float32)
        self.lp_b = arrays["lp_b"].astype(np.float32)
        self.text_mat = arrays["text_mat"].astype(np.float32)
        self.group_text_mat = arrays["group_text_mat"].astype(np.float32)
        self.class_to_group_mat = arrays["class_to_group_mat"].astype(np.float32)
        self.ood_neg_mat = arrays["ood_neg_mat"].astype(np.float32) if "ood_neg_mat" in arrays else None

        # Optional 2-layer MLP head (pure NumPy inference -> zero extra PyTorch overhead!)
        self.has_mlp = "mlp_W1" in arrays
        if self.has_mlp:
            self.mlp_W1 = arrays["mlp_W1"].astype(np.float32)
            self.mlp_b1 = arrays["mlp_b1"].astype(np.float32)
            self.mlp_ln_w = arrays["mlp_ln_w"].astype(np.float32)
            self.mlp_ln_b = arrays["mlp_ln_b"].astype(np.float32)
            self.mlp_W2 = arrays["mlp_W2"].astype(np.float32)
            self.mlp_b2 = arrays["mlp_b2"].astype(np.float32)

        self.class_names: list[str] = self.head_meta["class_names"]
        self.zs_scale = float(self.head_meta["zs_scale"])
        self.lp_scale_ratio = float(self.head_meta["lp_scale_ratio"])
        self.mlp_scale_ratio = float(self.head_meta.get("mlp_scale_ratio", 1.0))
        self.zs_alpha = float(self.head_meta["zs_alpha"])
        self.lp_alpha = float(self.head_meta.get("lp_alpha", 1.0 - self.zs_alpha))
        self.mlp_alpha = float(self.head_meta.get("mlp_alpha", 0.0))
        self.group_beta = float(self.head_meta["group_beta"])
        self.temperature = float(self.head_meta["temperature"])
        self.ood_min_margin = float(self.head_meta.get("ood_min_margin", -0.05))
        self.ood_min_pos_sim = float(self.head_meta.get("ood_min_pos_sim", 0.02))
        self.gate = float(self.fusion_cfg["thresholds"]["auto_accept_confidence"])
        self.top_k = int(self.fusion_cfg["thresholds"]["top_k"])

        # Precompute domain masks & domain-specific label lookups
        self.domain_masks: dict[str, np.ndarray] = {}
        self.domain_label_map: dict[str, dict[str, dict[str, Any]]] = {"district": {}, "college": {}}
        for entry in self.manifest["labels"]:
            dom = entry["domain"]
            mc = entry["model_class"]
            # First label wins for display; keep description & group
            if mc not in self.domain_label_map[dom]:
                self.domain_label_map[dom][mc] = entry
        for dom in ("district", "college"):
            self.domain_masks[dom] = np.array(
                [1.0 if dom in self.manifest["model_classes"][c]["domains"] else 0.0 for c in self.class_names],
                dtype=np.float32,
            )

        self.privacy = PrivacyGate(self.fusion_cfg)
        self.context = ContextSignalEngine(self.fusion_cfg, self.manifest)
        self.vlm = VLMFallback(self.fusion_cfg)

        # Load single shared SigLIP backbone
        self.backbone_name = self.head_meta["backbone"]
        self.device = _pick_device()
        dtype = torch.float16 if self.device in ("mps", "cuda") else torch.float32
        self.processor = AutoProcessor.from_pretrained(self.backbone_name)
        self.model = AutoModel.from_pretrained(self.backbone_name, dtype=dtype).to(self.device).eval()

    @torch.no_grad()
    def _encode_image(self, pil_img) -> np.ndarray:
        inputs = self.processor(images=[pil_img], return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        feats = self.model.get_image_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return feats.float().cpu().numpy()[0]

    def analyze(
        self,
        image_bytes: bytes,
        domain: str = "district",
        category_hint: str | None = None,
        text_draft: str | None = None,
        timestamp_override: str | None = None,
        include_blurred_base64: bool = False,
        allow_vlm_fallback: bool = True,
    ) -> dict[str, Any]:
        t0 = time.time()
        dom = domain.lower().strip()
        if dom not in ("district", "college"):
            dom = "district"

        # 1. Privacy gate FIRST (blur faces + strip EXIF + SHA-256 + dHash on blurred image)
        san = self.privacy.sanitize_image(image_bytes, max_side=640, include_base64=include_blurred_base64)

        # 2. Sensitive category blocklist (Shield Mode -> NEVER classify)
        is_sens, sens_reason = self.privacy.is_sensitive_category(category_hint, text_draft)
        if is_sens:
            return {
                "status": "SHIELD_MODE_HUMAN_REVIEW",
                "domain": dom,
                "classification_skipped": True,
                "needs_human_review": True,
                "reasons": [sens_reason],
                "sha256": san["sha256"],
                "dhash": san["dhash"],
                "faces_blurred": san["faces_blurred"],
                "top_predictions": [],
                "latency_ms": round((time.time() - t0) * 1000, 1),
                **({"blurred_image_base64": san["blurred_image_base64"]} if include_blurred_base64 else {}),
            }

        # 3. Single shared backbone encoding of BLURRED image
        emb = self._encode_image(san["pil_image"])

        # 3b. OOD / "No clear civic or campus issue" reject gate
        ood_check = {"enabled": self.ood_neg_mat is not None, "rejected": False}
        if self.ood_neg_mat is not None:
            best_pos_sim = float((emb @ self.text_mat.T).max())
            max_ood_sim = float((emb @ self.ood_neg_mat.T).max())
            margin = best_pos_sim - max_ood_sim
            ood_check.update({
                "best_issue_similarity": round(best_pos_sim, 4),
                "max_non_issue_similarity": round(max_ood_sim, 4),
                "margin": round(margin, 4),
                "min_margin_required": self.ood_min_margin,
            })
            if (margin < self.ood_min_margin) or (best_pos_sim < self.ood_min_pos_sim):
                ood_check["rejected"] = True
                return {
                    "status": "NO_CLEAR_ISSUE_DETECTED",
                    "domain": dom,
                    "classification_skipped": False,
                    "needs_human_review": True,
                    "auto_accept_gate": self.gate,
                    "primary_prediction": None,
                    "top_predictions": [],
                    "reasons": [
                        "Image looks like a normal/clean scene, portrait, screenshot, blank image, or unrelated object (below OOD defect margin). Please upload a clearer grievance photo or send to human review."
                    ],
                    "context_notes": [],
                    "ood_check": ood_check,
                    "privacy": {
                        "faces_blurred": san["faces_blurred"],
                        "detector": san["detector_used"],
                        "exif_stripped": True,
                        "hashed_after_blur": True,
                    },
                    "sha256": san["sha256"],
                    "dhash": san["dhash"],
                    "image_meta": {
                        "width": san["width"],
                        "height": san["height"],
                        "mean_brightness": san["mean_brightness"],
                        "exif_datetime_used": timestamp_override or san["exif_datetime"],
                    },
                    "vlm_fallback": None,
                    "backbone": self.backbone_name,
                    "device": self.device,
                    "latency_ms": round((time.time() - t0) * 1000, 1),
                    **({"blurred_image_base64": san["blurred_image_base64"]} if include_blurred_base64 else {}),
                }

        # 4. Fused logits: Linear Probe + optional MLP + Zero-Shot + optional Soft Hierarchical Group prior
        lp_logits = emb @ self.lp_W.T + self.lp_b
        zs_logits = (emb @ self.text_mat.T) * self.zs_scale
        if self.has_mlp and self.mlp_alpha > 0.0:
            h = emb @ self.mlp_W1.T + self.mlp_b1
            h = (h - h.mean()) / (h.std() + 1e-5)
            h = h * self.mlp_ln_w + self.mlp_ln_b
            # Exact GELU approximation matching PyTorch
            h = 0.5 * h * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (h + 0.044715 * (h ** 3))))
            mlp_logits = h @ self.mlp_W2.T + self.mlp_b2
            c2_logits = (
                self.zs_alpha * zs_logits
                + self.lp_alpha * (lp_logits * self.lp_scale_ratio)
                + self.mlp_alpha * (mlp_logits * self.mlp_scale_ratio)
            )
        else:
            c2_logits = self.zs_alpha * zs_logits + (1.0 - self.zs_alpha) * (lp_logits * self.lp_scale_ratio)

        if self.group_beta > 0.0:
            group_logits = (emb @ self.group_text_mat.T) * self.zs_scale
            group_boost = group_logits @ self.class_to_group_mat.T
            raw_logits = (1.0 - self.group_beta) * c2_logits + self.group_beta * group_boost
        else:
            raw_logits = c2_logits

        # 5. Context signals (EXIF/brightness day-night + optional text draft keyword boost)
        exif_dt = timestamp_override or san["exif_datetime"]
        adj_logits, context_notes = self.context.apply_logit_adjustments(
            raw_logits, self.class_names, exif_dt, san["mean_brightness"], text_draft
        )

        # 6. Domain filter mask + temperature calibration
        mask = self.domain_masks[dom]
        scaled = (adj_logits / max(self.temperature, 0.25))
        scaled = np.where(mask > 0.5, scaled, -1e9)
        probs = softmax(scaled)

        # 7. Build Top-K predictions mapped to active domain labels
        top_idxs = np.argsort(-probs)[: self.top_k]
        top_preds = []
        for rank, ci in enumerate(top_idxs, start=1):
            mc = self.class_names[int(ci)]
            dom_entry = self.domain_label_map[dom].get(mc)
            info = self.manifest["model_classes"][mc]
            top_preds.append({
                "rank": rank,
                "label": dom_entry["label"] if dom_entry else mc,
                "model_class": mc,
                "group": dom_entry["group"] if dom_entry else info["groups"][0],
                "description": dom_entry["description"] if dom_entry else info["descriptions"][0],
                "confidence": round(float(probs[int(ci)]), 4),
                "is_mushkil": bool(dom_entry["is_mushkil"] if dom_entry else info["is_mushkil"]),
            })

        best = top_preds[0]
        needs_review, reasons = self.context.check_human_review_flags(best["model_class"], best["confidence"], self.gate)

        # 8. Optional Tier-2 Cloud VLM fallback (ONLY if opted-in, env key set, & uncertain/Mushkil)
        vlm_result = None
        if allow_vlm_fallback and needs_review and self.vlm.active_provider:
            cand_labels = [p["label"] for p in top_preds]
            vlm_result = self.vlm.analyze(san["blurred_bytes"], dom, cand_labels, text_draft)

        return {
            "status": "HUMAN_REVIEW_RECOMMENDED" if needs_review else "AUTO_SUGGESTED",
            "domain": dom,
            "classification_skipped": False,
            "needs_human_review": needs_review,
            "auto_accept_gate": self.gate,
            "primary_prediction": best,
            "top_predictions": top_preds,
            "reasons": reasons,
            "context_notes": context_notes,
            "ood_check": ood_check,
            "privacy": {
                "faces_blurred": san["faces_blurred"],
                "detector": san["detector_used"],
                "exif_stripped": True,
                "hashed_after_blur": True,
            },
            "sha256": san["sha256"],
            "dhash": san["dhash"],
            "image_meta": {
                "width": san["width"],
                "height": san["height"],
                "mean_brightness": san["mean_brightness"],
                "exif_datetime_used": exif_dt,
            },
            "vlm_fallback": vlm_result,
            "backbone": self.backbone_name,
            "device": self.device,
            "latency_ms": round((time.time() - t0) * 1000, 1),
            **({"blurred_image_base64": san["blurred_image_base64"]} if include_blurred_base64 else {}),
        }
