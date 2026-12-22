# Nyaya Setu — Image Detection Engine (`v1.2`)

Privacy-first, domain-aware civic & campus grievance image detection system for **Nyaya Setu** (Team **CharCoal**, HackFusion 4), covering **135 domain labels** (**77 District** + **58 College**) mapped cleanly to **119 unique model classes**.

> Full A-to-Z report (including exact data counts for **all 119 classes**): [NYAYA_SETU_VISION_MODEL_COMPLETE_DOC.md](docs/NYAYA_SETU_VISION_MODEL_COMPLETE_DOC.md) · Google-Docs-ready HTML: [NYAYA_SETU_VISION_MODEL_COMPLETE_DOC.html](docs/NYAYA_SETU_VISION_MODEL_COMPLETE_DOC.html)

---

## Headline Results (`v1.2-rival-boost-mlp-ensemble`)

*Evaluated on **1,004 strictly untouched holdout images** (zero augmentation or duplicate leakage; hyperparameters & temperature calibrated via leak-free 5-fold Stratified CV on train originals).*

| Metric | Value |
|---|---|
| **Base Backbone** | `google/siglip-base-patch16-224` (frozen, FP16 on Apple Silicon `mps`) |
| **Trained Ensemble Head** | **52.5% Linear Probe (`C=14`) + 17.5% 2-Layer `MLP(512)` + 30.0% Zero-Shot Centroids** (`T=0.375`) |
| **Overall Top-1 / Top-3 (Domain-Filtered)** | **83.2% / 93.9%** *(vs 64.4% / 83.6% global zero-shot baseline)* |
| **Macro-F1 / Weighted-F1** | **0.831 / 0.829** |
| **Macro Precision / Macro Recall** | **0.853 / 0.832** |
| **Auto-Accept Gate (`confidence ≥ 0.70`)** | **93.1% Precision** at **73.7% Coverage** |
| **District (76 classes, 654 eval)** | Top-1 **80.9%** · Top-3 **92.7%** · mF1 **0.810** · `@0.70`: **92.1% Prec / 69.6% Cov** |
| **College (52 classes, 430 eval)** | Top-1 **88.4%** · Top-3 **96.7%** · mF1 **0.879** · `@0.70`: **94.7% Prec / 82.6% Cov** |
| **OOD Invalid-Photo False-Reject Rate** | **0.50%** *(blank walls & screenshots cleanly rejected)* |
| **Head Size / Latency / Peak RAM** | **2.45 MB** (pure NumPy) / **~29–32 ms** steady (**43.2 ms** avg) / **1,590 MB** |

---

## Before → After Optimization Progression

| Stage / Model | Top-1 | Top-3 | Macro-F1 | Weighted-F1 | Prec | Rec | `@0.70` Prec / Cov |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Baseline B` Zero-Shot (Global 119) | 64.4% | 83.6% | 0.635 | 0.633 | 0.673 | 0.645 | — / 0.0% |
| `Baseline B` Zero-Shot (Domain-Filtered) | 70.4% | 88.8% | 0.696 | 0.693 | 0.746 | 0.705 | — / 0.0% |
| `C1` Cosine Prototype + ZS Fusion | 76.8% | 89.4% | 0.768 | 0.765 | 0.804 | 0.770 | 100.0% / 0.7% |
| `C2` Linear Probe (Originals Only, No Aug) | 81.2% | 93.6% | 0.814 | 0.811 | 0.841 | 0.813 | 98.5% / 32.7% |
| `v1.0` Linear + 4× Aug + ZS + Group (`T=0.40`) | 82.8% | 94.2% | 0.826 | 0.825 | 0.850 | 0.827 | 98.0% / 44.2% |
| `v1.1` + Weak Boost 1 + OOD + CV Cal (`T=0.325`) | 82.5% | 93.8% | 0.825 | 0.823 | 0.849 | 0.825 | 93.7% / 71.2% |
| `v1.2` MLP(512) + ZS alone | 82.3% | 92.2% | 0.820 | 0.819 | 0.838 | 0.823 | 91.8% / 76.5% |
| `v1.2` Linear + ZS (rival-boosted data) | 83.1% | 93.4% | **0.832** | 0.829 | **0.856** | 0.831 | 93.3% / 72.5% |
| **`v1.2` FINAL Ensemble (Lin+MLP+ZS, `T=0.375`)** | **83.2%** | **93.9%** | **0.831** | **0.829** | **0.853** | **0.832** | **93.1% / 73.7%** |

### Tier-Wise Results (`v1.2`)
| Tier | Classes | Train Orig | Eval Holdout | Top-1 | Top-3 | Macro-F1 | Macro Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Ready`** | 13 | 657 | 127 | **84.3%** | **93.7%** | **0.883** | **0.843** |
| **`Partial`** | 27 | 1,123 | 258 | **79.5%** | **91.1%** | **0.839** | **0.792** |
| **`Auto-download`** | 79 | 2,667 | 619 | **84.5%** | **95.2%** | **0.867** | **0.844** |

### Targeted Weak-Class Recall Jumps (`v1.1` → `v1.2`)
| Class | Domain | `v1.1` Recall | **`v1.2` Recall** | Delta |
|---|---|---:|---:|---:|
| `open_manhole` | District | 22.2% | **44.4%** | **+22.2%** |
| `broken_classroom_door` | College | 50.0% | **62.5%** | **+12.5%** |
| `broken_public_tap` | District | 50.0% | **62.5%** | **+12.5%** |
| `blocked_drain` | District | 60.0% | **70.0%** | **+10.0%** |
| `overflowing_drain` | District | 40.0% | **50.0%** | **+10.0%** |

---

## Dataset Summary & Domain Distribution

| Domain | Domain Labels | Unique Classes | Train Originals | 4× Train Views | Eval Holdout | Total Unique Clean |
|---|---:|---:|---:|---:|---:|---:|
| **District** | 77 | 76 | 3,045 | 12,180 | 654 | 3,699 |
| **College** | 58 | 52 | 1,761 | 7,044 | 430 | 2,191 |
| *Shared (both domains)* | *—* | *9* | *359* | *1,436* | *80* | *439* |
| **Grand Total (Unique)** | **135** | **119** | **4,447** | **17,788** | **1,004** | **5,451** |

- **Data Funnel:** `8,008` raw candidates fetched (min `51`/class, 0 empty) → SigLIP + global `dHash` cleaning removed `2,917` junk/duplicates → **`5,091` clean** (`4,087` train / `1,004` untouched eval) → `v1.1` weak boost (**`+210`**) → `v1.2` rival-filtered boost (**`+150`**) → **`5,451` unique clean images** (`4,447` train orig × 4 = **`17,788` cached views**, only ~53 MB in `data/embeddings/`).
- **Augmentation Safety Guards:** Horizontal flip, mild crop/zoom (80–94%), ±8° rotation, mild blur/sharpness, JPEG q=52–78. **No vertical flip** globally; **no color jitter** on color-sensitive classes (`dirty_tap_water`, `spoiled_food`, `damp_wall_mould`, `polluted_waterbody`, etc.); **no brightness shift** on daylight-sensitive classes (`light_off_night`, `streetlight_on_daytime`, `signal_not_working`).
- **Prototype Dataset Note:** Sourced via open multi-query Indian web imagery matching the workbook's `Search keywords` (no gated Kaggle/Roboflow credentials were present locally). For production rollout, augment/replace with officer-verified citizen uploads + licensed datasets (`Urban-Anomaly` CC BY 4.0, `Electric Pole Damages` CC BY 4.0).

---

## Architecture & Safety Pipeline

```text
Input Photo + Metadata (domain, optional text_draft / category_hint / timestamp)
  → 1. Privacy Gate (app/privacy.py): YuNet face pixelation + blur → strip EXIF → SHA-256 + dHash
  → 2. Shield Mode Blocklist: harassment, ragging, corruption, bribery, etc. → SHIELD_MODE_HUMAN_REVIEW (skip AI!)
  → 3. SigLIP-base-patch16-224 (FP16 MPS, single shared backbone)
  → 4. OOD Reject Gate: blank / screenshot / meme / clean scene → NO_CLEAR_ISSUE_DETECTED
  → 5. Pure-NumPy Ensemble Head (52.5% Linear + 17.5% MLP(512) + 30.0% Zero-Shot)
  → 6. Domain Mask (District 76 / College 52) + Temperature Calibration (T=0.375)
  → 7. Context Fusion (app/context_signals.py): EXIF day/night + text-draft keyword boost
  → 8. FCAW Gate (>= 0.70): AUTO_SUGGESTED  |  else / illegal_* / OCR / Mushkil -> HUMAN_REVIEW_RECOMMENDED
  → 9. Optional Tier-2 Cloud VLM Fallback (app/vlm_fallback.py): offline-first, blurred JPEG only
```

### 4 API Decision Statuses
- `AUTO_SUGGESTED` — `confidence ≥ 0.70`, passes OOD, non-sensitive, non-`Mushkil`.
- `HUMAN_REVIEW_RECOMMENDED` — `< 0.70`, any of the **7 `illegal_*` policy labels**, OCR-sensitive (`expired_extinguisher`, `unlabelled_chemicals`), or any of the **20 `Mushkil` labels**.
- `NO_CLEAR_ISSUE_DETECTED` — OOD margin `< 0.0147` or `best_issue_sim < 0.0233`.
- `SHIELD_MODE_HUMAN_REVIEW` — sensitive keyword/category; **image classification is skipped completely**.

---

## Run Live Demo & API (Web App + Mobile App Ready)

```bash
cd "/Users/vaibhavdubey/Downloads/NAYAYA SETU"
.venv/bin/uvicorn app.api:app --host 127.0.0.1 --port 8000
# If Safari restricts port 8000, use: --port 8080
```

- **Live Demo Uploader UI (offline-ready):** `http://127.0.0.1:8000/` (`app/static/index.html`)
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`
- **Health Check:** `GET /health`
- **Labels Master:** `GET /labels?domain=district` or `college`
- **Analyze Photo:** `POST /analyze-image` (`multipart/form-data`: `file`, `domain`, optional `category_hint`, `text_draft`, `timestamp_override`, `include_blurred_base64`, `allow_vlm_fallback`)

*Optional Tier-2 Cloud VLM fallback activates only if `GEMINI_API_KEY` or `GROQ_API_KEY` is set in environment variables (strictly receives the already-blurred JPEG).*

---

## Project Structure & Pipeline Scripts

```text
config/
  labels_master.yaml              # 135 labels -> 119 unique classes, tiers, Mushkil, aug guards
  prompts.yaml                    # Multi-prompt ensembles + OOD negative prompts
  fusion_rules.yaml               # 0.70 gate, Shield Mode blocklist, EXIF/OCR/text rules
scripts/
  01_build_manifest.py            # Build labels_master.yaml & prompts.yaml
  02_fetch_datasets.py            # Multi-query Indian web fetch + dHash + <=512px JPEG
  03_clean_and_dedup.py           # SigLIP self-consistency + global dedup + split-first holdout
  04_extract_embeddings.py        # 4x domain-safe train-only augmentation -> cached .npy
  05_train_and_compare.py         # v1.0 / v1.1 CV benchmark & OOD calibration
  06_test_api_e2e.py              # End-to-end API, UI, OOD, Shield Mode & policy checks
  07_boost_weak_and_ood.py        # v1.1 weak 8-class boost (+210 orig) & OOD centroids
  08_weak_rival_boost.py          # v1.2 rival-filtered boost (+150 orig)
  09_train_mlp_and_ensemble.py    # 5-fold CV shootout: Linear vs MLP(512) vs Ensemble
app/
  api.py                          # FastAPI service + CORS + GET / demo UI
  vision_engine.py                # Shared SigLIP singleton + pure-NumPy ensemble + OOD gate
  privacy.py                      # YuNet face blur + EXIF strip + SHA-256 + dHash + Shield Mode
  context_signals.py              # EXIF day/night, text-draft boost, Mushkil/policy flags
  vlm_fallback.py                 # Optional blurred-image-only Gemini/Groq fallback
  static/index.html               # Accessible drag-and-drop tester UI
demo_images/                      # 14 curated unseen demo photos (+ weak_fixed/ & stress_tests/)
models/                           # classifier_head.npz (2.45 MB), v1.1 backup, YuNet ONNX (227 KB)
reports/                          # benchmark_report.json, v1.1 backup, fetch/clean/boost summaries
docs/                             # Complete A-to-Z Markdown & Google-Docs HTML reports
```

### Verify & Rollback Commands
```bash
# Run E2E verification suite
PYTHONPATH=. .venv/bin/python scripts/06_test_api_e2e.py

# Instant rollback to backed-up v1.1 head
cp models/classifier_head_v1.1_backup.npz models/classifier_head.npz
cp models/classifier_meta_v1.1_backup.json models/classifier_meta.json
```

---

## Honest Limitations & Stage 2–4 Roadmap

- Metrics (`83.2%` Top-1, `93.9%` Top-3) reflect **SigLIP-cleaned held-out web images**; real messy phone photos typically show a **5–10% drop** until retrained with field data.
- `vandalised_property` (30.0%) and `broken_speed_breaker` (37.5%) remain visually diverse/subtle.
- Keyword text-boost currently matches **English** keywords (Hindi/Marathi normalized upstream by Nyaya Setu's Groq `gpt-oss-120b` agent).
- **Next Stages:** (1) Human-in-the-loop real citizen phone photos (200–500/class), (2) **LoRA backbone fine-tuning** on cloud/Colab GPU (`SigLIP-so400m` / `DINOv2`), (3) Live **OCR** (`RapidOCR`) for `expired_extinguisher` & chemical bottles + **multi-label output** + GPS/zone fusion, (4) `ONNX INT8` / `CoreML` / `MobileCLIP-S2` export for fully offline mobile APKs.
