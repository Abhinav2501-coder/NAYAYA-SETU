"""Optional Tier-2 Cloud VLM Fallback (OFFLINE-FIRST — strictly disabled unless API key & opt-in).

Privacy guarantee: ONLY receives the already-face-blurred JPEG bytes (EXIF stripped).
Supports Gemini API (GEMINI_API_KEY) or Groq Vision API (GROQ_API_KEY).
"""

from __future__ import annotations

import base64
import json
import os
import re
from typing import Any

import requests


class VLMFallback:
    def __init__(self, config: dict[str, Any]):
        self.cfg = config.get("vlm_fallback", {})
        self.enabled_env = bool(self.cfg.get("enabled_by_env", True))
        self.gemini_model = str(self.cfg.get("gemini_model", "gemini-2.5-flash"))
        self.groq_model = str(self.cfg.get("groq_model", "meta-llama/llama-4-scout-17b-16e-instruct"))
        self.timeout = int(self.cfg.get("timeout_seconds", 12))

    @property
    def active_provider(self) -> str | None:
        if not self.enabled_env:
            return None
        if os.getenv("GEMINI_API_KEY"):
            return "gemini"
        if os.getenv("GROQ_API_KEY"):
            return "groq"
        return None

    def _parse_json(self, text: str) -> dict[str, Any] | None:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except Exception:
            return None

    def analyze(self, blurred_jpeg: bytes, domain: str, candidate_labels: list[str], text_draft: str | None = None) -> dict[str, Any] | None:
        provider = self.active_provider
        if not provider:
            return None
        b64 = base64.b64encode(blurred_jpeg).decode("ascii")
        prompt = (
            f"You are Nyaya Setu's civic grievance vision verifier (domain={domain}). "
            f"Inspect this ALREADY-PRIVACY-BLURRED image. Never identify or describe people/faces. "
            f"Pick the single best label ONLY from: {candidate_labels}. "
            + (f"Citizen note: {text_draft[:240]}. " if text_draft else "")
            + 'Respond STRICTLY as JSON: {"label": "...", "confidence": 0.0-1.0, "evidence": "short reason", "needs_human_review": true/false}.'
        )
        try:
            if provider == "gemini":
                key = os.environ["GEMINI_API_KEY"]
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.gemini_model}:generateContent?key={key}"
                payload = {
                    "contents": [{
                        "parts": [
                            {"text": prompt},
                            {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                        ]
                    }]
                }
                r = requests.post(url, json=payload, timeout=self.timeout)
                if r.status_code != 200:
                    return None
                txt = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                parsed = self._parse_json(txt)
                if parsed:
                    parsed["provider"] = "gemini"
                return parsed

            if provider == "groq":
                key = os.environ["GROQ_API_KEY"]
                url = "https://api.groq.com/openai/v1/chat/completions"
                payload = {
                    "model": self.groq_model,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    }],
                    "temperature": 0.1,
                }
                r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=self.timeout)
                if r.status_code != 200:
                    return None
                txt = r.json()["choices"][0]["message"]["content"]
                parsed = self._parse_json(txt)
                if parsed:
                    parsed["provider"] = "groq"
                return parsed
        except Exception:
            return None
        return None
