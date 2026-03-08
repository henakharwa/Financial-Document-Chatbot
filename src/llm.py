"""Gemini LLM wrapper for chat completions (free tier)."""
import time
import json
import re
from typing import Optional

import google.generativeai as genai

from .config import GEMINI_API_KEY, GEMINI_CHAT_MODEL

genai.configure(api_key=GEMINI_API_KEY)


def call_gemini(
    prompt: str,
    model: str = GEMINI_CHAT_MODEL,
    temperature: float = 0,
    system_instruction: Optional[str] = None,
) -> str:
    """Sync call to Gemini. Returns stripped text content."""
    model_obj = genai.GenerativeModel(
        model_name=model,
        generation_config=genai.types.GenerationConfig(
            temperature=temperature,
        ),
        system_instruction=system_instruction or "",
    )
    response = model_obj.generate_content(prompt)
    if not response or not response.text:
        return ""
    return response.text.strip()


def extract_json_from_response(text: str) -> dict:
    """Extract JSON object from model output (handles markdown code blocks)."""
    text = text.strip()
    # Try to find ```json ... ``` or ``` ... ```
    for pattern in [r"```json\s*([\s\S]*?)\s*```", r"```\s*([\s\S]*?)\s*```"]:
        m = re.search(pattern, text)
        if m:
            try:
                return json.loads(m.group(1).strip())
            except json.JSONDecodeError:
                pass
    # Try parsing whole text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Clean common issues
    cleaned = text.replace("None", "null")
    cleaned = re.sub(r",\s*}", "}", cleaned)
    cleaned = re.sub(r",\s*]", "]", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {}


def call_gemini_timed(
    prompt: str,
    model: str = GEMINI_CHAT_MODEL,
    temperature: float = 0,
) -> tuple[str, float]:
    """Call Gemini and return (response_text, latency_seconds)."""
    t0 = time.perf_counter()
    out = call_gemini(prompt, model=model, temperature=temperature)
    latency = time.perf_counter() - t0
    return out, latency
