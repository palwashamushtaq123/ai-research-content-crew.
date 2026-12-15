from datetime import datetime, timezone
import os
from pathlib import Path
import time

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import requests

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"
REPORTS_DIR = BASE_DIR / "outputs"
REPORTS_DIR.mkdir(exist_ok=True)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


def _get_config_value(key_name: str, default: str = "") -> str:
    """Read config from Streamlit secrets (if available) or environment/.env."""
    try:
        import streamlit as st

        if hasattr(st, "secrets") and key_name in st.secrets:
            val = str(st.secrets[key_name]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.getenv(key_name, default).strip()


def get_groq_keys() -> list[str]:
    """Return configured Groq API keys (key 1, key 2, fallback GROQ_API_KEY)."""
    keys: list[str] = []
    for name in ("GROQ_API_KEY_1", "GROQ_API_KEY_2", "GROQ_API_KEY"):
        val = _get_config_value(name, "")
        if val and val not in keys:
            keys.append(val)
    if not keys:
        raise ValueError("Missing GROQ_API_KEY_1 / GROQ_API_KEY_2 in Streamlit Secrets or .env.")
    return keys


def _clean_model_name(raw_model: str) -> str:
    """Strip optional groq/ prefix for direct Groq OpenAI-compatible API calls."""
    clean = raw_model.strip()
    if clean.startswith("groq/"):
        clean = clean[len("groq/") :]
    return clean or "openai/gpt-oss-20b"


def web_search(query: str, max_results: int = 4) -> str:
    """Search the web via ddgs with a graceful fallback."""
    try:
        from ddgs import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        if not results:
            return f"No web results found for '{query}'."

        formatted = []
        for idx, item in enumerate(results, start=1):
            title = item.get("title", "No Title")
            url = item.get("href", "No URL")
            body = (item.get("body", "") or "")[:220]
            formatted.append(f"[{idx}] {title}\nURL: {url}\nSummary: {body}")
        return "\n\n".join(formatted)
    except Exception as exc:
        return f"Web search note ({exc}): Rely on general knowledge and note where verification is needed."


def _call_groq(
    system_prompt: str,
    user_prompt: str,
    keys: list[str],
    start_key_idx: int,
    primary_model: str,
    fallback_model: str,
) -> tuple[str, int]:
    """Call Groq chat completions with 2-key rotation and model fallback on rate limits."""
    models = [_clean_model_name(primary_model)]
    clean_fallback = _clean_model_name(fallback_model)
    if clean_fallback and clean_fallback not in models:
        models.append(clean_fallback)

    last_error = "Unknown error"
    for model_name in models:
        for offset in range(len(keys)):
            idx = (start_key_idx + offset) % len(keys)
            api_key = keys[idx]
            try:
                resp = requests.post(
                    GROQ_CHAT_URL,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model_name,
                        "temperature": 0.35,
                        "max_tokens": 1400,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                    timeout=60,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"].strip()
                    return content, idx

                last_error = f"HTTP {resp.status_code}: {resp.text[:240]}"
                if resp.status_code in (429, 503):
                    time.sleep(2.0)
                    continue
                raise RuntimeError(last_error)
            except requests.RequestException as exc:
                last_error = str(exc)
                time.sleep(1.5)
                continue

    raise RuntimeError(f"Failed across configured Groq keys/models. Last error: {last_error}")


def build_final_report(result: dict) -> str:
    """Combine outputs from all 5 agents into a structured Markdown report."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return (
        f"# Research & Content Report: {result['topic']}\n\n"
        f"**Target Audience:** {result['audience']}  \n"
        f"**Generated:** {timestamp}\n\n"
        f"---\n\n"
        f"## 1. Research Brief\n\n{result['research']}\n\n"
        f"---\n\n"
        f"## 2. Content Strategy & Outline\n\n{result['strategy']}\n\n"
        f"---\n\n"
        f"## 3. Final Edited Article\n\n{result['final_article']}\n\n"
        f"---\n\n"
        f"## 4. SEO Package\n\n{result['seo']}\n"
    )


def run_content_crew(topic: str, audience: str = "General Tech & Business Readers") -> dict:
    """Run all 5 agents sequentially with 2-key rotation."""
    keys = get_groq_keys()
    primary_model = _get_config_value("GROQ_MODEL", "openai/gpt-oss-20b")
    fallback_model = _get_
