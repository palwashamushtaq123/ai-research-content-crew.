from datetime import datetime, timezone
import os
from pathlib import Path
import sys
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

try:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
except Exception:
    REPORTS_DIR = Path("/tmp/outputs")
    try:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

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
    fallback_model = _get_config_value("GROQ_FALLBACK_MODEL", "llama-3.3-70b-versatile")
    key_idx = 0

    search_notes = web_search(topic)

    # 1. Research Agent
    research, key_idx = _call_groq(
        system_prompt="You are a Research Agent. Extract concise key findings, stats, real-world examples, challenges, and source URLs.",
        user_prompt=f"Topic: {topic}\nWeb Search Results:\n{search_notes}\n\nCreate a structured research brief.",
        keys=keys,
        start_key_idx=key_idx,
        primary_model=primary_model,
        fallback_model=fallback_model,
    )
    time.sleep(1.5)

    # 2. Content Strategist Agent
    strategy, key_idx = _call_groq(
        system_prompt="You are a Content Strategist Agent. Identify target audience needs, angle, and a numbered section outline.",
        user_prompt=f"Topic: {topic}\nAudience: {audience}\nResearch:\n{research[:1800]}",
        keys=keys,
        start_key_idx=key_idx,
        primary_model=primary_model,
        fallback_model=fallback_model,
    )
    time.sleep(1.5)

    # 3. Content Writer Agent
    draft, key_idx = _call_groq(
        system_prompt="You are a Content Writer Agent. Write a clear, structured Markdown article following the outline and research.",
        user_prompt=f"Topic: {topic}\nAudience: {audience}\nStrategy:\n{strategy[:1600]}\nResearch:\n{research[:1600]}",
        keys=keys,
        start_key_idx=key_idx,
        primary_model=primary_model,
        fallback_model=fallback_model,
    )
    time.sleep(1.5)

    # 4. Editor & Fact-Checker Agent
    final_article, key_idx = _call_groq(
        system_prompt="You are an Editor & Fact-Checker Agent. Improve clarity, grammar, and factual alignment with research; add 'Fact-Check & Editorial Notes'.",
        user_prompt=f"Research:\n{research[:1600]}\n\nDraft:\n{draft[:2800]}",
        keys=keys,
        start_key_idx=key_idx,
        primary_model=primary_model,
        fallback_model=fallback_model,
    )
    time.sleep(1.5)

    # 5. SEO Agent
    seo, key_idx = _call_groq(
        system_prompt="You are an SEO Agent. Generate an SEO title (<=65 chars), meta description (140-160 chars), keywords, and suggested H2/H3 headings.",
        user_prompt=f"Topic: {topic}\nArticle:\n{final_article[:2200]}",
        keys=keys,
        start_key_idx=key_idx,
        primary_model=primary_model,
        fallback_model=fallback_model,
    )

    return {
        "topic": topic,
        "audience": audience,
        "research": research,
        "strategy": strategy,
        "draft": draft,
        "final_article": final_article,
        "seo": seo,
    }


# FastAPI app (keeps existing endpoints & tests working)
app = FastAPI(title="AI-Powered Research & Content Creation Crew", version="1.0.0")

if STATIC_DIR.exists():
    try:
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    except Exception:
        pass


class ContentRequest(BaseModel):
    topic: str = Field(..., min_length=2, max_length=200)
    audience: str = Field(default="General Tech & Business Readers", min_length=2, max_length=120)


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok"}


@app.get("/")
def serve_ui():
    for candidate in (TEMPLATES_DIR / "index.html", STATIC_DIR / "index.html"):
        if candidate.exists():
            return FileResponse(str(candidate))
    return {"message": "Content Crew API is running. Send POST /api/generate with {'topic': '...'}"}


@app.post("/api/generate")
def generate_content(payload: ContentRequest) -> dict:
    try:
        result = run_content_crew(topic=payload.topic.strip(), audience=payload.audience.strip())
        report_md = build_final_report(result)
        safe_slug = "".join(c.lower() if c.isalnum() else "-" for c in payload.topic.strip()).strip("-")[:50] or "report"
        report_path = REPORTS_DIR / f"{safe_slug}.md"
        try:
            report_path.write_text(report_md, encoding="utf-8")
        except Exception:
            pass
        return {
            **result,
            "report_markdown": report_md,
            "report_file": str(report_path.name),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}") from exc


@app.get("/api/reports/{filename}", response_class=PlainTextResponse)
def download_report(filename: str) -> str:
    safe_name = Path(filename).name
    target = REPORTS_DIR / safe_name
    if not target.exists() or target.suffix != ".md":
        raise HTTPException(status_code=404, detail="Report not found")
    return target.read_text(encoding="utf-8")


def _is_streamlit_runtime() -> bool:
    if "uvicorn" in " ".join(sys.argv).lower() or "pytest" in " ".join(sys.argv).lower():
        return False
    try:
        from streamlit import runtime

        if runtime.exists():
            return True
    except Exception:
        pass
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        if get_script_run_ctx() is not None:
            return True
    except Exception:
        pass
    argv0 = os.path.basename(sys.argv[0]).lower() if sys.argv else ""
    return "streamlit" in argv0


def render_streamlit_ui() -> None:
    import streamlit as st

    try:
        st.set_page_config(page_title="AI Research & Content Creation Crew", layout="wide")
    except Exception:
        pass

    try:
        st.title("AI-Powered Research & Content Creation Crew")
        st.caption("5 Agents: Research • Content Strategist • Content Writer • Editor & Fact-Checker • SEO")

        topic = st.text_input("Topic", value="Impact of Artificial Intelligence in Healthcare")
        audience = st.text_input("Target Audience", value="Healthcare & Tech Decision Makers")

        if st.button("Generate Report", type="primary"):
            if not topic.strip():
                st.warning("Please enter a topic.")
                return
            with st.spinner("Running 5 agents with 2-key rotation..."):
                result = run_content_crew(topic=topic.strip(), audience=audience.strip())
                report_md = build_final_report(result)
                st.success("Report generated successfully.")
                st.download_button(
                    label="Download Final Markdown Report",
                    data=report_md,
                    file_name="research_content_report.md",
                    mime="text/markdown",
                )
                st.markdown(report_md)
    except Exception as exc:
        st.error("App error occurred:")
        st.exception(exc)


if _is_streamlit_runtime():
    render_streamlit_ui()
