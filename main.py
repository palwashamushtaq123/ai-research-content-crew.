from datetime import datetime, timezone
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from crew import run_content_crew

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"
REPORTS_DIR = BASE_DIR / "outputs"
REPORTS_DIR.mkdir(exist_ok=True)

app = FastAPI(
    title="AI-Powered Research & Content Creation Crew",
    version="1.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ContentRequest(BaseModel):
    topic: str = Field(..., min_length=2, max_length=200)
    audience: str = Field(default="General Tech & Business Readers", min_length=2, max_length=120)


def build_final_report(result: dict) -> str:
    """Combine agent outputs into a structured Markdown report."""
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


@app.get("/health")
def health_check() -> dict:
    """Health check endpoint for CI/CD and uptime probes."""
    return {"status": "ok"}


@app.get("/")
def serve_ui():
    """Serve the web interface."""
    candidates = [
        TEMPLATES_DIR / "index.html",
        STATIC_DIR / "index.html",
    ]
    for path in candidates:
        if path.exists():
            return FileResponse(str(path))
    return {"message": "Content Crew API is running. Send POST /api/generate with {'topic': '...'}"}


@app.post("/api/generate")
def generate_content(payload: ContentRequest) -> dict:
    """Run the 5-agent pipeline and save a Markdown report."""
    try:
        result = run_content_crew(topic=payload.topic.strip(), audience=payload.audience.strip())
        report_md = build_final_report(result)
        safe_slug = "".join(c.lower() if c.isalnum() else "-" for c in payload.topic.strip()).strip("-")[:50] or "report"
        report_path = REPORTS_DIR / f"{safe_slug}.md"
        report_path.write_text(report_md, encoding="utf-8")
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
    """Return a generated Markdown report by filename."""
    safe_name = Path(filename).name
    target = REPORTS_DIR / safe_name
    if not target.exists() or target.suffix != ".md":
        raise HTTPException(status_code=404, detail="Report not found")
    return target.read_text(encoding="utf-8")
