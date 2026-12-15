from fastapi.testclient import TestClient
import main
from main import app, build_final_report
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_build_final_report():
    sample = {
        "topic": "AI in Healthcare",
        "audience": "Clinicians",
        "research": "Key findings here.",
        "strategy": "Outline here.",
        "final_article": "Article content here.",
        "seo": "SEO tags here.",
    }
    report = build_final_report(sample)
    assert "# Research & Content Report: AI in Healthcare" in report
    assert "Article content here." in report


def test_generate_endpoint_mocked(monkeypatch):
    def fake_run_crew(topic: str, audience: str):
        return {
            "topic": topic,
            "audience": audience,
            "research": "Mock research",
            "strategy": "Mock strategy",
            "draft": "Mock draft",
            "final_article": "Mock final article",
            "seo": "Mock SEO",
        }

    monkeypatch.setattr(main, "run_content_crew", fake_run_crew)
    response = client.post(
        "/api/generate",
        json={"topic": "Impact of Artificial Intelligence in Healthcare", "audience": "Tech Readers"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["final_article"] == "Mock final article"
    assert data["report_file"].endswith(".md")
