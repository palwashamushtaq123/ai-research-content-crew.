import os
from dotenv import load_dotenv
from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import tool

load_dotenv()


def _search_ddg(query: str, max_results: int = 5) -> list[dict]:
    """Search using ddgs or fallback to duckduckgo_search."""
    try:
        from ddgs import DDGS  # type: ignore
    except ImportError:
        from duckduckgo_search import DDGS  # type: ignore

    with DDGS() as ddgs:
        return list(ddgs.text(query, max_results=max_results))


@tool("Web Research Tool")
def web_search_tool(query: str) -> str:
    """Search the web for recent facts, statistics, trends, and articles on a topic."""
    try:
        results = _search_ddg(query, max_results=5)
        if not results:
            return f"No web results found for: {query}"

        formatted = []
        for idx, item in enumerate(results, start=1):
            title = item.get("title", "No Title")
            url = item.get("href", "No URL")
            body = item.get("body", "")
            formatted.append(f"[{idx}] {title}\nURL: {url}\nSummary: {body}")
        return "\n\n".join(formatted)
    except Exception as exc:
        return f"Search fallback note: Live search unavailable ({exc}). Rely on domain knowledge and clearly note where verification is needed."


def build_llm() -> LLM:
    """Initialize CrewAI LLM pointing to Groq using openai/gpt-oss-20b."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model_name = os.getenv("GROQ_MODEL", "groq/openai/gpt-oss-20b").strip()

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Add it to your .env file.")

    # Ensure LiteLLM routes to Groq
    if not model_name.startswith("groq/"):
        model_name = f"groq/{model_name}"

    return LLM(
        model=model_name,
        api_key=api_key,
        temperature=0.4,
    )


def run_content_crew(topic: str, audience: str = "General Tech & Business Readers") -> dict:
    """Execute the 5-agent research and content creation pipeline for a given topic."""
    llm = build_llm()

    # 1. Research Agent
    researcher = Agent(
        role="Senior Topic Researcher",
        goal=f"Gather accurate, current information, key statistics, real-world use cases, and source links on '{topic}'.",
        backstory="You are a thorough researcher who extracts verified facts, practical examples, and key findings without fluff.",
        tools=[web_search_tool],
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    # 2. Content Strategist Agent
    strategist = Agent(
        role="Content Strategist",
        goal=f"Define the target audience ({audience}), angle, and a logical section-by-section outline based on research.",
        backstory="You turn raw research into clear editorial blueprints with strong structure and reader value.",
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    # 3. Content Writer Agent
    writer = Agent(
        role="Technical & Editorial Writer",
        goal="Write a clear, engaging, well-structured article following the strategist's outline and researcher's findings.",
        backstory="You write crisp, readable articles with practical examples, clean headings, and zero filler.",
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    # 4. Editor & Fact-Checker Agent
    editor = Agent(
        role="Editor & Fact-Checker",
        goal="Improve clarity, grammar, and flow while checking claims against the research notes and flagging unverified points.",
        backstory="You are a strict editor who catches contradictions, vague claims, grammar slip-ups, and formatting issues.",
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    # 5. SEO Agent
    seo_specialist = Agent(
        role="SEO Specialist",
        goal="Create an SEO title, meta description, target keywords, and suggested H2/H3 headings for the edited article.",
        backstory="You optimize content for search intent and readability while keeping metadata natural and accurate.",
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    # Tasks
    research_task = Task(
        description=(
            f"Research the topic: '{topic}'. Use the Web Research Tool to find key trends, "
            "benefits, challenges/risks, real-world examples, and source URLs. "
            "Output a structured bullet list of Key Findings and Sources."
        ),
        expected_output="Structured research brief with key findings, examples, and source URLs.",
        agent=researcher,
    )

    strategy_task = Task(
        description=(
            f"Using the research findings for '{topic}' and target audience '{audience}', "
            "create a clear content strategy: audience profile, core takeaway, and a numbered section outline."
        ),
        expected_output="Target audience summary, core angle, and structured article outline.",
        agent=strategist,
        context=[research_task],
    )

    writing_task = Task(
        description=(
            f"Write a complete, polished Markdown article on '{topic}' following the strategist's outline "
            "and integrating insights from the research task. Include an intro, clear sections, and a concise conclusion."
        ),
        expected_output="Complete Markdown article draft.",
        agent=writer,
        context=[research_task, strategy_task],
    )

    editing_task = Task(
        description=(
            "Review the draft article for clarity, grammar, tone consistency, and factual alignment with the research brief. "
            "Return the polished final article followed by a short 'Fact-Check & Editorial Notes' section."
        ),
        expected_output="Edited final article plus a Fact-Check & Editorial Notes summary.",
        agent=editor,
        context=[research_task, writing_task],
    )

    seo_task = Task(
        description=(
            f"Based on the edited article about '{topic}', generate:\n"
            "1. SEO Title (under 65 characters)\n"
            "2. Meta Description (140-160 characters)\n"
            "3. Primary & Secondary Keywords (comma-separated)\n"
            "4. Suggested Headings (H2/H3 list)"
        ),
        expected_output="SEO package with title, meta description, keywords, and suggested headings.",
        agent=seo_specialist,
        context=[editing_task],
    )

    crew = Crew(
        agents=[researcher, strategist, writer, editor, seo_specialist],
        tasks=[research_task, strategy_task, writing_task, editing_task, seo_task],
        process=Process.sequential,
        verbose=False,
    )

    result = crew.kickoff(inputs={"topic": topic, "audience": audience})

    return {
        "topic": topic,
        "audience": audience,
        "research": research_task.output.raw if research_task.output else "",
        "strategy": strategy_task.output.raw if strategy_task.output else "",
        "draft": writing_task.output.raw if writing_task.output else "",
        "final_article": editing_task.output.raw if editing_task.output else str(result),
        "seo": seo_task.output.raw if seo_task.output else "",
    }


if __name__ == "__main__":
    output = run_content_crew("Impact of Artificial Intelligence in Healthcare")
    print("=== FINAL ARTICLE ===\n")
    print(output["final_article"])
    print("\n=== SEO PACKAGE ===\n")
    print(output["seo"])
