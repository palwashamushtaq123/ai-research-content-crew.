import os
import time
from dotenv import load_dotenv
from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import tool

load_dotenv()


def _search_ddg(query: str, max_results: int = 4) -> list[dict]:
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
        results = _search_ddg(query, max_results=4)
        if not results:
            return f"No web results found for: {query}"

        formatted = []
        for idx, item in enumerate(results, start=1):
            title = item.get("title", "No Title")
            url = item.get("href", "No URL")
            body = (item.get("body", "") or "")[:240]
            formatted.append(f"[{idx}] {title}\nURL: {url}\nSummary: {body}")
        return "\n\n".join(formatted)
    except Exception as exc:
        return f"Search fallback note: Live search unavailable ({exc}). Rely on domain knowledge and clearly note where verification is needed."


def get_groq_keys() -> list[str]:
    """Collect configured Groq API keys in priority order without duplicates."""
    raw_keys = [
        os.getenv("GROQ_API_KEY_1", "").strip(),
        os.getenv("GROQ_API_KEY_2", "").strip(),
        os.getenv("GROQ_API_KEY", "").strip(),
    ]
    keys: list[str] = []
    for k in raw_keys:
        if k and k not in keys:
            keys.append(k)

    if not keys:
        raise ValueError("No Groq API key found. Set GROQ_API_KEY_1 and GROQ_API_KEY_2 in .env.")
    return keys


def normalize_model(model_name: str) -> str:
    """Ensure LiteLLM model string has the groq/ prefix."""
    clean = model_name.strip()
    return clean if clean.startswith("groq/") else f"groq/{clean}"


def build_llm(api_key: str, model_name: str | None = None) -> LLM:
    """Create a CrewAI LLM instance for a given Groq API key."""
    chosen_model = normalize_model(model_name or os.getenv("GROQ_MODEL", "groq/openai/gpt-oss-20b"))
    os.environ["GROQ_API_KEY"] = api_key
    return LLM(
        model=chosen_model,
        api_key=api_key,
        temperature=0.35,
        max_tokens=1400,
    )


def _is_retryable_error(exc: Exception) -> bool:
    """Detect rate limits (429 / TPM) or temporary service spikes (503)."""
    msg = str(exc).lower()
    retry_tokens = ["ratelimit", "rate limit", "429", "tokens per minute", "tpm", "503", "service unavailable", "over capacity"]
    return any(token in msg for token in retry_tokens)


def _create_agents(llm: LLM, topic: str, audience: str) -> tuple[Agent, Agent, Agent, Agent, Agent]:
    """Build the 5 CrewAI agents with concise instructions to stay within TPM limits."""
    researcher = Agent(
        role="Senior Topic Researcher",
        goal=f"Collect concise, accurate findings, key stats, and sources on '{topic}'.",
        backstory="You extract high-signal facts and real-world use cases concisely.",
        tools=[web_search_tool],
        llm=llm,
        verbose=False,
        allow_delegation=False,
        max_iter=2,
    )

    strategist = Agent(
        role="Content Strategist",
        goal=f"Define audience ({audience}), angle, and a crisp section outline.",
        backstory="You create clear, structured editorial outlines without fluff.",
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    writer = Agent(
        role="Technical & Editorial Writer",
        goal="Write a clear, well-structured Markdown article following the outline and research.",
        backstory="You write sharp, practical articles with clean headings and zero filler.",
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    editor = Agent(
        role="Editor & Fact-Checker",
        goal="Polish clarity, grammar, and alignment with research notes; flag unverified points.",
        backstory="You catch inconsistencies, grammar errors, and unsupported claims.",
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    seo_specialist = Agent(
        role="SEO Specialist",
        goal="Generate SEO title, meta description, keywords, and suggested H2/H3 headings.",
        backstory="You craft search-friendly metadata concisely.",
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    return researcher, strategist, writer, editor, seo_specialist


def _run_single_task(
    agent: Agent,
    llm: LLM,
    description: str,
    expected_output: str,
    keys: list[str],
    start_key_idx: int,
    context_outputs: list[str] | None = None,
) -> tuple[str, int]:
    """Run one task with automatic rotation across Groq API keys and fallback model on rate limits."""
    primary_model = normalize_model(os.getenv("GROQ_MODEL", "groq/openai/gpt-oss-20b"))
    fallback_model = normalize_model(os.getenv("GROQ_FALLBACK_MODEL", "groq/llama-3.3-70b-versatile"))

    context_block = ""
    if context_outputs:
        trimmed_ctx = "\n\n---\n\n".join(out[:1800] for out in context_outputs if out)
        context_block = f"\n\nContext from previous steps:\n{trimmed_ctx}"

    full_description = f"{description}{context_block}"

    attempts: list[tuple[str, str]] = []
    for offset in range(len(keys)):
        idx = (start_key_idx + offset) % len(keys)
        attempts.append((keys[idx], primary_model))

    # Add fallback model pass across keys if primary model hits rate limit
    if fallback_model != primary_model:
        for offset in range(len(keys)):
            idx = (start_key_idx + offset) % len(keys)
            attempts.append((keys[idx], fallback_model))

    last_error: Exception | None = None
    for attempt_num, (api_key, model_str) in enumerate(attempts):
        active_llm = build_llm(api_key=api_key, model_name=model_str) if attempt_num > 0 else llm
        agent.llm = active_llm

        task = Task(
            description=full_description,
            expected_output=expected_output,
            agent=agent,
        )

        crew = Crew(
            agents=[agent],
            tasks=[task],
            process=Process.sequential,
            verbose=False,
        )

        try:
            output = crew.kickoff()
            active_key_idx = keys.index(api_key)
            return (task.output.raw if task.output else str(output)), active_key_idx
        except Exception as exc:
            last_error = exc
            if _is_retryable_error(exc):
                time.sleep(2.5)
                continue
            raise

    raise last_error if last_error else RuntimeError("Task failed across all configured Groq API keys.")


def run_content_crew(topic: str, audience: str = "General Tech & Business Readers") -> dict:
    """Execute the 5-agent pipeline using 2 rotating Groq API keys and per-step pacing."""
    keys = get_groq_keys()
    key_idx = 0
    initial_llm = build_llm(api_key=keys[key_idx])

    researcher, strategist, writer, editor, seo_specialist = _create_agents(
        llm=initial_llm,
        topic=topic,
        audience=audience,
    )

    research_raw, key_idx = _run_single_task(
        agent=researcher,
        llm=initial_llm,
        description=(
            f"Research '{topic}' using Web Research Tool (at most 1-2 searches). "
            "Return concise bullet points: Key Findings, Real-World Examples, Challenges, and Source URLs."
        ),
        expected_output="Concise research brief with key findings, examples, challenges, and URLs.",
        keys=keys,
        start_key_idx=key_idx,
    )
    time.sleep(2.0)

    strategy_raw, key_idx = _run_single_task(
        agent=strategist,
        llm=build_llm(api_key=keys[key_idx]),
        description=(
            f"For topic '{topic}' and audience '{audience}', create a concise strategy: "
            "Audience Profile, Core Takeaway, and a 4-5 section numbered outline."
        ),
        expected_output="Audience summary, core takeaway, and numbered article outline.",
        keys=keys,
        start_key_idx=key_idx,
        context_outputs=[research_raw],
    )
    time.sleep(2.0)

    draft_raw, key_idx = _run_single_task(
        agent=writer,
        llm=build_llm(api_key=keys[key_idx]),
        description=(
            f"Write a clear, structured Markdown article on '{topic}' (around 500-700 words) "
            "following the outline and integrating research points. Include intro, sections, and conclusion."
        ),
        expected_output="Structured Markdown article draft.",
        keys=keys,
        start_key_idx=key_idx,
        context_outputs=[research_raw, strategy_raw],
    )
    time.sleep(2.0)

    final_article_raw, key_idx = _run_single_task(
        agent=editor,
        llm=build_llm(api_key=keys[key_idx]),
        description=(
            "Review and refine the draft for clarity, grammar, and alignment with research notes. "
            "Output the polished article followed by a brief 'Fact-Check & Editorial Notes' section."
        ),
        expected_output="Polished article plus Fact-Check & Editorial Notes.",
        keys=keys,
        start_key_idx=key_idx,
        context_outputs=[research_raw, draft_raw],
    )
    time.sleep(2.0)

    seo_raw, key_idx = _run_single_task(
        agent=seo_specialist,
        llm=build_llm(api_key=keys[key_idx]),
        description=(
            f"Based on the article about '{topic}', provide:\n"
            "1. SEO Title (<= 65 chars)\n"
            "2. Meta Description (140-160 chars)\n"
            "3. Keywords (comma-separated)\n"
            "4. Suggested Headings (H2/H3 list)"
        ),
        expected_output="SEO title, meta description, keywords, and suggested headings.",
        keys=keys,
        start_key_idx=key_idx,
        context_outputs=[final_article_raw],
    )

    return {
        "topic": topic,
        "audience": audience,
        "research": research_raw,
        "strategy": strategy_raw,
        "draft": draft_raw,
        "final_article": final_article_raw,
        "seo": seo_raw,
    }


if __name__ == "__main__":
    output = run_content_crew("Impact of Artificial Intelligence in Healthcare")
    print("=== FINAL ARTICLE ===\n")
    print(output["final_article"])
    print("\n=== SEO PACKAGE ===\n")
    print(output["seo"])
