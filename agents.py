"""ScholarMind Lite - a multi-agent research assistant built with LangGraph.

Flow: Planner -> 3 parallel Researchers (arXiv) -> Writer -> Verifier
      (Verifier sends the draft back to the Writer if claims are unsupported)
"""
import operator
import os
from typing import Annotated, TypedDict

import arxiv
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

load_dotenv()

MODEL = os.getenv("MODEL", "gemini-2.5-flash")
MAX_REWRITES = 1          # how many times the Writer may fix its draft
PAPERS_PER_QUERY = 3      # papers fetched by each Researcher


def get_llm():
        return ChatGoogleGenerativeAI(model=MODEL, max_retries=1, timeout=90)


def _text(msg) -> str:
    """Return plain text from an LLM message (handles str or list-of-parts)."""
    c = msg.content
    if isinstance(c, str):
        return c
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)


# ---------- Structured outputs ----------
class Plan(BaseModel):
    sub_questions: list[str] = Field(description="Exactly 3 short arXiv search queries")


class Verdict(BaseModel):
    all_supported: bool = Field(description="True only if every sentence is supported by its cited source")
    issues: list[str] = Field(default_factory=list,
                              description="Each unsupported, uncited or wrongly cited claim, and why")


# ---------- Shared state ----------
class State(TypedDict, total=False):
    question: str
    sub_questions: list[str]
    papers: Annotated[list[dict], operator.add]   # parallel researchers append here
    draft: str
    issues: list[str]
    revisions: int                                # number of verifier runs
    first_pass: bool                              # did the FIRST draft pass verification?
    log: Annotated[list[str], operator.add]


def unique_sources(papers: list[dict]) -> list[dict]:
    seen, out = set(), []
    for p in papers:
        if p["url"] not in seen:
            seen.add(p["url"])
            out.append(p)
    return out


def _format_sources(sources: list[dict]) -> str:
    return "\n\n".join(f"[{i}] {p['title']} ({p['year']})\n{p['abstract']}"
                       for i, p in enumerate(sources, 1))


# ---------- Agents (nodes) ----------
def planner(state: State):
    plan = get_llm().with_structured_output(Plan).invoke(
        "Break this research question into exactly 3 short arXiv search queries "
        f"(3-6 words each), each covering a different angle.\nQuestion: {state['question']}"
    )
    qs = plan.sub_questions[:3]
    return {"sub_questions": qs, "revisions": 0, "log": [f"Planner -> sub-questions: {qs}"]}


def fan_out(state: State):
    # One Researcher per sub-question, run in parallel
    return [Send("researcher", {"query": q}) for q in state["sub_questions"]]


def researcher(payload: dict):
    q = payload["query"]
    try:
        client = arxiv.Client(num_retries=3)
        search = arxiv.Search(query=q, max_results=PAPERS_PER_QUERY,
                              sort_by=arxiv.SortCriterion.Relevance)
        papers = [{"title": r.title,
                   "url": r.entry_id,
                   "year": r.published.year,
                   "abstract": r.summary.replace("\n", " ")}
                  for r in client.results(search)]
    except Exception as e:  # arXiv sometimes rate-limits
        return {"papers": [], "log": [f"Researcher '{q}' -> failed: {e}"]}
    return {"papers": papers, "log": [f"Researcher '{q}' -> found {len(papers)} papers"]}


def writer(state: State):
    sources = unique_sources(state["papers"])
    feedback = ""
    if state.get("issues"):
        feedback = ("\n\nYour previous draft had these problems. Fix all of them:\n- "
                    + "\n- ".join(state["issues"])
                    + f"\n\nPrevious draft:\n{state['draft']}")
    prompt = f"""You are a research writer. Answer the question using ONLY the sources below.
Rules:
- Every factual sentence must end with a citation like [1] or [2][3].
- Do not state anything the cited abstract does not say.
- If the sources do not cover part of the question, say so.
- Keep it under 250 words.

Question: {state['question']}

Sources:
{_format_sources(sources)}{feedback}"""
    draft = _text(get_llm().invoke(prompt))
    return {"draft": draft, "log": [f"Writer -> draft v{state.get('revisions', 0) + 1}"]}


def verifier(state: State):
    sources = unique_sources(state["papers"])
    v = get_llm().with_structured_output(Verdict).invoke(f"""You are a strict fact-checker.
For each sentence in the ANSWER, check that the cited source(s) actually support it.
Flag: sentences with no citation, citations to the wrong source, and claims not stated in the cited abstract.

SOURCES:
{_format_sources(sources)}

ANSWER:
{state['draft']}""")
    issues = [] if v.all_supported else (v.issues or ["Verifier marked the answer unsupported"])
    out = {"issues": issues,
           "revisions": state["revisions"] + 1,
           "log": [f"Verifier -> {'PASS' if not issues else f'{len(issues)} issue(s) found'}"]}
    if state["revisions"] == 0:
        out["first_pass"] = not issues
    return out


def route_after_verify(state: State):
    if state["issues"] and state["revisions"] <= MAX_REWRITES:
        return "writer"
    return END


# ---------- Graph ----------
def build_graph():
    g = StateGraph(State)
    g.add_node("planner", planner)
    g.add_node("researcher", researcher)
    g.add_node("writer", writer)
    g.add_node("verifier", verifier)

    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", fan_out, ["researcher"])
    g.add_edge("researcher", "writer")
    g.add_edge("writer", "verifier")
    g.add_conditional_edges("verifier", route_after_verify, ["writer", END])
    return g.compile()


if __name__ == "__main__":
    question = input("Research question: ").strip()
    final = build_graph().invoke({"question": question})
    print("\n--- Agent log ---")
    print("\n".join(final["log"]))
    print("\n--- Answer ---\n" + final["draft"])
    print("\n--- Sources ---")
    for i, p in enumerate(unique_sources(final["papers"]), 1):
        print(f"[{i}] {p['title']} ({p['year']}) {p['url']}")
