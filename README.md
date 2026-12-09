# 📚 ScholarMind Lite: Multi-Agent Research Assistant

![Demo](demo.png)

A multi-agent LLM system built with **LangGraph** that answers research questions from arXiv papers, with citations checked by a **Verifier agent**.

## Architecture

```
User question
     │
[Planner] → splits into 3 search queries
     │
 ┌───┼───────────┐      (parallel fan-out with LangGraph Send API)
[Researcher 1] [Researcher 2] [Researcher 3]   → arXiv search tool
     │
[Writer] → cited answer using only retrieved abstracts
     │
[Verifier] → checks every claim against its cited source
     │   unsupported claims? → back to Writer with feedback (max 2 rewrites)
     ▼
Final answer + sources
```

## Features
- **Multi-agent orchestration** with shared typed state in LangGraph
- **Parallel agents**: three researchers run at the same time
- **Tool use**: live arXiv search
- **Self-correction loop**: the Verifier catches hallucinated or wrongly cited claims
- **Structured outputs** (Pydantic) for planning and verification
- **Evaluation script** comparing first-draft and final-answer faithfulness

## Run it
```bash
pip install -r requirements.txt
cp .env.example .env        # add your Gemini API key
python agents.py            # CLI
streamlit run app.py        # web UI
python eval.py              # evaluation
```

## Results
| Metric | Value |
|---|---|
| First-draft verification pass rate | 3/3 (100%) |
| Final answer verification pass rate | 3/3 (100%) |
| Avg. time per question | 24.0 s |

## Future work
Full-text PDF retrieval with a vector database, hybrid search with reranking, a LoRA fine-tuned verifier, and tools exposed as MCP servers.
