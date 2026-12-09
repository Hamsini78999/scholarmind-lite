"""Mini evaluation: does the Verifier loop improve answer faithfulness?

Runs each question through the system and records whether the FIRST draft
passed verification vs. the FINAL answer. Results are saved to results.csv.
"""
import csv
import time

from agents import build_graph, unique_sources

QUESTIONS = [
    "How do recent methods reduce hallucination in large language models?",
    "What are the main approaches to retrieval-augmented generation?",
    "How is LoRA used for parameter-efficient fine-tuning?",
]

graph = build_graph()
rows = []
for i, q in enumerate(QUESTIONS, 1):
    start = time.time()
    s = graph.invoke({"question": q})
    rows.append({
        "question": q,
        "first_draft_passed": s.get("first_pass"),
        "final_passed": not s.get("issues"),
        "verifier_runs": s.get("revisions"),
        "sources": len(unique_sources(s.get("papers", []))),
        "seconds": round(time.time() - start, 1),
    })
    print(f"[{i}/{len(QUESTIONS)}] {rows[-1]}")
    time.sleep(15)  # stay under free-tier rate limits

with open("results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

n = len(rows)
first = sum(bool(r["first_draft_passed"]) for r in rows)
final = sum(r["final_passed"] for r in rows)
avg_t = sum(r["seconds"] for r in rows) / n
print("\n===== Summary =====")
print(f"First-draft verification pass rate: {first}/{n} ({first / n:.0%})")
print(f"Final answer verification pass rate: {final}/{n} ({final / n:.0%})")
print(f"Average time per question: {avg_t:.1f}s")
