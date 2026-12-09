import streamlit as st

from agents import build_graph, unique_sources

st.set_page_config(page_title="ScholarMind Lite", page_icon="📚")
st.title("📚 ScholarMind Lite")
st.caption("Multi-agent research assistant: Planner → 3 parallel Researchers (arXiv) → Writer → Verifier")

question = st.text_input("Ask a research question",
                         placeholder="How do recent methods reduce hallucination in LLMs?")

if st.button("Research", type="primary") and question:
    graph = build_graph()
    state, shown = {}, 0
    with st.status("Agents working...", expanded=True) as status:
        for state in graph.stream({"question": question}, stream_mode="values"):
            logs = state.get("log", [])
            for line in logs[shown:]:
                st.write(line)
            shown = len(logs)
        status.update(label="Done", state="complete", expanded=False)

    st.subheader("Answer")
    st.markdown(state.get("draft", "No answer produced."))

    if state.get("issues"):
        st.warning("The Verifier still flagged these points:\n\n- " + "\n- ".join(state["issues"]))
    else:
        st.success(f"All claims verified (verifier runs: {state.get('revisions', 0)})")

    st.subheader("Sources")
    for i, p in enumerate(unique_sources(state.get("papers", [])), 1):
        st.markdown(f"[{i}] [{p['title']}]({p['url']}) ({p['year']})")
