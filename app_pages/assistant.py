from __future__ import annotations

import streamlit as st

from kiln.assistant.chat import answer
from kiln.config import get_settings
from kiln.ui.common import require_run

run = require_run()
st.title("Research assistant", anchor=False)
llm = bool(get_settings().anthropic_api_key)
st.caption(
    ("Claude, restricted to tools that return Kiln records, literature from OpenAlex/Crossref and similarity search. It must cite candidate IDs and DOIs from tool output."
     if llm else "Rule-based mode (no `ANTHROPIC_API_KEY`): answers explain / compare / literature / similar / missing / report questions from run data.")
    + f" Grounded in run `{run.id}` ({run.spec.profile.name})."
)

suggest = st.pills("Try", [
    f"Why is {run.ranked()[0].formula} ranked first?",
    f"Compare {run.ranked()[0].formula} and {run.ranked()[1].formula}" if len(run.candidates) > 1 else "report",
    f"Literature on {run.ranked()[0].formula}",
    "What information is missing?",
    "report",
], selection_mode="single", key="assistant_suggest")

history = st.session_state.setdefault("chat", [])
for msg in history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])

prompt = st.chat_input("Ask about this screening run…")
if suggest and st.session_state.get("_last_suggest") != suggest:
    st.session_state["_last_suggest"] = suggest
    prompt = prompt or suggest
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking with run data…"):
            reply = answer(run, prompt, [{"role": m["role"], "content": m["content"]} for m in history[-8:]])
        st.markdown(reply.text)
        meta = f"{reply.mode} mode" + (f" · tools: {', '.join(reply.tools_used)}" if reply.tools_used else "")
        st.caption(meta)
    history += [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply.text, "meta": meta}]
