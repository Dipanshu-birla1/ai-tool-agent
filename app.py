import streamlit as st
from openai import OpenAIError

from agent import run_agent

st.set_page_config(page_title="AI Tool Agent", layout="centered")

st.markdown(
    """
    <style>
    header[data-testid="stHeader"] {display: none;}
    div[data-testid="stToolbar"] {display: none;}
    footer {display: none;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("AI Tool Agent")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"], index=0)
    max_steps = st.slider("Max steps", min_value=1, max_value=5, value=4)
    if st.button("Clear", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("trace"):
            with st.expander("Tool Trace"):
                for idx, step in enumerate(msg["trace"], start=1):
                    st.markdown(f"**Step {idx}: `{step['tool']}`**")
                    st.json({"arguments": step["arguments"], "result": step["result"]})

prompt = st.chat_input("Ask a question or give a task...")

if prompt:
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                reply, trace = run_agent(
                    user_message=prompt,
                    chat_history=history,
                    model=model,
                    max_steps=max_steps,
                )
            st.markdown(reply)
            if trace:
                with st.expander("Tool Trace"):
                    for idx, step in enumerate(trace, start=1):
                        st.markdown(f"**Step {idx}: `{step['tool']}`**")
                        st.json({"arguments": step["arguments"], "result": step["result"]})
            st.session_state.messages.append(
                {"role": "assistant", "content": reply, "trace": trace}
            )
        except ValueError as exc:
            st.error(str(exc))
        except OpenAIError as exc:
            st.error(f"OpenAI API error: {exc}")
        except Exception as exc:
            st.error(f"Unexpected error: {exc}")
