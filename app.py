import streamlit as st

from agent import run_agent

st.set_page_config(
    page_title="AI Tool-Calling Agent",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #FFFFFF;
        color: #18181B;
        font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 980px;
    }
    section[data-testid="stSidebar"] {
        background-color: #F4F4F5;
        border-right: 1px solid #E4E4E7;
    }
    .page-header {
        border-bottom: 1px solid #E4E4E7;
        padding-bottom: 1rem;
        margin-bottom: 1.5rem;
    }
    .page-kicker {
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #52525B;
        margin-bottom: 0.25rem;
    }
    .page-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #18181B;
        margin: 0;
        line-height: 1.2;
    }
    .page-subtitle {
        font-size: 0.94rem;
        color: #52525B;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .stat-box {
        background-color: #F4F4F5;
        border: 1px solid #E4E4E7;
        border-radius: 6px;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.75rem;
    }
    .stat-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #71717A;
    }
    .stat-value {
        font-size: 1.25rem;
        font-weight: 700;
        color: #18181B;
        margin-top: 0.15rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

total_steps = sum(len(m.get("trace", [])) for m in st.session_state.messages)

with st.sidebar:
    st.subheader("Agent Configuration")
    model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"], index=0)
    max_steps = st.slider("Max Tool Steps", min_value=1, max_value=8, value=4)
    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Session Telemetry")
    st.markdown(
        f'<div class="stat-box"><div class="stat-label">Messages</div><div class="stat-value">{len(st.session_state.messages)}</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="stat-box"><div class="stat-label">Tool Calls Executed</div><div class="stat-value">{total_steps}</div></div>',
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="page-header">
        <div class="page-kicker">Autonomous Tool Runner</div>
        <h1 class="page-title">AI Tool-Calling Agent</h1>
        <p class="page-subtitle">Execute multi-step reasoning tasks with inspectable tool-call traces and structured outputs.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not st.session_state.messages:
    st.info("Enter a prompt below to run the agent. Every tool invocation and response is recorded in an expandable trace.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("trace"):
            with st.expander(f"Tool Trace ({len(msg['trace'])} steps)", expanded=False):
                for idx, step in enumerate(msg["trace"], start=1):
                    tool_name = step.get("tool", "unknown_tool")
                    st.markdown(f"**Step {idx}: `{tool_name}`**")
                    st.json({"arguments": step.get("arguments"), "result": step.get("result")})

prompt = st.chat_input("Ask a question or assign a multi-step task...")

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
            with st.spinner("Running agent..."):
                reply, trace = run_agent(
                    user_message=prompt,
                    chat_history=history,
                    model=model,
                    max_steps=max_steps,
                )
            st.markdown(reply)
            if trace:
                with st.expander(f"Tool Trace ({len(trace)} steps)", expanded=False):
                    for idx, step in enumerate(trace, start=1):
                        tool_name = step.get("tool", "unknown_tool")
                        st.markdown(f"**Step {idx}: `{tool_name}`**")
                        st.json({"arguments": step.get("arguments"), "result": step.get("result")})
            st.session_state.messages.append(
                {"role": "assistant", "content": reply, "trace": trace}
            )
        except Exception as exc:
            st.error(f"Agent execution failed: {exc}")
