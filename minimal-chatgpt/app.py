import uuid
from graph import build_graph, delete_session, list_sessions
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import Command
import streamlit as st

DB_PATH = "langgraph_memory.db"
SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are a helpful AI assistant. Use web_search for current events or"
        " live facts, and use send_email whenever the user asks to send an"
        " email."
    )
)

st.set_page_config(page_title="LangGraph Minimal ChatGPT", page_icon="💬")
st.title("💬 LangGraph Minimal ChatGPT")


@st.cache_resource
def get_graph():
    return build_graph(DB_PATH)


graph = get_graph()

# Ensure an active session_id exists
if "session_id" not in st.session_state:
    existing = list_sessions(DB_PATH)
    st.session_state.session_id = existing[0] if existing else "chat-1"

# --- Sidebar: New Session & All Saved Sessions ---
with st.sidebar:
    st.header("💬 Chats")

    if st.button("➕ New Session", type="primary", use_container_width=True):
        st.session_state.session_id = f"chat-{uuid.uuid4().hex[:6]}"
        st.session_state.ui_cleared = False
        st.rerun()

    st.divider()
    st.subheader("All Sessions")

    saved_sessions = list_sessions(DB_PATH)
    # Include the active session even if no message has been sent yet
    all_sessions = list(
        dict.fromkeys([st.session_state.session_id] + saved_sessions)
    )

    for sid in all_sessions:
        is_active = sid == st.session_state.session_id
        col_chat, col_del = st.columns([5, 1])

        with col_chat:
            label = f"▶ {sid}" if is_active else sid
            if st.button(
                label,
                key=f"select_{sid}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.session_id = sid
                st.session_state.ui_cleared = False
                st.rerun()

        with col_del:
            if st.button("🗑️", key=f"del_{sid}", help=f"Delete {sid}"):
                delete_session(sid, DB_PATH)
                if sid == st.session_state.session_id:
                    remaining = list_sessions(DB_PATH)
                    st.session_state.session_id = (
                        remaining[0]
                        if remaining
                        else f"chat-{uuid.uuid4().hex[:6]}"
                    )
                st.rerun()

    st.divider()
    if st.button("Clear Temporary UI View", use_container_width=True):
        st.session_state.ui_cleared = True
        st.success("UI cleared. SQLite checkpoint is still preserved.")

    if st.button("Reload from SQLite", use_container_width=True):
        st.session_state.ui_cleared = False
        st.rerun()

session_id = st.session_state.session_id
config = {"configurable": {"thread_id": session_id}}

# Load current state directly from SQLite checkpointer
snapshot = graph.get_state(config)
messages = snapshot.values.get("messages", []) if snapshot.values else []

# Check if graph is currently paused at a Human-in-the-Loop interrupt()
pending_interrupt = None
if snapshot.tasks:
    for task in snapshot.tasks:
        if task.interrupts:
            pending_interrupt = task.interrupts[0].value
            break

# --- Display Chat History ---
if not st.session_state.get("ui_cleared", False):
    for msg in messages:
        if isinstance(msg, HumanMessage):
            with st.chat_message("user"):
                st.markdown(msg.content)
        elif isinstance(msg, AIMessage) and msg.content:
            with st.chat_message("assistant"):
                st.markdown(msg.content)

# --- Human-in-the-Loop Approval Panel ---
if pending_interrupt and pending_interrupt.get("action") == "send_email":
    st.warning(
        "⏸️ **LangGraph Paused — Approval Required:** Review the email before"
        " sending."
    )
    with st.container(border=True):
        to_val = st.text_input("To", value=pending_interrupt.get("to", ""))
        subject_val = st.text_input(
            "Subject", value=pending_interrupt.get("subject", "")
        )
        body_val = st.text_area(
            "Body", value=pending_interrupt.get("body", ""), height=150
        )

        confirm = st.checkbox(
            "I have reviewed the recipient, subject, and body above.",
            key=f"confirm_{session_id}",
        )

        col1, col2 = st.columns(2)
        with col1:
            if st.button(
                "✅ Approve & Send",
                type="primary",
                use_container_width=True,
                disabled=not confirm,
            ):
                with st.spinner("Resuming graph & sending email..."):
                    graph.invoke(
                        Command(
                            resume={
                                "approved": True,
                                "to": to_val,
                                "subject": subject_val,
                                "body": body_val,
                            }
                        ),
                        config=config,
                    )
                st.rerun()

        with col2:
            if st.button("❌ Reject", use_container_width=True):
                with st.spinner("Cancelling email & resuming graph..."):
                    graph.invoke(
                        Command(resume={"approved": False}), config=config
                    )
                st.rerun()

# --- Chat Input (disabled while waiting for approval) ---
chat_disabled = pending_interrupt is not None
if user_input := st.chat_input("Ask anything...", disabled=chat_disabled):
    st.session_state.ui_cleared = False

    with st.chat_message("user"):
        st.markdown(user_input)

    # Prepend system prompt only on a brand-new thread
    input_messages = [HumanMessage(content=user_input)]
    if not messages:
        input_messages = [SYSTEM_PROMPT] + input_messages

    with st.spinner("Thinking..."):
        graph.invoke({"messages": input_messages}, config=config)

    st.rerun()
