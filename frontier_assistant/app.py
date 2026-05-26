"""
Frontier AI Assistant — GPT-4o via OpenAI API
Streamlit-based chat interface with multi-turn conversation memory.
"""

import streamlit as st
from openai import OpenAI
import os
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = "gpt-4o"

SYSTEM_PROMPT = (
    "You are a helpful, harmless, and honest personal assistant. "
    "Answer the user's questions clearly and concisely. "
    "If you don't know something, say so rather than making things up."
)

# ---------------------------------------------------------------------------
# Streamlit Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Frontier Assistant (GPT-4o)",
    page_icon="🚀",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🚀 Frontier Assistant")
    st.markdown(f"**Model:** `{MODEL}`")
    st.markdown("**Provider:** OpenAI")
    st.divider()
    st.markdown(
        "This assistant uses GPT-4o via the OpenAI API. "
        "It maintains full conversation history for multi-turn context."
    )
    st.divider()
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------------
st.title("🚀 Frontier Assistant")
st.caption("Powered by GPT-4o · Multi-turn conversation with memory")

# ---------------------------------------------------------------------------
# Session State — Conversation Memory
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------------------------------------------------
# Display Chat History
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------------------------------------------------------------------
# Handle User Input
# ---------------------------------------------------------------------------
if prompt := st.chat_input("Ask me anything..."):
    # Validate API key
    if not OPENAI_API_KEY:
        st.error(
            "❌ OpenAI API key not found. "
            "Please set `OPENAI_API_KEY` in your `.env` file."
        )
        st.stop()

    # Append user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Build the full messages list with system prompt
    api_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]

    # Call OpenAI API with streaming
    with st.chat_message("assistant"):
        try:
            client = OpenAI(api_key=OPENAI_API_KEY)
            stream = client.chat.completions.create(
                model=MODEL,
                messages=api_messages,
                stream=True,
                temperature=0.7,
                max_tokens=1024,
            )

            # Stream response tokens
            response_text = st.write_stream(stream)

        except Exception as e:
            response_text = f"⚠️ Error calling OpenAI API: {str(e)}"
            st.error(response_text)

    # Append assistant response to history
    st.session_state.messages.append(
        {"role": "assistant", "content": response_text}
    )
