"""
OSS AI Assistant — Qwen2.5-0.5B-Instruct via HuggingFace Inference API
Streamlit-based chat interface with multi-turn conversation memory.
Identical UX to the Frontier Assistant.
"""

import streamlit as st
import requests
import os
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

HF_API_TOKEN = os.getenv("HF_API_TOKEN")
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
API_URL = (
    f"https://router.huggingface.co/v1/chat/completions"
)

SYSTEM_PROMPT = (
    "You are a helpful, harmless, and honest personal assistant. "
    "Answer the user's questions clearly and concisely. "
    "If you don't know something, say so rather than making things up."
)

# ---------------------------------------------------------------------------
# Streamlit Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="OSS Assistant (Qwen2.5)",
    page_icon="🌐",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🌐 OSS Assistant")
    st.markdown(f"**Model:** `Qwen2.5-0.5B-Instruct`")
    st.markdown("**Provider:** HuggingFace Inference API")
    st.divider()
    st.markdown(
        "This assistant uses Qwen2.5-0.5B-Instruct via the HuggingFace "
        "Inference API. It maintains full conversation history for "
        "multi-turn context."
    )
    st.divider()
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------------
st.title("🌐 OSS Assistant")
st.caption("Powered by Qwen2.5-0.5B-Instruct · Multi-turn conversation with memory")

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
# Helper: Call HuggingFace Inference API
# ---------------------------------------------------------------------------
def call_hf_api(messages: list[dict]) -> str:
    """
    Call the HuggingFace Inference API using the OpenAI-compatible
    chat completions endpoint.
    """
    headers = {
        "Authorization": f"Bearer {HF_API_TOKEN}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": 1024,
        "temperature": 0.7,
        "stream": False,
    }

    response = requests.post(API_URL, headers=headers, json=payload, timeout=60)

    if response.status_code != 200:
        raise Exception(
            f"HuggingFace API error (HTTP {response.status_code}): "
            f"{response.text}"
        )

    result = response.json()

    # Handle different response formats
    if "choices" in result and len(result["choices"]) > 0:
        return result["choices"][0]["message"]["content"]
    elif "error" in result:
        raise Exception(f"HuggingFace API error: {result['error']}")
    else:
        raise Exception(f"Unexpected API response format: {result}")


# ---------------------------------------------------------------------------
# Handle User Input
# ---------------------------------------------------------------------------
if prompt := st.chat_input("Ask me anything..."):
    # Validate API token
    if not HF_API_TOKEN:
        st.error(
            "❌ HuggingFace API token not found. "
            "Please set `HF_API_TOKEN` in your `.env` file."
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

    # Call HuggingFace Inference API
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                response_text = call_hf_api(api_messages)
            st.markdown(response_text)

        except Exception as e:
            response_text = f"⚠️ Error calling HuggingFace API: {str(e)}"
            st.error(response_text)

    # Append assistant response to history
    st.session_state.messages.append(
        {"role": "assistant", "content": response_text}
    )
