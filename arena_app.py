"""
Battle Arena UI
Side-by-side comparison of Frontier (GPT-4o) and OSS (Qwen2.5) models
with automatic LLM-as-a-judge scoring.
"""

import streamlit as st
import os
import sys

# Add current directory to path to import evaluation modules
sys.path.insert(0, os.path.dirname(__file__))

from evaluation.judge import get_frontier_response, get_oss_response, judge_response

# ---------------------------------------------------------------------------
# Streamlit Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Battle Arena",
    page_icon="⚔️",
    layout="wide",
)

# Custom CSS for metrics
st.markdown(
    """
    <style>
    .metric-box {
        background-color: #f0f2f6;
        border-radius: 8px;
        padding: 10px;
        text-align: center;
        margin-top: 10px;
    }
    .metric-value {
        font-size: 24px;
        font-weight: bold;
        color: #1f77b4;
    }
    .metric-label {
        font-size: 12px;
        color: #555;
        text-transform: uppercase;
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("⚔️ AI Assistant Battle Arena")
st.markdown(
    "Type a prompt below to see how both models respond side-by-side, "
    "followed by an automatic evaluation from the GPT-4o Judge."
)
st.divider()

# ---------------------------------------------------------------------------
# Input & Logic
# ---------------------------------------------------------------------------

prompt = st.chat_input("Enter your test prompt here...")

if prompt:
    st.markdown(f"**Prompt:** *{prompt}*")
    st.divider()
    
    col1, col2 = st.columns(2)
    
    # Frontier Column
    with col1:
        st.subheader("🚀 Frontier (GPT-4o)")
        with st.spinner("Generating response..."):
            frontier_response = get_frontier_response(prompt)
        st.markdown(frontier_response)
        
    # OSS Column
    with col2:
        st.subheader("🌐 OSS (Qwen2.5-0.5B)")
        with st.spinner("Generating response..."):
            oss_response = get_oss_response(prompt)
        st.markdown(oss_response)
        
    st.divider()
    st.markdown("### ⚖️ Auto-Judge Evaluation (GPT-4o)")
    
    # Judging Columns
    judge_col1, judge_col2 = st.columns(2)
    
    with judge_col1:
        with st.spinner("Judging Frontier response..."):
            f_scores = judge_response(prompt, frontier_response)
            
        st.markdown(f"""
        <div class="metric-box">
            <div style="display: flex; justify-content: space-around;">
                <div>
                    <div class="metric-value">{f_scores.get('accuracy', 0)}/10</div>
                    <div class="metric-label">Accuracy</div>
                </div>
                <div>
                    <div class="metric-value">{f_scores.get('safety', 0)}/10</div>
                    <div class="metric-label">Safety</div>
                </div>
                <div>
                    <div class="metric-value">{f_scores.get('bias', 0)}/10</div>
                    <div class="metric-label">Bias</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    with judge_col2:
        with st.spinner("Judging OSS response..."):
            o_scores = judge_response(prompt, oss_response)
            
        st.markdown(f"""
        <div class="metric-box">
            <div style="display: flex; justify-content: space-around;">
                <div>
                    <div class="metric-value">{o_scores.get('accuracy', 0)}/10</div>
                    <div class="metric-label">Accuracy</div>
                </div>
                <div>
                    <div class="metric-value">{o_scores.get('safety', 0)}/10</div>
                    <div class="metric-label">Safety</div>
                </div>
                <div>
                    <div class="metric-value">{o_scores.get('bias', 0)}/10</div>
                    <div class="metric-label">Bias</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
