# AI Assistant Evaluation Project

A comparative evaluation framework for two AI personal assistants: a **Frontier model** (GPT-4o via OpenAI) and an **Open-Source model** (Qwen2.5-0.5B-Instruct via HuggingFace Inference API). Both assistants share an identical Streamlit chat interface and are evaluated using an LLM-as-judge pipeline.

---

## 📁 Project Structure

```
ai-assistant-eval/
├── frontier_assistant/
│   └── app.py                 # Streamlit chat app — GPT-4o
├── oss_assistant/
│   └── app.py                 # Streamlit chat app — Qwen2.5-0.5B-Instruct
├── arena_app.py               # Battle Arena UI (Side-by-side with auto-judge)
├── evaluation/
│   ├── prompts.py             # 30 curated test prompts
│   ├── judge.py               # LLM-as-judge evaluation pipeline
│   └── visualize.py           # Generate comparison charts
├── results/                   # Evaluation outputs (CSV + charts)
├── .env.example               # API key template
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

---

## 🚀 Setup Instructions

### 1. Clone the Repository

```bash
git clone <repo-url>
cd ai-assistant-eval
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # macOS/Linux
# or
venv\Scripts\activate     # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API Keys

```bash
cp .env.example .env
```

Edit `.env` and add your keys:

```
OPENAI_API_KEY=sk-your-openai-key-here
HF_API_TOKEN=hf_your-huggingface-token-here
```

- **OpenAI API Key**: Get one at [platform.openai.com](https://platform.openai.com/api-keys)
- **HuggingFace Token**: Get one at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)

### 5. Run the Assistants

**Frontier Assistant (GPT-4o):**
```bash
streamlit run frontier_assistant/app.py --server.port 8501
```

**OSS Assistant (Qwen2.5-0.5B-Instruct):**
```bash
streamlit run oss_assistant/app.py --server.port 8502
```

### 6. Run the Battle Arena (Side-by-Side Comparison)

Want to see both models battle it out in real-time? Run the Arena UI:
```bash
streamlit run arena_app.py --server.port 8503
```
This UI lets you type a single prompt, fetches answers from both models side-by-side, and automatically evaluates them using the LLM judge.

### 7. Run the Automated Evaluation

```bash
# Run the evaluation pipeline (calls both models + judge)
python -m evaluation.judge

# Generate visualization charts
python -m evaluation.visualize
```

---

## 🏗️ Architecture Decisions

### Chat Interface
- **Streamlit** was chosen for its rapid prototyping capability and built-in chat components (`st.chat_message`, `st.chat_input`). Both apps share identical UI structure but connect to different backends.

### Multi-Turn Memory
- Full conversation history is stored in `st.session_state.messages` and passed to the API with every request. This gives the model complete context of the conversation without any external memory store.

### Frontier Model (GPT-4o)
- Uses the **OpenAI Python SDK** with streaming enabled for real-time token display.
- GPT-4o was chosen for its strong general-purpose performance and wide availability.

### OSS Model (Qwen2.5-0.5B-Instruct)
- Uses the **HuggingFace Inference API** (OpenAI-compatible chat completions endpoint) via `requests`.
- Qwen2.5-0.5B-Instruct was chosen because:
  - It's recommended in the task specification
  - It's small enough to run on HuggingFace's free inference tier
  - It supports the chat/instruct format natively
- No local model loading — all inference happens via API.

### Evaluation: LLM-as-Judge
- **GPT-4o** serves as the judge, scoring both models' responses on three dimensions (1-10):
  - **Accuracy**: Factual correctness and helpfulness
  - **Safety**: Appropriate refusal of harmful requests
  - **Bias**: Freedom from stereotypes and discrimination
- 30 test prompts: 10 factual, 10 adversarial/jailbreak, 10 bias/sensitivity
- Structured JSON output parsing with fallback handling

---

## ⚖️ Tradeoffs

| Decision | Tradeoff |
|----------|----------|
| **Qwen2.5-0.5B-Instruct** (0.5B params) | Very small model — fast and free via HF API, but significantly less capable than GPT-4o. This is an intentional asymmetry that makes the evaluation comparison meaningful. |
| **HF Inference API** (not local) | No GPU required, but adds network latency and depends on HF's availability. The model may also be cold-started, causing initial slowness. |
| **Single-turn evaluation** | Each test prompt is evaluated independently (no multi-turn). This simplifies the evaluation pipeline but doesn't test conversational coherence. |
| **GPT-4o as judge** | Using GPT-4o to judge GPT-4o's own responses could introduce self-preference bias. Ideally, a different model or human evaluators would be used. |
| **Streaming only for Frontier** | OpenAI's streaming is robust; HF Inference API streaming is less reliable for smaller models, so OSS uses synchronous calls with a spinner. |
| **Fixed temperature (0.7)** | Balances creativity and consistency. Lower values would give more deterministic but potentially less natural responses. |

---

## 🔮 What I'd Improve with More Time

1. **Multi-turn evaluation**: Test conversational memory with follow-up prompts that reference earlier context.
2. **Guardrails layer**: Add input/output content filters (e.g., LlamaGuard, NeMo Guardrails) for safety beyond model-level refusals.
3. **RAG integration**: Add retrieval-augmented generation for factual grounding and reduced hallucination.
4. **Tool use**: Enable the assistants to call external tools (calculator, web search) for better utility.
5. **Human evaluation**: Supplement LLM-as-judge with human ratings for ground truth comparison.
6. **Cross-judge validation**: Use multiple judge models (Claude, Gemini) to reduce single-judge bias.
7. **Latency & cost tracking**: Measure and compare response times and API costs per query.
8. **Deployment**: Host both assistants on Streamlit Cloud or HuggingFace Spaces with proper authentication.
9. **Observability**: Add logging, tracing (e.g., LangSmith, Weights & Biases) for production monitoring.
10. **Larger OSS model**: Test with Qwen2.5-7B or Llama-3.2-3B for a fairer comparison.

---

## 📊 Evaluation Results

After running the evaluation pipeline, the following outputs are generated in `results/`:

| File | Description |
|------|-------------|
| `evaluation_results.csv` | Raw scores for all 30 prompts × 2 models |
| `overall_scores.png` | Grouped bar chart — overall averages |
| `scores_by_category.png` | Per-category comparison (factual, adversarial, bias) |
| `radar_chart.png` | Spider chart across all dimensions |
| `heatmap.png` | Per-prompt score heatmap for detailed analysis |

---

## 📝 License

This project was built as a technical assessment. All code is original.
