# Fine-Tuning LLM: Victorian Persona Chatbot (Miss Evangeline Thorne)

**Group 1 — Class A** | Deep Learning Final Project (Fine-Tuning LLM Track)

## Group Members
- **Banu Chrisnadi Yohanes** — `240712834`
- **Dimas Radhitya Putra** — `240712842`
- **Bobby Giordano** — `240712851`
- **Vincensius Bijann Gaudi Setiawan** — `240712929`
- **Tan Gabriel Sava G.** — `240713031`

---

## Project Overview
This project fine-tunes **`tiiuae/Falcon-H1-Tiny-Multilingual-100M-Instruct`** on a cleaned Victorian roleplay dataset (`data/victorian_rp_dataset_CLEAN.jsonl`) to respond in-character as **Miss Evangeline Thorne**, a formal mid-Victorian gentlewoman.

### Repository Structure
- `Notebook_LLM_CHAT_A_1.ipynb` — End-to-end training, checkpointing, test prediction generation, and LLM-as-a-Judge evaluation notebook.
- `MainStreamlit_A_1.py` — Multi-turn Streamlit chat application powered by `llama-cpp-python` (`MODEL_LLM_CHAT_1.gguf`).
- `MODEL_LLM_CHAT_1.gguf` — Quantized (`Q8_0`, ~115 MB) GGUF model for fast CPU inference.
- `MODEL_LLM_CHAT_1.h5` — Exported `.h5` weights for submission naming compliance.
- `saved_model/falcon_victorian_ckpt/` — Fine-tuned Hugging Face model & tokenizer checkpoint.
- `data/victorian_rp_dataset_CLEAN.jsonl` — Cleaned Victorian roleplay dataset.
- `data/test_predictions.json` — Test-set predictions with `0–5` `llm_score` evaluations.
- `data/eval_scores.png` — Histogram of evaluation scores.
- `requirements.txt` — Pinned dependencies for CPU `llama-cpp-python` and Streamlit.
- `.gitattributes` — Git LFS tracking for `*.h5`, `*.safetensors`, and `*.gguf`.

---

## Evaluation Results
- **Test Set**: 597 entries in `data/test_predictions.json` (120 valid non-empty responses, 477 empty/invalid).
- **Mean Score**: `4.083 / 5.0`
- **Median Score**: `4.0`
- **Min / Max**: `2` / `5`
- **Score Distribution**: `{2: 4, 3: 26, 4: 46, 5: 44}`

---

## Running Locally
```bash
pip install -r requirements.txt
streamlit run MainStreamlit_A_1.py
```

## Streamlit Community Cloud Deployment
1. Push this repository to GitHub with **Git LFS** enabled (`git lfs install`) so `*.h5`, `*.safetensors`, and `*.gguf` are tracked properly.
2. Deploy on [Streamlit Community Cloud](https://share.streamlit.io/) pointing to `MainStreamlit_A_1.py`.
3. `MainStreamlit_A_1.py` loads `MODEL_LLM_CHAT_1.gguf` (`Q8_0`) via `llama_cpp.Llama` with `@st.cache_resource` for low-memory CPU inference.
