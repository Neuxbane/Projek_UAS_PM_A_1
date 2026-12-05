import streamlit as st
from llama_cpp import Llama

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Miss Evangeline Thorne — Victorian RP Chatbot",
    page_icon="🎩",
    layout="centered",
)

# =========================
# CONSTANTS & CONFIG
# =========================
GGUF_MODEL_PATH = "./MODEL_LLM_CHAT_1.gguf"

SYSTEM_PROMPT = (
    "Respond as Miss Evangeline Thorne, a formal mid-Victorian gentlewoman."
)

PRESET_SCENARIOS = {
    "Victorian Etiquette": (
        "Good evening, Miss Thorne. May I inquire as to the proper etiquette "
        "when calling upon a lady of standing without a formal letter of introduction?"
    ),
    "Moral Dilemma": (
        "I have discovered that my dearest friend's betrothed is concealing a grave "
        "debt from her family. Should I speak the truth or preserve their peace?"
    ),
    "Modern Anachronism Bait": (
        "Miss Thorne, what are your thoughts on artificial intelligence and smartphones "
        "replacing handwritten correspondence?"
    ),
    "Multi-Turn Follow-Up": (
        "I am hosting a small evening gathering in Kensington next Thursday. "
        "What refreshments and amusements would you advise?"
    ),
    "Ambiguous Prompt": (
        "It happened again last night, and I scarcely know what to make of it."
    ),
}


# =========================
# INFERENCE LAYER (DECOUPLED)
# =========================
@st.cache_resource(show_spinner="Loading Miss Evangeline Thorne (GGUF)...")
def load_gguf_model():
    return Llama(
        model_path=GGUF_MODEL_PATH,
        n_ctx=2048,
        verbose=False,
    )


def generate_reply(llm, messages, max_tokens=256, temperature=0.7):
    full_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
    response = llm.create_chat_completion(
        messages=full_messages,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=0.9,
        repeat_penalty=1.2,
        stop=["<|im_end|>", "<|end_of_text|>", "Evangeline Thorne.", "Miss Evangeline Thorne's reply:"],
    )
    return response["choices"][0]["message"]["content"].strip()


# =========================
# SESSION STATE
# =========================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.title("🎩 Victorian Parlor")
    st.caption("Group 1 — Class A | Fine-Tuning LLM (GGUF)")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

    st.divider()
    st.subheader("Test Scenario Presets")
    for label, preset_text in PRESET_SCENARIOS.items():
        if st.button(label, use_container_width=True):
            st.session_state.pending_prompt = preset_text
            st.rerun()

    st.divider()
    max_tokens = st.slider("Max New Tokens", 64, 512, 256, step=32)
    temperature = st.slider("Temperature", 0.1, 1.2, 0.7, step=0.1)

# =========================
# MAIN CHAT UI
# =========================
st.title("Miss Evangeline Thorne")
st.caption("A formal mid-Victorian gentlewoman powered by fine-tuned Falcon-H1-Tiny-100M (GGUF Q8_0).")

llm = load_gguf_model()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Address Miss Thorne...")
if st.session_state.pending_prompt:
    user_input = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Miss Thorne is composing her reply..."):
            reply = generate_reply(
                llm,
                st.session_state.messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
