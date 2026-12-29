import os
import pickle
import numpy as np
import streamlit as st
from tensorflow.keras.utils import pad_sequences
from tensorflow.keras.models import load_model
import tensorflow as tf

# 1. Page configuration
st.set_page_config(
    page_title="Next-Word Predictor | LSTM",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS for a sleek, modern card look
st.markdown("""
<style>
    .prediction-box {
        background-color: #1E2129;
        border-left: 5px solid #FF4B4B;
        padding: 20px;
        border-radius: 10px;
        margin-top: 15px;
        font-size: 22px;
        line-height: 1.6;
    }
    .predicted-highlight {
        color: #4ADE80;
        font-weight: 700;
        background-color: rgba(74, 222, 128, 0.12);
        padding: 2px 6px;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# 2. Load model and tokenizer once (Unchanged core logic)
@st.cache_resource
def load_assets():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "models", "best_next_word_model.keras")
    tokenizer_path = os.path.join(base_dir, "models", "tokenizer.pkl")

    model = tf.keras.models.load_model(model_path, compile=False)
    with open(tokenizer_path, "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer

try:
    model, tokenizer = load_assets()
except Exception as e:
    st.error(f"Error loading model or tokenizer: {e}")
    st.stop()

max_sequence_len = model.input_shape[1] + 1
vocab_size = len(tokenizer.word_index) + 1

# 3. Sidebar with Model Details & Quick Prompts
# Check if "?view=recruiter" is present in the URL
is_recruiter = st.query_params.get("view") == "recruiter"

with st.sidebar:
    if is_recruiter:
        st.success("👋 Recruiter View Active")
        st.header("🧠 Model Architecture")
        st.markdown(f"""
        - **Type:** Stacked LSTM (2 Layers)
        - **Embedding Dim:** 128
        - **LSTM Units:** 256 → 128
        - **Dropout Rate:** 0.2
        - **Context Window:** {max_sequence_len - 1} words
        - **Optimizer:** Adam (`clipnorm=1.0`)
        """)
        st.metric("Active Vocabulary", f"{vocab_size:,} words")
        st.divider()

    st.subheader("⚡ Try Quick Prompts")
    sample_prompts = [
        "i am so tired",
        "thank you for the",
        "i want to go",
        "what do you think"
    ]
    for prompt in sample_prompts:
        if st.button(f'"{prompt}"', use_container_width=True):
            st.session_state["seed_input"] = prompt


# 4. Prediction function (Returns full text + top-3 candidates for the first word)
def predict_next_words(seed_text, max_seq_len, num_words=1):
    index_to_word = {index: word for word, index in tokenizer.word_index.items()}
    ignored_tokens = {"<OOV>", "<oov>", "<UNK>", "<unk>", ""}
    generated_words = []
    top_candidates = []
    
    result_text = seed_text
    for step in range(num_words):
        token_list = tokenizer.texts_to_sequences([result_text])[0]
        token_list = pad_sequences([token_list], maxlen=max_seq_len - 1, padding="pre")
        
        predicted_probs = model.predict(token_list, verbose=0)[0]
        
        # Sort all indices from highest probability to lowest, filtering out <OOV> and index 0
        sorted_indices = np.argsort(predicted_probs)[::-1]
        valid_candidates = [
            (index_to_word.get(int(idx), ""), float(predicted_probs[idx]) * 100)
            for idx in sorted_indices
            if int(idx) != 0 and index_to_word.get(int(idx), "") not in ignored_tokens
        ]
        
        if not valid_candidates:
            break
            
        if step == 0:
            top_candidates = valid_candidates[:3]
            
        output_word = valid_candidates[0][0]
        generated_words.append(output_word)
        result_text += " " + output_word
        
    return generated_words, top_candidates


# 5. Main UI Layout
st.title("✍️ Next-Word Predictor")
st.caption("Type a starting phrase and let a neural network complete your thought")

if "seed_input" not in st.session_state:
    st.session_state["seed_input"] = ""

user_input = st.text_input(
    "Enter a starting phrase:",
    value=st.session_state["seed_input"],
    placeholder="e.g., i am so tired"
)

col1, col2 = st.columns([2, 1])
with col1:
    words_to_predict = st.slider("Words to generate:", min_value=1, max_value=10, value=3)
with col2:
    st.write("")
    st.write("")
    predict_btn = st.button("✨ Generate Text", type="primary", use_container_width=True)

if predict_btn:
    if user_input.strip():
        with st.spinner("Predicting sequence..."):
            cleaned_input = user_input.lower().strip()
            new_words, top_3 = predict_next_words(cleaned_input, max_sequence_len, words_to_predict)
            
            # Highlight newly predicted words in green
            highlighted_new = " ".join(new_words)
            st.markdown(
                f'<div class="prediction-box">{cleaned_input} '
                f'<span class="predicted-highlight">{highlighted_new}</span></div>',
                unsafe_allow_html=True
            )
            
            # Show Top-3 Next Word Confidence Bars
            st.write("")
            st.subheader("📊 Top 3 Next-Word Probabilities")
            for word, prob in top_3:
                col_w, col_b = st.columns([1, 4])
                col_w.markdown(f"**{word}**")
                col_b.progress(min(int(prob), 100), text=f"{prob:.1f}%")
    else:
        st.warning("Please enter a starting phrase or click a sample prompt in the sidebar.")


st.markdown("""
<hr style="margin-top: 50px; margin-bottom: 15px; border: 0; border-top: 1px solid #333;">
<div style="text-align: center; color: #888888; font-size: 13px;">
    Built by <b>Dev Kumar</b> • 
    <a href="https://github.com/bcam2dev" target="_blank" style="color: #FF4B4B; text-decoration: none;">GitHub</a> • 
    <a href="mailto:bcam2dev@gmail.com" style="color: #FF4B4B; text-decoration: none;">Email</a><br>
    © 2026 Dev Kumar • Licensed under the 
    <a href="https://github.com/bcam2dev/NextWord-Predictor?tab=MIT-1-ov-file" target="_blank" style="color: #FF4B4B; text-decoration: none;">MIT License</a>
</div>
""", unsafe_allow_html=True)
