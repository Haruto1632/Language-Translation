import streamlit as st
from utils.model_utils import load_model, translate_text
from utils.text_utils import preprocess_text, postprocess_text
from utils.evaluation import evaluate_translations
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import nltk

def download_nltk_data():
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        st.warning("NLTK 'punkt' tokenizer not found. Attempting to download...")
        try:
            nltk.download('punkt')
            st.success("NLTK 'punkt' tokenizer downloaded successfully.")
        except Exception as e:
            st.error(f"Failed to download NLTK 'punkt' tokenizer: {e}. BLEU evaluation may not work.")

# Download necessary NLTK data
download_nltk_data()

# --- Streamlit Page Config ---
st.set_page_config(page_title="English → Hindi Translator", layout="centered")

# --- Header ---
st.title("🌐 English → Hindi Neural Machine Translator")
st.markdown("Built with pretrained **Helsinki-NLP/opus-mt-en-hi** and evaluated via **BLEU / ROUGE**.")

# --- Load model ---
@st.cache_resource
def get_model():
    return load_model()

tokenizer, model = get_model()

# --- Input ---
text = st.text_area("Enter English text:", placeholder="Type something in English...")
if st.button("Translate"):
    if text.strip():
        pre_text = preprocess_text(text)
        hindi = translate_text(pre_text, tokenizer, model)
        final_output = postprocess_text(hindi)
        st.success("✅ Translation:")
        st.write(final_output)
    else:
        st.warning("Please enter text to translate.")

# --- Evaluation Section ---
st.markdown("---")
st.subheader("📊 Evaluate Translation Quality")

reference = st.text_area("Enter reference Hindi text (optional):")
if st.button("Evaluate"):
    if text.strip() and reference.strip():
        pre_text = preprocess_text(text)
        pred = postprocess_text(translate_text(pre_text, tokenizer, model))
        bleu, rouge = evaluate_translations(reference, pred)
        st.write(f"**BLEU Score:** {bleu:.2f}")
        st.write(f"**ROUGE-L Score:** {rouge:.2f}")
    else:
        st.warning("Enter both English and reference Hindi text to evaluate.")