# ==============================================================================
# 0. REQUIRED LIBRARIES & DEPENDENCIES
# ==============================================================================
# --- Standard Libraries ---
import re

# --- Web Dashboard Framework ---
import streamlit as st

# --- Machine Learning & NLP ---
from sentence_transformers import SentenceTransformer


# ==============================================================================
# 1. SESSION STATE MANAGEMENT
# ==============================================================================
def init_state():
    """
    Initializes necessary variables in Streamlit's session state.
    Ensures 'info' and 'cv_text' keys exist before access to prevent KeyErrors on startup.
    """
    # Store metadata messages (e.g., page count feedback).
    if "info" not in st.session_state:
        st.session_state.info = ""

    # Store the extracted raw text from the uploaded PDF.
    if "cv_text" not in st.session_state:
        st.session_state.cv_text = ""


def clear_cv():
    """
    Callback function triggered by the file_uploader 'on_change' parameter.
    Resets stored CV metadata and extracted text when a new file is uploaded.
    """
    st.session_state.info = ""
    st.session_state.cv_text = ""


# ==============================================================================
# 2. TEXT PREPROCESSING
# ==============================================================================
def clean_text(text: str):
    """
    Preprocesses text into a clean single-line format for AI/NLP models.
    Removes newline artifacts from PDF extraction and raw text inputs.
    """
    # Replace escaped and actual newlines with spaces to prevent words from merging.
    text = text.replace("\\n", " ")
    text = text.replace("\n", " ")

    # Collapse multiple whitespaces into a single space and trim edges.
    return re.sub(r"\s+", " ", text).strip()


# ==============================================================================
# 3. MODEL LOADING
# ==============================================================================
@st.cache_resource
def load_model():
    """
    Loads and caches the SBERT (Sentence-BERT) model for semantic similarity analysis.
    Using @st.cache_resource ensures the model is loaded only once in memory.
    """
    # Multilingual SBERT model for consistent semantic matching across languages.
    return SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
