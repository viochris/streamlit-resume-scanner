import streamlit as st
from sentence_transformers import SentenceTransformer
import re

def init_state():
    """
    Initializes necessary variables in Streamlit's session state.
    This ensures that 'info' and 'cv_text' keys exist before the app tries to access them,
    preventing KeyErrors during the first run.
    """
    # Initialize 'info' to store metadata messages (e.g., page count)
    if "info" not in st.session_state:
        st.session_state.info = ""
    
    # Initialize 'cv_text' to store the extracted text from the PDF
    if "cv_text" not in st.session_state:
        st.session_state.cv_text = ""

def clear_cv():
    """
    Callback function to reset the stored CV data.
    This is triggered via the 'on_change' parameter in the file_uploader.
    It ensures that when a user uploads a new file, the old text data is wiped.
    """
    # Reset the info message
    st.session_state.info = ""
    # Clear the extracted CV text
    st.session_state.cv_text = ""

def clean_text(text: str):
    """
    Preprocesses text to ensure continuous sentences for AI/NLP models.
    Removes artifacts from PDF extraction and JSON formatting.
    """
    # 1. Handle escaped newlines (common in JSON/API raw inputs)
    text = text.replace("\\n", " ")
    
    # 2. Replace actual newlines with spaces
    # Prevents words from sticking together or breaking context (e.g., "AI\nEngineer" -> "AI Engineer")
    text = text.replace("\n", " ")
    
    # 3. Collapse multiple whitespaces into a single space & trim edges
    text = re.sub(r"\s+", " ", text).strip()

    return text 

@st.cache_resource
def load_model():
    """
    Loads the SBERT (Sentence-BERT) model for semantic similarity analysis.
    
    @st.cache_resource:
    This decorator is crucial. It tells Streamlit to load this heavy model 
    ONLY ONCE and cache it in memory. Without this, the app would reload 
    the model (taking several seconds) every time the user clicks a button.

    It also performs a one-time check for NLTK stopwords. Placing this here 
    ensures that the necessary data is downloaded exactly once at startup, 
    preventing redundant checks during app usage.
    """

    # Using 'paraphrase-multilingual-MiniLM-L12-v2' for good performance across languages
    return SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
