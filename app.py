# ==============================================================================
# 0. REQUIRED LIBRARIES & DEPENDENCIES
# ==============================================================================
# --- Standard Libraries ---
import re

# --- Third-Party Utility Libraries ---
import pandas as pd
import PyPDF2

# --- Web Dashboard Framework ---
import streamlit as st

# --- Machine Learning & NLP ---
from sentence_transformers import util
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Local Module Imports ---
from function import clean_text, clear_cv, init_state, load_model


# ==============================================================================
# 1. PAGE CONFIGURATION & INITIALIZATION
# ==============================================================================
# Configure browser tab metadata and layout before calling other Streamlit commands.
st.set_page_config(
    page_title="Resume Scanner Pro | ATS & AI Analysis",
    page_icon="📄",
    layout="wide",
)

# Initialize session state variables ('cv_text' and 'info') to prevent KeyErrors on startup.
init_state()

# Render main title and Dual-Engine overview immediately while the model loads.
st.title("📄 Resume Scanner Pro")
st.markdown(
    """
**Optimize your resume for both Applicant Tracking Systems (ATS) and human recruiters.**

This tool utilizes a **Dual-Engine Analysis** to score your CV against a Job Description:
* **🤖 Strict Mode (ATS Logic):** Uses TF-IDF to check for exact keyword matches. Essential for passing automated filters.
* **🧠 Flexible Mode (AI Logic):** Uses Semantic Embeddings to understand the *context* and *relevance* of your skills, even if the wording differs.

---
"""
)

# Load and cache the SBERT model (@st.cache_resource) after rendering the header.
model = load_model()


# ==============================================================================
# 2. HELPER FUNCTIONS
# ==============================================================================
def embed_long_text(text: str, chunk_size: int = 80):
    """
    Splits long text into fixed-size word chunks and returns their mean SBERT embedding.
    """
    words = text.split()
    chunks = [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]
    return model.encode(chunks).mean(axis=0)


def is_in_cv(word: str, cv_lower: str) -> bool:
    """
    Checks whether a keyword (or its basic singular/plural form) appears as a whole word in the CV.
    """
    word = word.lower()

    # Build singular/plural variants to match simple morphological differences.
    if word.endswith("s"):
        forms = [word]
        if len(word) > 3:
            forms.append(word[:-1])
    else:
        forms = [word, word + "s"]

    # Match whole words using non-word boundaries to support punctuated terms (e.g., C++).
    return any(re.search(rf"(?<!\w){re.escape(form)}(?!\w)", cv_lower) for form in forms)


# ==============================================================================
# 3. SIDEBAR: BRANDING, GUIDE & FAQ
# ==============================================================================
with st.sidebar:
    # Sidebar branding header and technical stack summary.
    st.title("📄 Scanner Pro")
    st.markdown("**Next-Gen ATS Optimizer**")
    st.info(
        """**Powered by:**  
        - ⚡ `TF-IDF Vectorizer` (Scikit-Learn)  
        - 🧠 `paraphrase-multilingual-MiniLM-L12-v2` (SBERT)"""
    )

    st.divider()

    # Help Center documentation section.
    st.header("ℹ️ Help Center")
    st.caption("Guide & Documentation")

    # Quick-start guide and result interpretation expander.
    with st.expander("📖 How to Use This Tool"):
        st.markdown(
            """
            ### ⚡ Quick Start Guide
            1. **Upload Resume:** Click **"📂 Upload Resume (PDF)"** on the left panel.
            2. **Input Job Description:** Paste the full job posting text into the **"📋 Job Description"** box on the right.
            3. **Choose Mode:**
                * **🤖 Strict Mode:** Select this to check for *exact keyword matches*. Use this to see if you pass the "Robot" filter.
                * **🧠 Flexible Mode:** Select this to check *contextual relevance*. Use this to see if your experience sounds right to an AI/Human.
            4. **Analyze:** Click the **"🔍 Analyze Match"** button.

            ### 🎯 How to Read the Results
            * **Score:** 0% to 100% match rate. Aim for **>50%** for a decent chance.
            * **Missing Keywords:** Expands to show words found in the Job Description but *not* in your CV.
            * **Critical Skills Check:**
                * The system automatically identifies the **Top 5 Critical Keywords** (based on how often they appear in the Job Description).
                * **Action:** Ensure your CV contains these specific words to pass the strict ATS filters.
            """
        )

    # Frequently asked questions expander.
    with st.expander("❓ Frequently Asked Questions (FAQ)"):
        st.markdown(
            """
            **Q: Which mode should I trust?**  
            * **A:** Use **Strict Mode** to fix your keywords (ATS optimization), then use **Flexible Mode** to ensure your resume flows well semantically (Human optimization).

            **Q: Why is my Strict Score lower than my Flexible Score?**  
            * **A:** This is normal! Strict Mode punishes you for using synonyms (e.g., "Coder" vs "Programmer"). Flexible Mode understands they are the same and gives you points for context.

            **Q: Why is my Flexible Score (AI) lower than my Strict Score?**  
            * **A:** Strict Mode only counts shared keywords, while Flexible Mode compares the overall meaning of both texts, so the two scores can differ. Neither mode reliably understands negation such as *"I do **not** have experience in Python"*.

            **Q: Both modes show different results. How should I interpret this for my application?**  
            * **A:** To maximize your chances, you should optimize for both types of Applicant Tracking Systems (ATS):
                1. **Legacy Systems (Strict Mode):** Ensure high keyword density for older systems that rely on exact string matching.
                2. **Modern AI Systems (Flexible Mode):** Ensure your resume has strong semantic coherence for newer systems that use vector embeddings.
                3. **Mandatory Requirements:** Always verify the **🎯 Critical Skills Check** section below. Even with a high overall score, missing core hard skills (e.g., "SQL" for a Data Analyst role) is typically a primary disqualification factor.

            **Q: How does the "Critical Skills" section work?**  
            * **A:** The system calculates the "Term Frequency" (TF-IDF) of the Job Description. Words that appear frequently (and are unique to the job) are ranked as "High Priority." You should prioritize adding these to your resume first.

            **Q: Is my data safe?**  
            * **A:** Yes. Your resume and the job description are processed in temporary memory and are **not saved** to any database.
            """
        )

    # Sidebar footer with author credits and contact links.
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; font-size: 0.85rem; color: #888;">
            © 2026 <b>Silvio Christian, Joe</b><br>
            Powered by <b>Streamlit</b>, <b>SBERT</b> & <b>Scikit-Learn</b> 🧠<br><br>
            <a href="https://www.linkedin.com/in/silvio-christian-joe/" target="_blank" style="text-decoration: none; margin-right: 10px;">🔗 LinkedIn</a>
            <a href="mailto:viochristian12@gmail.com" style="text-decoration: none;">📧 Email</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# 4. INPUT LAYOUT & ANALYSIS CONTROLS
# ==============================================================================
# Two-column layout so Resume upload and Job Description stay visible side by side.
col_cv, col_description = st.columns(2)

# Left column: PDF resume uploader with session reset callback on file change.
with col_cv:
    uploaded_cv = st.file_uploader(
        label="📂 Upload Resume (PDF)",
        type=["pdf"],
        on_change=clear_cv,
        help="Please upload your CV/Resume in PDF format. Best results with 1-page documents.",
    )

# Right column: job description input matched to the uploader height.
with col_description:
    job_description = st.text_area(
        label="📋 Job Description",
        height=335,
        placeholder="Paste the full job description here...",
        help="Copy and paste the text from the job posting you want to apply for.",
    )

# Left column controls: rendered after job_description so button state stays accurate.
with col_cv:
    mode = st.selectbox(
        "Mode",
        ["Strict", "Flexible"],
        index=0,
        help="Select 'Strict' for keyword matching or 'Flexible' for context matching.",
        label_visibility="collapsed",
    )

    process = st.button(
        label="🔍 Analyze Match",
        disabled=not (uploaded_cv and job_description.strip()),
        use_container_width=True,
        help="Click to start the strict or semantic analysis.",
    )

# Visual separator between inputs and analysis output.
st.divider()


# ==============================================================================
# 5. INPUT VALIDATION & PDF EXTRACTION
# ==============================================================================
if uploaded_cv and job_description:
    # Stop early if the Job Description contains only whitespace.
    if not job_description.strip():
        st.warning("⚠️ Job Description cannot be empty. Please paste the text to proceed.")
        st.stop()

    # Extract PDF content only when triggered and not yet cached in session state.
    if process and not st.session_state.info and not st.session_state.cv_text:
        try:
            reader = PyPDF2.PdfReader(uploaded_cv)
            all_pages = reader.pages
            total_pages = len(all_pages)

            # len() is always non-negative, so checking == 0 is sufficient to catch empty PDFs.
            if total_pages == 0:
                st.warning("⚠️ Error: The uploaded PDF appears to be empty or unreadable.")
                st.stop()

            # Safeguard against None returned by PyPDF2 on scanned/image-only pages.
            extracted_pages = [page.extract_text() or "" for page in all_pages]
            raw_text = "\n\n".join(extracted_pages).strip()

            # Reset state and stop if no selectable text was found in the PDF.
            if not raw_text:
                st.session_state.cv_text = ""
                st.session_state.info = None
                st.error("⚠️ No text could be read from this PDF. It may be a scanned image.")
                st.stop()

            # Store extracted CV text and page-length feedback in session state.
            st.session_state.cv_text = raw_text
            if total_pages > 1:
                st.session_state.info = (
                    f"ℹ️ **Note ({total_pages} Pages Detected):** Recruiters often prioritize the first page. "
                    "Ensure your most critical skills and experience are listed on Page 1 to avoid being overlooked."
                )
            else:
                st.session_state.info = (
                    "✅ **Optimal Length:** Single-page resume detected. "
                    "This concise format is highly preferred by recruiters and ATS for quick scanning."
                )

        except Exception as e:
            error_msg = str(e).lower()

            # Map common PyPDF2 exceptions to actionable user-facing messages.
            if "password" in error_msg or "encrypted" in error_msg or "not been decrypted" in error_msg:
                answer = (
                    "🔒 **Encrypted PDF Detected**\n\n"
                    "This file is password protected. Please upload an **unlocked (decrypted)** "
                    "version of your resume so the system can read it."
                )
            elif "pdf marker" in error_msg or "eof" in error_msg or "startxref" in error_msg:
                answer = (
                    "❌ **Invalid or Corrupt File**\n\n"
                    "The file appears to be corrupted or is not a valid PDF format.\n\n"
                    "*Tip: If you renamed a Word file (.docx) to .pdf, please open it in Word "
                    "and choose 'Save as PDF' instead.*"
                )
            elif "empty" in error_msg or "no data" in error_msg:
                answer = (
                    "⚠️ **Empty File**\n\n"
                    "The uploaded file appears to contain no data. Please check the file and try again."
                )
            else:
                answer = (
                    "⚠️ **Processing Error**\n\n"
                    "An unexpected error occurred while reading the PDF.\n\n"
                    f"**Technical Details:** `{str(e)}`"
                )

            st.error(answer)
            st.stop()

    # Notify user when re-clicking Analyze on an already cached resume.
    elif process and st.session_state.info and st.session_state.cv_text:
        st.toast("ℹ️ Resume already processed! Results are displayed below.")

    # Prompt user when both inputs exist but analysis has not been triggered yet.
    elif not process and not st.session_state.info and not st.session_state.cv_text:
        st.warning("⚠️ Ready to analyze. Please click the '🔍 Analyze Match' button to start.")

# Onboarding guide when neither input has been provided.
elif not uploaded_cv and not job_description:
    st.info(
        """
        👋 **Welcome! To start the analysis, please follow these steps:**
        1. Upload your **Resume (PDF)** on the left panel.
        2. Paste the **Job Description** on the right panel.
        3. Select your desired **Mode** (Strict or Flexible).
        4. Click the **'Analyze Match'** button.
        """
    )

# Specific warnings when only one of the two required inputs is present.
elif uploaded_cv and not job_description:
    st.warning("⚠️ **Incomplete Input:** You have uploaded a **Resume**, but the **Job Description** is missing.")
else:
    st.warning("⚠️ **Incomplete Input:** You have pasted the **Job Description**, but the **Resume (PDF)** is missing.")


# ==============================================================================
# 6. TEXT PREPROCESSING & SCORING PIPELINE
# ==============================================================================
scoring_succeeded = False
tfidf_vectorizer = None
jd_vectors = None
cv_vectors = None

if st.session_state.cv_text and job_description and st.session_state.info:
    # Clean into local variables so raw 'st.session_state.cv_text' is preserved across reruns.
    cleaned_cv = clean_text(st.session_state.cv_text)
    cleaned_jd = clean_text(job_description)

    # Guard against empty cleaned text (e.g., symbols or numbers only).
    if not cleaned_cv.strip() or not cleaned_jd.strip():
        st.warning(
            "⚠️ Insufficient usable text after cleaning. "
            "Please ensure both the Resume and Job Description contain meaningful words."
        )
        st.stop()

    # --- Strict Mode: TF-IDF Exact Keyword Matching ---
    if mode.lower() == "strict":
        try:
            # Fit on JD vocabulary as ground truth, then transform the CV against it.
            tfidf_vectorizer = TfidfVectorizer(stop_words="english")
            jd_vectors = tfidf_vectorizer.fit_transform([cleaned_jd])
            cv_vectors = tfidf_vectorizer.transform([cleaned_cv])

            st.info(st.session_state.info)

            # Calculate cosine similarity and display as a percentage.
            similarity_scores = cosine_similarity(cv_vectors, jd_vectors)[0][0]
            st.metric("ATS Match Score (TF-IDF)", value=f"{similarity_scores:.2%}")

            if similarity_scores > 0.5:
                st.success("✅ **ATS Optimized:** High keyword matching detected.")
            else:
                st.error("⚠️ **Optimization Needed:** Low keyword match. Consider adding more terms from the JD.")

            scoring_succeeded = True

        except Exception as e:
            error_msg = str(e).lower()

            if "empty vocabulary" in error_msg or "stop words" in error_msg:
                answer = (
                    "⚠️ **Insufficient Content (TF-IDF):**\n\n"
                    "The Job Description is too short or contains only common filler words (e.g., 'the', 'and'). "
                    "The ATS scanner could not extract unique keywords.\n\n"
                    "**Solution:** Please paste a longer, more detailed Job Description."
                )
            elif "inconsistent" in error_msg or "dimension" in error_msg or "shape" in error_msg:
                answer = (
                    "📐 **Data Processing Error:**\n\n"
                    "There was a mismatch between the CV and Job Description data structures during calculation. "
                    "Please try re-uploading the CV."
                )
            else:
                answer = (
                    "❌ **Analysis Error:**\n\n"
                    "An unexpected error occurred during the Strict Mode analysis.\n\n"
                    f"**Technical Details:** `{str(e)}`"
                )

            st.error(answer)

    # --- Flexible Mode: SBERT Chunked Semantic Similarity ---
    elif mode.lower() == "flexible":
        try:
            # Encode long texts in 80-word chunks and average the resulting embeddings.
            desc_embeds = embed_long_text(cleaned_jd)
            cv_embeds = embed_long_text(cleaned_cv)

            st.info(st.session_state.info)

            # Convert similarity tensor to float and display as a percentage.
            similarity_scores = util.cos_sim(cv_embeds, desc_embeds).item()
            st.metric("AI Relevance Score (Context)", value=f"{similarity_scores:.2%}")

            if similarity_scores > 0.5:
                st.success("✅ **Strong Match:** The CV is contextually relevant to the job.")
            else:
                st.error("⚠️ **Low Relevance:** The CV content does not strongly align with the job context.")

            scoring_succeeded = True

        except Exception as e:
            error_msg = str(e).lower()

            if "empty vocabulary" in error_msg or "stop words" in error_msg:
                answer = (
                    "⚠️ **Insufficient Content (TF-IDF):**\n\n"
                    "The Job Description is too short or contains only common stop words (e.g., 'the', 'and'). "
                    "The system could not extract valid keywords. Please paste a more detailed Job Description."
                )
            elif "cuda" in error_msg or "memory" in error_msg or "out of memory" in error_msg:
                answer = (
                    "💾 **System Limit Reached:**\n\n"
                    "The AI model encountered a memory limit while processing the text. "
                    "Please try shortening the Job Description or refreshing the page."
                )
            elif "dimension" in error_msg or "shape" in error_msg or "length" in error_msg:
                answer = (
                    "📐 **Data Mismatch:**\n\n"
                    "An error occurred while matching the CV keywords with the Job Description. "
                    "Please check if the inputs contain valid text."
                )
            else:
                answer = (
                    "❌ **Analysis Error:**\n\n"
                    "An unexpected error occurred during the Flexible Mode analysis.\n\n"
                    f"**Technical Details:** `{str(e)}`"
                )

            st.error(answer)


# ==============================================================================
# 7. KEYWORD GAP & CRITICAL SKILLS ANALYSIS
# ==============================================================================
if scoring_succeeded:
    # Reuse Strict Mode TF-IDF vectors when available; otherwise validate and fit for Flexible Mode.
    if tfidf_vectorizer is None:
        candidate_vectorizer = TfidfVectorizer(stop_words="english")
        if candidate_vectorizer.build_analyzer()(cleaned_jd):
            tfidf_vectorizer = candidate_vectorizer
            jd_vectors = tfidf_vectorizer.fit_transform([cleaned_jd])
            cv_vectors = tfidf_vectorizer.transform([cleaned_cv])

    if tfidf_vectorizer is not None:
        # Build keyword importance comparison table (JD score vs CV presence).
        desc_keywords = tfidf_vectorizer.get_feature_names_out()
        df_jd = pd.DataFrame({
            "Keywords": desc_keywords,
            "jd_score": jd_vectors.toarray()[0],
            "cv_score": cv_vectors.toarray()[0],
        })

        # Filter keywords present in the JD but absent from the CV.
        df_missing = df_jd[df_jd["cv_score"] == 0][["Keywords"]]

        # Display all missing keywords inside a collapsible panel.
        if not df_missing.empty:
            with st.expander("👀 View All Missing Keywords"):
                st.warning(
                    "Tip: These words appear in the job description but were not found in your resume. "
                    "Consider adding them where relevant."
                )
                st.dataframe(df_missing, use_container_width=True, hide_index=True)
        else:
            st.info("🎉 **Excellent Coverage:** Your resume contains all the keywords found in the Job Description.")

        # Rank keywords by JD TF-IDF weight for the Critical Skills check.
        df_jd_sorted = df_jd.sort_values(by="jd_score", ascending=False)
        requirements_keywords = df_jd_sorted["Keywords"].to_list()

        st.markdown("### 🎯 Critical Skills Check")
        st.caption(
            "The system has auto-detected the most important words based on the Job Description. "
            "You can adjust this list."
        )

        # Allow users to customize or add top-priority keywords.
        main_requirements = st.multiselect(
            "Top Priority Keywords (Auto-detected)",
            options=requirements_keywords,
            default=requirements_keywords[:5],
            accept_new_options=True,
            help="Select the key skills you believe are most critical for this role to check if you have them.",
        )

        # Check selected keywords against raw CV text using whole-word and singular/plural matching.
        if main_requirements:
            cv_lower = st.session_state.cv_text.lower()
            critical_missing = [word for word in main_requirements if not is_in_cv(word, cv_lower)]

            if critical_missing:
                st.error("⚠️ **High Risk of Rejection:** Critical Keywords Missing!")
                missing_str = ", ".join(f"**{word}**" for word in critical_missing)
                st.warning(
                    f"Your resume is missing these top-priority terms: {missing_str}.\n\n"
                    "**Action Required:** Ensure these keywords are included in your resume to pass the ATS filter."
                )
            else:
                st.success("✅ **Strong Alignment:** Your resume contains all the selected critical keywords.")
    else:
        st.warning(
            "⚠️ **Keyword Breakdown Unavailable:** The Job Description contains only common stop words, "
            "so missing keywords and critical skills could not be extracted."
        )
