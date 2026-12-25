# 📄 Resume Scanner Pro | ATS & AI Analysis

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.53.1-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.8.0-F7931E?logo=scikit-learn&logoColor=white)
![SBERT](https://img.shields.io/badge/SBERT-Sentence%20Transformers-blueviolet)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://app-resume-scanner.streamlit.app/)

## 📌 Overview

**Resume Scanner Pro** is a Streamlit web application that compares your resume with a job description and shows how well the two match. You upload a resume in PDF format, paste the text of a job posting, and receive a match score together with a list of words from the posting that do not appear in your resume. The goal is to help job seekers notice gaps and improve their resume before sending an application. Alongside the score, the app highlights the most frequent words of the posting, so you can see at a glance which of them your document is still missing.

The app offers two ways of measuring the match. **Strict Mode** uses **TF-IDF**, a statistical method that only rewards words which appear in both texts, much like a keyword filter in an Applicant Tracking System (ATS). **Flexible Mode** uses a **Sentence-BERT** model that compares the general meaning of both texts, so related wording can still count even when the exact words are different. You can choose the mode from the box under the uploader, and both modes give you the same keyword lists below the score, so switching between them only changes how the overall match is measured.

🔗 **Try it live:** [Resume Scanner Pro on Streamlit Cloud](https://app-resume-scanner.streamlit.app/). Nothing has to be installed to try it. The demo runs on free hosting, so the first visit can take a while if the app has been asleep or while the model is still being loaded. Once the page is ready, you can repeat the analysis with different job descriptions.

> **Note:** This is an educational and portfolio project. Real recruitment systems work in different ways, so the scores here are guidance for improving a resume and are not a prediction of whether an application will be accepted. Treat every result as a starting point for your own review, and only add skills or experience that are true, because you may be asked about them in an interview.

---

## ✨ Key Features

* 🤖 **Strict Mode.** Scores the resume with TF-IDF and cosine similarity, using only the vocabulary of the job description. A higher score means that your resume uses more of the same words as the posting. This is useful for checking whether the important terms are actually written in your document. Because it compares words literally, a resume that describes the right experience with other terms can receive a low score in this mode.
* 🧠 **Flexible Mode.** Scores the resume with the multilingual model `paraphrase-multilingual-MiniLM-L12-v2`. It looks at meaning rather than exact words, so a resume can score well even when it describes the same experience with different wording. Long documents are read in parts, so the content further down the page is included too. This mode uses a model that was prepared in advance and is not trained on your data, so its score is an estimate of how related the two texts are.
* 🔍 **Missing keywords.** In both modes, the app lists the words from the job description that were not found in your resume. Common English words are filtered out first, which keeps the list shorter. You can open the list and decide which terms truly describe your experience. The list is built from the job description of the moment, so it changes as soon as you edit the posting. If nothing is missing, a short message confirms it instead of showing an empty table.
* 🎯 **Critical Skills Check.** The five most frequent words of the job description are selected automatically and checked against your resume. You can remove words that are not real skills or type your own keywords. A warning lists the ones that could not be found. Typed keywords can be anything you want to verify, including phrases made of more than one word, and the warning updates whenever you change the selection.
* 📄 **Page feedback.** The app counts the pages of your PDF and tells you whether it is a single page. For longer resumes, it reminds you to place your most relevant skills and experience on the first page, where they are easiest to notice. The message appears above the score after the file has been read. It is general advice about resume length and does not change the score in either mode.
* 🛡️ **Clear error messages.** Password-protected files, damaged files, and scanned PDFs without any text are explained on screen. A job description that only contains common words is also reported instead of crashing the app. This helps you understand what to fix before trying again. The analysis stops at the point where the problem is found, so you never receive a score that was calculated from an unreadable or missing resume.

---

## 🎯 Context & Problem Statement

A job seeker often sends the same resume to many different openings. Each posting asks for slightly different skills and uses its own wording, and it is easy to miss a term that the employer considers important, even when you actually have that experience. Rewriting a resume for every opening takes effort, so it helps to know quickly which parts of a particular posting are not yet visible in the document you plan to send.

### 🧩 The Problem
1. **Comparing two documents by eye is slow.** A job posting can contain many requirements spread over several paragraphs. Checking each one against your resume takes time, and it has to be repeated for every new application. Small but important terms are easy to overlook. Fatigue also makes the comparison less careful after several applications, and it is common to believe that a word is in the resume when it was only planned or implied.
2. **Keyword filters are literal.** Some screening systems search for specific words before a person reads the resume. A candidate can have the right experience but describe it with a different term. Without checking the wording, this mismatch is hard to notice. This is frustrating because the problem is not the ability of the candidate but the choice of words, which could often be corrected in a few minutes once it is noticed.
3. **Word counting alone misses meaning.** Two texts can describe the same work with very different vocabulary. A purely keyword-based score would treat them as unrelated. A second view based on meaning helps to balance that. For example, one person may write about building predictive models while the posting asks for machine learning, and only a method that looks at meaning can relate the two.

### 💡 The Solution
1. ⚡ **A quick comparison.** Upload once, paste the posting, and the app produces a score without any manual comparison. You can then edit the job description or switch modes without uploading the same file again. This makes it practical to try several postings against one resume, or to compare how a revised resume performs against the same posting.
2. 🔤 **A visible keyword list.** The missing keywords and the critical skills check show the exact words that could not be found. This turns a vague feeling that something is missing into a list that you can review one item at a time. You remain in control of the result, because you decide which of the listed words are real skills that belong in your resume and which ones can safely be ignored.
3. 🧠 **Two perspectives.** Strict Mode answers whether the same words are present, while Flexible Mode estimates whether the content is related. Reading both gives a more balanced picture than relying on a single number. When the two scores are far apart, it is a sign that the wording of the resume and the posting differ, which is worth checking before you send the application.

---

## 🧩 Tech Stack

| Layer | Tool | Role |
| :--- | :--- | :--- |
| **Interface** | Streamlit | Builds the two-column page, the sidebar, and the result components |
| **PDF parsing** | PyPDF2 | Extracts the selectable text from every page of the resume |
| **Keyword analysis** | Scikit-learn `TfidfVectorizer` | Builds the vocabulary of the job description and removes English stopwords |
| **Semantic analysis** | Sentence-Transformers | Turns both texts into embeddings with a multilingual SBERT model |
| **Similarity** | Cosine similarity | Measures how close the resume and the job description are |
| **Data handling** | Pandas | Holds the keyword table used for the missing and priority lists |

---

## 🚀 How It Works

### 📄 1. Reading the Resume
When you click **Analyze Match**, the app opens the PDF, counts its pages, and extracts the text from each one. Line breaks and repeated spaces are then cleaned into a single tidy line. If no text can be found, which usually happens with scanned documents or photos, the analysis stops and an explanation is shown. The extracted text is kept for the current session, so the file does not have to be read again when you only change the mode or the job description.

### 🤖 2. Strict Mode
The vocabulary is built from the job description only, after removing common English words. Both texts are then turned into TF-IDF vectors with that vocabulary, and their cosine similarity becomes the **ATS Match Score**. Words that appear only in your resume do not add new terms to the vocabulary. TF-IDF gives a weight to each word based on how often it appears, and the cosine similarity then compares the direction of the two weighted lists, not simply the number of shared words.

### 🧠 3. Flexible Mode
The model can only read a limited number of tokens at a time, so each text is split into parts of 80 words. Every part is turned into an embedding, and the embeddings are averaged into one representation for the whole document. The cosine similarity between the two averages becomes the **AI Relevance Score**. An embedding is a list of numbers that represents the meaning of a text, so two texts about similar topics end up close to each other. This keeps the later parts of a resume from being ignored.

### 🔍 4. Keywords and Critical Skills
After the score, the app compares the words of the job description with your resume to build the missing keyword list. For the critical skills, the five highest-ranked words are preselected, and each one is searched as a whole word, which means that "Java" is not considered found just because your resume says "JavaScript". Accepting a simple plural means that "skill" and "skills" both count in this check. The list of selected words is yours to edit, which is useful when the automatic choice contains general terms.

### 🔄 Flowchart

```mermaid
flowchart TD
    A["Upload PDF and paste job description"] --> B["Extract and clean text"]
    B -- "No text found" --> X["Show error"]
    B --> C{"Mode"}
    C -- "Strict" --> D["TF-IDF and cosine similarity"]
    C -- "Flexible" --> E["Split, embed, average, cosine similarity"]
    D --> F["Missing keywords and critical skills"]
    E --> F
```

---

## 📊 Reading the Results

The score is shown as a percentage. Above **50%**, the app displays a positive message, and at 50% or below it suggests improvements. This limit is a simple rule chosen for this project and not an industry standard, so use the score to compare versions of your own resume rather than as a pass or fail result. It is shown with two decimal places. A small change after editing your resume is normal, and the missing keyword list usually tells you more about what changed than the number alone.

The two modes are calculated in completely different ways, so their numbers should not be compared as if they used the same scale. A Flexible score that is higher than the Strict score often means that the content is related while the wording differs. It does not prove that you meet the requirements, so read the keyword lists as well. A Strict score that stays low is common for long postings, because a resume rarely repeats every word of an advertisement, including words that describe the company or its benefits.

The critical words are simply the most frequent words in the posting after common words are removed. Some of them may be general words such as "experience" or "need" instead of real skills. Edit the list so that it reflects what the job actually requires before acting on the warning. When several words appear equally often, the order among them is not a sign of importance, so read the full posting to decide which requirements are really mandatory.

---

## 📷 Screenshots

### 🏡 Landing Page
![Home UI](assets/home_ui.png)
*The sidebar contains the technology summary and the help sections. The main area places the resume upload and the job description side by side, with the mode selector and the button below the uploader. Both boxes start empty, and the Analyze button stays disabled until a resume has been uploaded and a job description has been pasted.*

### 🤖 Strict Mode
![Strict Mode](assets/used_ui_strict.png)
*Strict Mode shows the page feedback, the keyword-based match score as a percentage, and a short message about the result. The missing keywords can be opened right below it. This view is the one to use when you want to know how much of the posting wording already appears in your resume, before looking at the individual words that are missing.*

### 🧠 Flexible Mode
![Flexible Mode](assets/used_ui_flexible.png)
*Flexible Mode shows the semantic relevance score for the same kind of input. It describes how related the two texts are, even when they do not use exactly the same words. Comparing this screen with the Strict result shows how the two methods can judge the same resume differently, because one looks at words and the other at meaning.*

### 👀 Missing Keywords
![Missing Keywords](assets/missing_keywords.png)
*The expandable table lists the words from the job description that were not found in the resume. Not every word is a skill, so choose the ones that honestly describe your experience. The same list is available in both modes, and it is a good place to look first when you want ideas about which parts of your experience to describe more clearly.*

### 🎯 Critical Skills Check
![Critical Skills](assets/critical_skills.png)
*The priority keywords are preselected from the job description and can be edited. If any of them cannot be found in the resume, a warning lists them by name. You can remove general words from the selection and type in the skills that matter most, then read the warning again to see which of them still need attention.*

---

## 📦 Installation

### 📋 Prerequisites
* **Python 3.11 or 3.12.** The pinned version of Scikit-learn requires at least Python 3.11. A virtual environment keeps the libraries of this project separate from the others on your computer. You can check your installed version with `python --version` before creating the environment, which avoids an installation that fails halfway through.
* **Disk space and an internet connection.** Sentence-Transformers installs PyTorch, which is a large library, and the SBERT model is downloaded the first time the app starts. No API key or account is needed. Later starts reuse the downloaded model, so they are faster. A graphics card is not required, although large documents take longer to process on a slower computer.

### 🛠️ Run It Locally
```bash
git clone https://github.com/viochris/streamlit-resume-scanner.git
cd streamlit-resume-scanner

python -m venv venv
# Windows
.\venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

---

## 🧭 Usage Guide

1. **Upload your resume.** Click **Upload Resume (PDF)** and choose a file that contains selectable text and is not protected with a password. Choosing a different file clears the earlier results. A resume exported directly from a word processor usually works best, since a picture or a scan of the same page does not contain any text that the app can read.
2. **Paste the job description.** Copy the full posting, including the requirements and responsibilities, into the text box on the right. A longer and more specific description gives more useful keywords. The button stays disabled until both a file and a job description are provided, and a description made only of common words is reported as too short to analyze.
3. **Choose a mode and analyze.** Select **Strict** or **Flexible**, then click **Analyze Match**. After the resume has been read, you can switch modes or edit the job description and the results update on their own. Uploading a different file is the only time you need to click the button again, because the app keeps the text of the current file while you explore the results.
4. **Improve and repeat.** Review the missing words, add the ones that are true for you, export your resume as a new PDF, and upload it again to see how the results change. Compare the new result with the previous one using the same job description and the same mode, so that the difference comes from your changes to the resume.

---

## 📁 Project Structure

```text
├── app.py             # Interface, scoring, keyword analysis
├── function.py        # Session state, text cleaning, model loading
├── requirements.txt   # Pinned dependencies
├── assets/            # Screenshots used in this README
├── LICENSE
└── README.md
```

---

## ⚠️ System Limitations

* **Keyword matching is literal.** The Critical Skills check accepts simple "s" plurals, such as "skill" and "skills", but it does not understand other word forms. Synonyms such as "Coder" and "Programmer" are not matched, so check your spelling and consider the wording used in the job description. The plural rule only adds or removes the letter "s", so irregular forms such as "analysis" and "analyses" are treated as different words.
* **Plurals differ between features.** The Strict score and the Missing Keywords list still treat "skill" and "skills" as different words. A term can therefore appear as missing in that list while the Critical Skills check accepts it. This happens because those two features rely on the TF-IDF vocabulary, so use the Critical Skills Check as a second opinion before changing your wording.
* **Some technical names are lost.** The TF-IDF word splitter ignores single letters and symbols, so names such as "C++", "C#", and "R" are not detected automatically. You can type them into the Critical Skills box to check them yourself. A name with a dot, such as "Node.js", is split into two separate words, which can produce entries in the lists that look unfamiliar at first sight.
* **English stopwords only.** Common words are filtered with the Scikit-learn English list. For Indonesian or other languages, general words can appear among the missing and priority keywords, although Flexible Mode itself supports many languages. These general words can also take places among the five priority keywords, so remove them from the selection and add the actual skills before reading the warning.
* **Negation is not reliable.** Neither mode can be trusted to understand a sentence such as "I do not have experience in Python". The word "Python" can still be counted as present, and the meaning-based score may also remain high. Always write your resume so that it lists what you can do, and do not rely on either score to judge sentences that describe what you have not done.
* **Flexible Mode is an estimate.** Averaging the parts of a long document can blur details, and a part with many technical terms may still exceed the model limit and be shortened. The score shows general relatedness and does not check individual requirements. Two resumes with different strengths can also receive similar values, so the number should not be used to rank candidates against each other.
* **Text-based PDFs only.** There is no character recognition, so scanned documents and photos are not supported. Complex layouts with several columns may also be extracted in an unexpected order, which can affect the results. If the results look strange, try selecting and copying the text of your PDF into a plain text editor to see the order in which a program is likely to read it.

---

## 🔒 Privacy

The app does not write your resume or the job description to a database. The extracted text is kept in the memory of the current session while you use the page. When you use the online demo, the file is processed on the Streamlit Cloud server, so remove information that you do not want to upload, such as your home address or identity numbers. The text is replaced when you upload another file and is gone when the session ends. The project has no user accounts and does not ask for any personal login.

---

## 🔮 Future Work
* **Add Indonesian stopwords.** Filtering common Indonesian words would make the keyword lists cleaner for local job postings. Users could also be allowed to add their own words to ignore, which would help with company names and other terms that are not requirements. This would make the missing and priority lists easier to act on.
* **Recognize related terms.** Matching common variations and synonyms of skills would reduce false "missing" warnings. A small list of common pairs, such as abbreviations and their full names, would be a practical first step before using a model to compare individual skills. Any match made this way should be shown to the user, so it can be checked.
* **Support scanned resumes.** Optical character recognition would allow image-based PDFs to be analyzed as well. The app could then warn users that the recognized text may contain mistakes, so that they can check it before trusting the score that follows. This would open the app to people who only have a printed copy of their resume.

---
**Author:** [Silvio Christian, Joe](https://www.linkedin.com/in/silvio-christian-joe)

*"Don't let the ATS reject your dream job. Optimize it."*
