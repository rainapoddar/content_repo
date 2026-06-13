import streamlit as st
import pdfplumber
import faiss
import numpy as np
import os

from sentence_transformers import SentenceTransformer

# --------------------------------
# PAGE CONFIG
# --------------------------------

st.set_page_config(page_title="Resume ATS RAG Analyzer")

st.title("📄 Resume ATS Analyzer + RAG Bot")

# --------------------------------
# LOAD EMBEDDING MODEL
# --------------------------------

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# --------------------------------
# EXTRACT PDF TEXT
# --------------------------------

def extract_text(pdf_path):

    text = ""

    with pdfplumber.open(pdf_path) as pdf:

        for page in pdf.pages:

            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

    return text

# --------------------------------
# LOAD ALL RESUMES
# --------------------------------

def load_resumes(folder_path):

    resumes = {}

    for file in os.listdir(folder_path):

        if file.endswith(".pdf"):

            path = os.path.join(folder_path, file)

            resumes[file] = extract_text(path)

    return resumes

# --------------------------------
# ATS SCORE
# --------------------------------

def ats_score(resume_text, jd_text):

    resume_words = set(resume_text.lower().split())

    jd_words = set(jd_text.lower().split())

    matched = resume_words.intersection(jd_words)

    missing = jd_words - resume_words

    score = (
        len(matched)
        / max(len(jd_words), 1)
    ) * 100

    return round(score, 2), missing

# --------------------------------
# CHUNKING
# --------------------------------

def chunk_text(text, chunk_size=500):

    chunks = []

    for i in range(0, len(text), chunk_size):

        chunks.append(
            text[i:i + chunk_size]
        )

    return chunks

# --------------------------------
# CREATE FAISS
# --------------------------------

def create_index(chunks):

    embeddings = model.encode(chunks)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(
        np.array(embeddings)
    )

    return index

# --------------------------------
# RETRIEVE
# --------------------------------

def retrieve(query, chunks, index):

    query_embedding = model.encode([query])

    distances, indices = index.search(
        np.array(query_embedding),
        k=3
    )

    results = []

    for idx in indices[0]:

        results.append(
            chunks[idx]
        )

    return results

# --------------------------------
# JOB DESCRIPTION
# --------------------------------

job_description = st.text_area(
    "Paste Job Description"
)

# Auto-read all PDFs from the 'resumes' folder
RESUME_FOLDER = os.path.join(os.path.dirname(__file__), "resumes")

# Show how many resumes were found
pdf_files = [f for f in os.listdir(RESUME_FOLDER) if f.endswith(".pdf")]
st.info(f"📁 Found **{len(pdf_files)}** resume(s) in `resumes/` folder")

# --------------------------------
# ANALYZE BUTTON
# --------------------------------

if st.button("Analyze Resumes"):

    if not job_description:
        st.warning("Please enter a Job Description")

    elif len(pdf_files) == 0:
        st.warning("No PDF files found in the `resumes/` folder")

    else:
        resumes = load_resumes(RESUME_FOLDER)

        rankings = []
        resume_data = {}

        for resume_name, resume_text in resumes.items():
            score, missing = ats_score(
                resume_text,
                job_description
            )
            rankings.append((resume_name, score))
            resume_data[resume_name] = {
                "text": resume_text,
                "score": score,
                "missing": missing
            }

        rankings.sort(
            key=lambda x: x[1],
            reverse=True
        )

        st.session_state["resume_data"] = resume_data

        st.subheader("🏆 Top 4 Matching Resumes")

        top4 = rankings[:4]

        for rank, (resume, score) in enumerate(top4, start=1):
            st.write(
                f"{rank}. {resume} → ATS Score: {score}%"
            )

        st.session_state["top4"] = [
            x[0] for x in top4
        ]

# --------------------------------
# RESUME DETAILS
# --------------------------------

if "top4" in st.session_state:

    st.divider()

    selected_resume = st.selectbox(
        "Select Resume",
        st.session_state["top4"]
    )

    data = st.session_state[
        "resume_data"
    ][selected_resume]

    st.subheader("ATS Score")

    st.success(
        f"{data['score']}%"
    )

    st.subheader(
        "Missing Keywords"
    )

    if len(data["missing"]) > 0:

        for word in list(data["missing"])[:20]:

            st.write(
                "❌", word
            )

    else:

        st.write(
            "No Missing Keywords"
        )

    st.subheader(
        "Resume Preview"
    )

    st.write(
        data["text"][:1500]
    )

    # Create RAG Index

    chunks = chunk_text(
        data["text"]
    )

    index = create_index(
        chunks
    )

    st.session_state[
        "chunks"
    ] = chunks

    st.session_state[
        "index"
    ] = index

# --------------------------------
# RAG CHATBOT
# --------------------------------

if "chunks" in st.session_state:

    st.divider()

    st.subheader(
        "💬 Ask Questions About Resume"
    )

    question = st.text_input(
        "Example: What skills does this candidate have?"
    )

    if st.button(
        "Ask Resume"
    ):

        results = retrieve(
            question,
            st.session_state["chunks"],
            st.session_state["index"]
        )

        st.subheader(
            "Retrieved Information"
        )

        for result in results:

            st.write(result)