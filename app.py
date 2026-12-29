
import streamlit as st
import time
import hashlib
import uuid
from io import BytesIO

import chromadb
from pypdf import PdfReader
from google import genai
from google.genai import types


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Document Assistant",
    layout="wide"
)

st.title("AI Document Assistant")

st.write(
    "Upload a document or enter text to generate summaries "
    "and ask questions based on the content."
)


# --------------------------------------------------
# GEMINI CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"

client = genai.Client(
    api_key=st.secrets["GEMINI_API_KEY"]
)


# --------------------------------------------------
# CHROMADB CONFIGURATION
# --------------------------------------------------

@st.cache_resource
def get_chroma_client():
    return chromadb.Client()


chroma_client = get_chroma_client()


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "document_text": "",
    "document_hash": "",
    "overall_summary": [],
    "chunk_summaries": [],
    "collection": None,
    "collection_name": None,
    "qa_history": [],
    "session_id": uuid.uuid4().hex[:12]
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# PDF TEXT EXTRACTION
# --------------------------------------------------

def extract_pdf_text(uploaded_file):

    pdf_reader = PdfReader(BytesIO(uploaded_file.read()))

    text = ""

    for page in pdf_reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text.strip()


# --------------------------------------------------
# TXT TEXT EXTRACTION
# --------------------------------------------------

def extract_txt_text(uploaded_file):

    return uploaded_file.read().decode(
        "utf-8",
        errors="ignore"
    )


# --------------------------------------------------
# SPLIT TEXT INTO CHUNKS
# --------------------------------------------------

def split_into_chunks(text, chunk_size=2000, overlap=150):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunks.append(text[start:end])

        start += chunk_size - overlap

    return chunks


# --------------------------------------------------
# GEMINI RESPONSE WITH RETRIES
# --------------------------------------------------

def generate_response(prompt):

    for attempt in range(3):

        try:

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )

            if not response.text:
                raise ValueError(
                    "Gemini returned an empty response."
                )

            return response.text.strip()

        except Exception as e:

            error_message = str(e)

            temporary_errors = [
                "503", "429", "500", "502", "504"
            ]

            if any(code in error_message for code in temporary_errors):

                if attempt < 2:

                    time.sleep(2 ** (attempt + 1))

                else:

                    raise Exception(
                        "Gemini is temporarily busy. "
                        "Please try again later."
                    )

            else:
                raise


# --------------------------------------------------
# GENERATE CHUNK SUMMARIES AND OVERALL SUMMARY
# --------------------------------------------------

def generate_summaries(chunks):

    chunk_summaries = []

    # Generate individual chunk summaries

    for index, chunk in enumerate(chunks):

        prompt = f"""
        Summarize the following text section.

        Instructions:
        1. Write 1-2 short sentences.
        2. Include only important information.
        3. Use simple and clear language.
        4. Do not copy the original text.
        5. Do not add outside information.

        TEXT SECTION:

        {chunk}

        SUMMARY:
        """

        summary = generate_response(prompt)

        chunk_summaries.append(summary)

    # Generate overall summary

    summary_text = "\n".join(
        f"- {summary}"
        for summary in chunk_summaries
    )

    overall_prompt = f"""
    Create an overall summary using the section summaries below.

    Instructions:
    1. Give a maximum of 5 important bullet points.
    2. Keep each point short and clear.
    3. Avoid repeating information.
    4. Do not add outside information.

    SECTION SUMMARIES:

    {summary_text}

    OVERALL SUMMARY:
    """

    overall_response = generate_response(overall_prompt)

    overall_summary = [
        line.strip().lstrip("-•* ").strip()
        for line in overall_response.splitlines()
        if line.strip()
    ]

    return overall_summary[:5], chunk_summaries


# --------------------------------------------------
# GENERATE EMBEDDINGS
# --------------------------------------------------

def generate_embeddings(texts, task_type):

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type
        )
    )

    return [
        embedding.values
        for embedding in response.embeddings
    ]


# --------------------------------------------------
# STORE CHUNKS IN CHROMADB
# --------------------------------------------------

def store_chunks_in_chroma(chunks):

    collection_name = (
        "document_" + st.session_state.session_id
    )

    # Delete previous collection

    if st.session_state.collection_name:

        try:

            chroma_client.delete_collection(
                st.session_state.collection_name
            )

        except Exception:
            pass

    collection = chroma_client.create_collection(
        name=collection_name
    )

    # Generate embeddings in batches

    batch_size = 50

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        embeddings = generate_embeddings(
            batch,
            "RETRIEVAL_DOCUMENT"
        )

        ids = [
            str(index)
            for index in range(start, start + len(batch))
        ]

        collection.add(
            ids=ids,
            documents=batch,
            embeddings=embeddings
        )

    st.session_state.collection = collection

    st.session_state.collection_name = collection_name

    return collection


# --------------------------------------------------
# RETRIEVE RELEVANT CHUNKS
# --------------------------------------------------

def retrieve_relevant_chunks(collection, question):

    question_embedding = generate_embeddings(
        [question],
        "RETRIEVAL_QUERY"
    )

    result_count = min(
        3,
        collection.count()
    )

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=result_count
    )

    return results["documents"][0]


# --------------------------------------------------
# ANSWER QUESTIONS
# --------------------------------------------------

def answer_question(question, relevant_chunks):

    context = "\n\n".join(relevant_chunks)

    prompt = f"""
    You are an AI assistant.

    Answer the user's question using ONLY the
    information provided below.

    Instructions:
    1. Give a clear and simple answer.
    2. Do not use outside information.
    3. If the answer is not available in the provided content,
       say:
       "The answer is not available in the provided content."
    4. Do not make up facts.

    CONTENT:

    {context}

    USER QUESTION:

    {question}

    ANSWER:
    """

    return generate_response(prompt)


# --------------------------------------------------
# INPUT METHOD
# --------------------------------------------------

st.subheader("1. Choose Your Input")

input_mode = st.radio(
    "Select input method:",
    ["Upload Document", "Type or Paste Text"],
    horizontal=True
)


# --------------------------------------------------
# DYNAMIC CONTENT NAME
# --------------------------------------------------

if input_mode == "Upload Document":

    content_name = "Document"

else:

    content_name = "Text"


# --------------------------------------------------
# DOCUMENT OR TEXT INPUT
# --------------------------------------------------

document_text = ""

if input_mode == "Upload Document":

    uploaded_file = st.file_uploader(
        "Upload your PDF or TXT file",
        type=["pdf", "txt"]
    )

    if uploaded_file:

        try:

            if uploaded_file.name.lower().endswith(".pdf"):

                document_text = extract_pdf_text(
                    uploaded_file
                )

            else:

                document_text = extract_txt_text(
                    uploaded_file
                )

            if document_text:

                st.success("Document uploaded successfully.")

        except Exception as e:

            st.error(f"Error reading document: {e}")

else:

    document_text = st.text_area(
        "Enter or paste your text here:",
        height=250,
        placeholder="Type or paste your text here..."
    )


# --------------------------------------------------
# CONTENT PROCESSING
# --------------------------------------------------

if document_text.strip():

    content_hash = hashlib.sha256(
        document_text.encode("utf-8")
    ).hexdigest()

    # Reset results when content changes

    if content_hash != st.session_state.document_hash:

        st.session_state.document_hash = content_hash

        st.session_state.document_text = document_text

        st.session_state.overall_summary = []

        st.session_state.chunk_summaries = []

        st.session_state.collection = None

        st.session_state.collection_name = None

        st.session_state.qa_history = []

    chunks = split_into_chunks(document_text)

    st.divider()


    # --------------------------------------------------
    # CONTENT INFORMATION
    # --------------------------------------------------

    st.subheader(f"2. {content_name} Information")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Total Characters",
            f"{len(document_text):,}"
        )

    with col2:

        st.metric(
            "Total Chunks",
            len(chunks)
        )


    # --------------------------------------------------
    # SUMMARY SECTION
    # --------------------------------------------------

    st.divider()

    st.subheader(f"3. {content_name} Summary")

    if st.button(
        "Generate Summaries",
        type="primary"
    ):

        with st.spinner("Generating summaries..."):

            try:

                overall, chunk_summaries = generate_summaries(
                    chunks
                )

                st.session_state.overall_summary = overall

                st.session_state.chunk_summaries = chunk_summaries

                st.success("Summaries generated successfully.")

            except Exception as e:

                st.error(
                    f"Summary generation failed: {e}"
                )

    # Display summary tabs

    if st.session_state.overall_summary:

        overall_tab, chunk_tab = st.tabs(
            ["Overall Summary", "Chunk Summary"]
        )

        with overall_tab:

            st.subheader("Overall Summary")

            for point in st.session_state.overall_summary:

                st.markdown(f"- {point}")

        with chunk_tab:

            st.subheader("Chunk Summary")

            for index, summary in enumerate(
                st.session_state.chunk_summaries
            ):

                with st.expander(
                    f"Chunk {index + 1}"
                ):

                    st.write(summary)


    # --------------------------------------------------
    # QUESTION ANSWERING SECTION
    # --------------------------------------------------

    st.divider()

    st.subheader(f"4. Ask Questions from Your {content_name}")

    st.write(
        f"Prepare your {content_name.lower()} first. "
        "Then ask questions based on its content."
    )

    if st.button("Prepare Content for Questions"):

        with st.spinner(
            "Creating embeddings and storing content..."
        ):

            try:

                store_chunks_in_chroma(chunks)

                st.success(
                    f"{content_name} is ready. You can now ask questions."
                )

            except Exception as e:

                st.session_state.collection = None

                st.error(
                    f"Content indexing failed: {e}"
                )


    # --------------------------------------------------
    # CHAT INTERFACE
    # --------------------------------------------------

    if st.session_state.collection is not None:

        st.divider()

        st.subheader(f"{content_name} Chat")

        # Question form

        with st.form(
            "question_form",
            clear_on_submit=True
        ):

            question = st.text_input(
                "Enter your question:",
                placeholder="Ask something about the content..."
            )

            submit_question = st.form_submit_button(
                "Get Answer"
            )

        # Process question

        if submit_question:

            if question.strip():

                with st.spinner(
                    "Searching the content and generating an answer..."
                ):

                    try:

                        relevant_chunks = retrieve_relevant_chunks(
                            st.session_state.collection,
                            question
                        )

                        answer = answer_question(
                            question,
                            relevant_chunks
                        )

                        st.session_state.qa_history.append({
                            "question": question,
                            "answer": answer
                        })

                    except Exception as e:

                        st.error(
                            f"Unable to answer question: {e}"
                        )

            else:

                st.warning("Please enter a question.")


        # Display chat history

        if st.session_state.qa_history:

            st.divider()

            st.subheader("Conversation History")

            for chat in st.session_state.qa_history:

                with st.chat_message("user"):

                    st.write(chat["question"])

                with st.chat_message("assistant"):

                    st.write(chat["answer"])

            # Clear chat

            if st.button("Clear Chat"):

                st.session_state.qa_history = []

                st.rerun()

        else:

            st.info(
                "Your questions and answers will appear here."
            )


else:

    st.info(
        "Upload a PDF/TXT document or enter text to get started."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI Document Assistant | Powered by Streamlit, Gemini and ChromaDB"
)
