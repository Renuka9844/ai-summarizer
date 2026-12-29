
import streamlit as st
import chromadb
import hashlib
import time
import uuid
from io import BytesIO
from pypdf import PdfReader
from google import genai
from google.genai import types


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="AI Document Assistant",
    layout="wide"
)

st.title("AI Document Assistant")
st.write(
    "Upload a document or enter text to generate summaries "
    "and ask questions."
)


# --------------------------------
# GEMINI CONFIGURATION
# --------------------------------

MODEL_NAME = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"

client = genai.Client(
    api_key=st.secrets["GEMINI_API_KEY"]
)


# --------------------------------
# SESSION STATE
# --------------------------------

defaults = {
    "overall_summary": None,
    "chunk_summaries": [],
    "chunks": [],
    "collection": None,
    "qa_history": [],
    "document_hash": None,
    "session_id": uuid.uuid4().hex[:12]
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------
# EXTRACT PDF TEXT
# --------------------------------

def extract_pdf_text(uploaded_file):

    pdf_reader = PdfReader(
        BytesIO(uploaded_file.getvalue())
    )

    text = ""

    for page in pdf_reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# --------------------------------
# EXTRACT TXT TEXT
# --------------------------------

def extract_txt_text(uploaded_file):

    return uploaded_file.getvalue().decode(
        "utf-8",
        errors="ignore"
    )


# --------------------------------
# SPLIT TEXT INTO CHUNKS
# --------------------------------

def split_into_chunks(
    text,
    chunk_size=2000,
    overlap=150
):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunks.append(text[start:end])

        start += chunk_size - overlap

    return chunks


# --------------------------------
# GEMINI RESPONSE WITH RETRIES
# --------------------------------

def generate_response(prompt):

    for attempt in range(3):

        try:

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )

            if response.text:
                return response.text.strip()

            raise ValueError(
                "Gemini returned an empty response."
            )

        except Exception as e:

            error_message = str(e)

            if any(code in error_message for code in [
                "503", "429", "500", "502", "504"
            ]) and attempt < 2:

                time.sleep(2 ** attempt)

            else:
                raise e

    return ""


# --------------------------------
# GENERATE CHUNK SUMMARIES
# --------------------------------

def generate_summaries(chunks):

    chunk_summaries = []

    progress = st.progress(0)

    status = st.empty()

    for index, chunk in enumerate(chunks):

        status.write(
            f"Generating summary for chunk "
            f"{index + 1} of {len(chunks)}..."
        )

        prompt = f"""
        Summarize the following content in 1 to 2 sentences.

        Keep only the important information.

        Content:
        {chunk}
        """

        summary = generate_response(prompt)

        chunk_summaries.append(summary)

        progress.progress(
            (index + 1) / len(chunks)
        )

    status.write("Generating overall summary...")

    combined_summaries = "\n".join(
        chunk_summaries
    )

    overall_prompt = f"""
    Create an overall summary using the following
    chunk summaries.

    Give the most important information in a
    maximum of 5 bullet points.

    Chunk summaries:
    {combined_summaries}
    """

    overall_summary = generate_response(
        overall_prompt
    )

    progress.empty()
    status.empty()

    return overall_summary, chunk_summaries


# --------------------------------
# GENERATE EMBEDDINGS
# --------------------------------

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


# --------------------------------
# CHROMADB CLIENT
# --------------------------------

@st.cache_resource
def get_chroma_client():

    return chromadb.Client()


chroma_client = get_chroma_client()


# --------------------------------
# STORE CHUNKS IN CHROMADB
# --------------------------------

def store_chunks_in_chroma(chunks):

    collection_name = (
        "document_" + st.session_state.session_id
    )

    # Get existing collection or create it.
    # This prevents the collection already exists error.

    collection = chroma_client.get_or_create_collection(
        name=collection_name
    )

    # Delete old records before storing new content.

    existing_records = collection.get()

    if existing_records["ids"]:

        collection.delete(
            ids=existing_records["ids"]
        )

    # Store new chunks and embeddings.

    batch_size = 50

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        embeddings = generate_embeddings(
            batch,
            "RETRIEVAL_DOCUMENT"
        )

        ids = [
            f"chunk_{i}"
            for i in range(start, start + len(batch))
        ]

        collection.add(
            ids=ids,
            documents=batch,
            embeddings=embeddings
        )

    return collection


# --------------------------------
# RETRIEVE RELEVANT CHUNKS
# --------------------------------

def retrieve_relevant_chunks(
    collection,
    question
):

    question_embedding = generate_embeddings(
        [question],
        "RETRIEVAL_QUERY"
    )[0]

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=min(3, collection.count())
    )

    documents = results.get(
        "documents",
        [[]]
    )

    if documents and documents[0]:

        return documents[0]

    return []


# --------------------------------
# ANSWER QUESTIONS
# --------------------------------

def answer_question(
    question,
    relevant_chunks
):

    context = "\n\n".join(
        relevant_chunks
    )

    prompt = f"""
    You are an AI document assistant.

    Answer the question using only the supplied context.

    If the answer is not available in the context,
    clearly say that the information is not available
    in the uploaded content.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    return generate_response(prompt)


# --------------------------------
# CHOOSE INPUT
# --------------------------------

st.header("Choose Your Input")

input_mode = st.radio(
    "Select input method",
    [
        "Upload Document",
        "Type or Paste Text"
    ],
    horizontal=True
)

document_text = ""

content_name = (
    "Document"
    if input_mode == "Upload Document"
    else "Text"
)


# --------------------------------
# DOCUMENT UPLOAD
# --------------------------------

if input_mode == "Upload Document":

    uploaded_file = st.file_uploader(
        "Upload PDF or TXT file",
        type=["pdf", "txt"]
    )

    if uploaded_file is not None:

        if uploaded_file.name.lower().endswith(".pdf"):

            document_text = extract_pdf_text(
                uploaded_file
            )

        else:

            document_text = extract_txt_text(
                uploaded_file
            )


# --------------------------------
# TYPE OR PASTE TEXT
# --------------------------------

else:

    document_text = st.text_area(
        "Enter or paste your text here",
        height=250,
        placeholder="Type or paste your text..."
    )


# --------------------------------
# PROCESS CONTENT
# --------------------------------

if document_text.strip():

    current_hash = hashlib.md5(
        document_text.encode("utf-8")
    ).hexdigest()

    st.subheader(
        f"{content_name} Information"
    )

    st.write(
        "Total characters:",
        len(document_text)
    )

    # Reset old results when content changes.

    if current_hash != st.session_state.document_hash:

        st.session_state.overall_summary = None
        st.session_state.chunk_summaries = []
        st.session_state.chunks = []
        st.session_state.collection = None
        st.session_state.qa_history = []
        st.session_state.document_hash = None

    if st.button(
        "Prepare Content for Questions",
        type="primary"
    ):

        try:

            with st.spinner(
                "Processing your content..."
            ):

                chunks = split_into_chunks(
                    document_text
                )

                overall_summary, chunk_summaries = (
                    generate_summaries(chunks)
                )

                collection = store_chunks_in_chroma(
                    chunks
                )

                st.session_state.chunks = chunks

                st.session_state.overall_summary = (
                    overall_summary
                )

                st.session_state.chunk_summaries = (
                    chunk_summaries
                )

                st.session_state.collection = collection

                st.session_state.document_hash = (
                    current_hash
                )

            st.success(
                "Content processed successfully!"
            )

        except Exception as e:

            st.error(
                f"Something went wrong: {e}"
            )


# --------------------------------
# DISPLAY SUMMARIES
# --------------------------------

if (
    st.session_state.document_hash
    == (
        hashlib.md5(
            document_text.encode("utf-8")
        ).hexdigest()
        if document_text.strip()
        else None
    )
    and st.session_state.overall_summary
):

    st.header(
        f"{content_name} Summary"
    )

    summary_tab, chunk_tab = st.tabs([
        "Overall Summary",
        "Chunk Summary"
    ])

    with summary_tab:

        st.subheader("Overall Summary")

        st.markdown(
            st.session_state.overall_summary
        )

    with chunk_tab:

        st.subheader("Chunk Summary")

        for index, summary in enumerate(
            st.session_state.chunk_summaries
        ):

            with st.expander(
                f"Chunk {index + 1} Summary"
            ):

                st.write(summary)


# --------------------------------
# QUESTION ANSWERING
# --------------------------------

if (
    st.session_state.collection is not None
    and st.session_state.document_hash
    == (
        hashlib.md5(
            document_text.encode("utf-8")
        ).hexdigest()
        if document_text.strip()
        else None
    )
):

    st.header(
        f"Ask Questions from Your {content_name}"
    )

    st.write(
        "Ask questions based on the uploaded content."
    )

    with st.form(
        "question_form",
        clear_on_submit=True
    ):

        question = st.text_input(
            "Enter your question"
        )

        submitted = st.form_submit_button(
            "Get Answer"
        )

    if submitted and question.strip():

        try:

            with st.spinner(
                "Finding relevant information..."
            ):

                relevant_chunks = retrieve_relevant_chunks(
                    st.session_state.collection,
                    question
                )

                if relevant_chunks:

                    answer = answer_question(
                        question,
                        relevant_chunks
                    )

                else:

                    answer = (
                        "No relevant information was found "
                        "in the uploaded content."
                    )

                st.session_state.qa_history.append({
                    "question": question,
                    "answer": answer
                })

        except Exception as e:

            st.error(
                f"Something went wrong: {e}"
            )

    # CHAT HISTORY

    st.subheader(
        f"{content_name} Chat"
    )

    for chat in st.session_state.qa_history:

        with st.chat_message("user"):

            st.write(
                chat["question"]
            )

        with st.chat_message("assistant"):

            st.write(
                chat["answer"]
            )

    if st.button("Clear Chat"):

        st.session_state.qa_history = []

        st.rerun()


# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "AI Document Assistant | "
    "Powered by Streamlit, Gemini and ChromaDB"
)
