import streamlit as st
import chromadb
import hashlib
import time
import uuid
import re

from io import BytesIO
from collections import Counter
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
    "Upload PDF or TXT documents, generate summaries, "
    "and ask questions based on their content."
)


# --------------------------------------------------
# GEMINI CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"

API_KEY = st.secrets["GEMINI_API_KEY"]

client = genai.Client(api_key=API_KEY)


# --------------------------------------------------
# REQUEST LIMITER
# --------------------------------------------------

@st.cache_resource
def get_request_limiter():

    import threading

    return {
        "lock": threading.Lock(),
        "last_request": 0
    }


def wait_before_request():

    limiter = get_request_limiter()

    with limiter["lock"]:

        elapsed = time.time() - limiter["last_request"]

        wait_time = 8 - elapsed

        if wait_time > 0:
            time.sleep(wait_time)

        limiter["last_request"] = time.time()


# --------------------------------------------------
# ERROR HANDLING
# --------------------------------------------------

def get_error_code(error):

    match = re.search(
        r"\b(429|500|502|503|504)\b",
        str(error)
    )

    if match:
        return int(match.group(1))

    return None


def generate_response(prompt):

    retry_delays = [10, 20, 40, 60]

    for attempt in range(len(retry_delays) + 1):

        try:

            wait_before_request()

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2
                )
            )

            if not response.text:
                raise Exception(
                    "Gemini returned an empty response."
                )

            return response.text.strip()

        except Exception as error:

            error_code = get_error_code(error)

            if error_code == 429:

                raise Exception(
                    "Gemini API quota or rate limit reached. "
                    "Check your Google AI Studio usage limits."
                )

            if error_code in [500, 502, 503, 504]:

                if attempt < len(retry_delays):

                    delay = retry_delays[attempt]

                    st.warning(
                        f"Gemini is temporarily unavailable. "
                        f"Retrying in {delay} seconds..."
                    )

                    time.sleep(delay)

                    continue

                raise Exception(
                    "Gemini is temporarily unavailable. "
                    "Please try again later."
                )

            raise error


# --------------------------------------------------
# LOCAL CHUNK SUMMARIZATION
# --------------------------------------------------

def local_chunk_summary(text, max_sentences=4):

    sentences = re.split(
        r'(?<=[.!?])\s+',
        text.strip()
    )

    sentences = [
        sentence.strip()
        for sentence in sentences
        if len(sentence.strip()) > 20
    ]

    if not sentences:
        return text[:500]

    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    words = re.findall(
        r'\b[a-zA-Z]{3,}\b',
        text.lower()
    )

    stop_words = {
        "the", "and", "for", "that", "this",
        "with", "from", "are", "was", "were",
        "have", "has", "had", "will", "would",
        "can", "could", "should", "their",
        "there", "they", "them", "these",
        "those", "into", "about", "which",
        "when", "where", "what", "while",
        "also", "such", "than", "then",
        "been", "being", "because", "through",
        "each", "other", "some", "more",
        "most", "many", "very", "only",
        "not", "but", "you", "your"
    }

    useful_words = [
        word for word in words
        if word not in stop_words
    ]

    frequencies = Counter(useful_words)

    scored_sentences = []

    for index, sentence in enumerate(sentences):

        sentence_words = re.findall(
            r'\b[a-zA-Z]{3,}\b',
            sentence.lower()
        )

        score = sum(
            frequencies[word]
            for word in sentence_words
        )

        scored_sentences.append(
            (score, index, sentence)
        )

    selected = sorted(
        scored_sentences,
        key=lambda item: item[0],
        reverse=True
    )[:max_sentences]

    selected = sorted(
        selected,
        key=lambda item: item[1]
    )

    return " ".join(
        item[2] for item in selected
    )


# --------------------------------------------------
# BATCH EMBEDDING GENERATION
# --------------------------------------------------

def generate_embedding(texts):

    retry_delays = [10, 20, 40]

    for attempt in range(len(retry_delays) + 1):

        try:

            wait_before_request()

            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT"
                )
            )

            if len(response.embeddings) != len(texts):
                raise Exception(
                    "Embedding count does not match input text count."
                )

            return [
                embedding.values
                for embedding in response.embeddings
            ]

        except Exception as error:

            error_code = get_error_code(error)

            if error_code == 429:

                raise Exception(
                    "Embedding API quota or rate limit reached."
                )

            if error_code in [500, 502, 503, 504]:

                if attempt < len(retry_delays):

                    delay = retry_delays[attempt]

                    st.warning(
                        f"Embedding service temporarily unavailable. "
                        f"Retrying in {delay} seconds..."
                    )

                    time.sleep(delay)
                    continue

            raise error


# --------------------------------------------------
# QUERY EMBEDDING
# --------------------------------------------------

def generate_query_embedding(text):

    retry_delays = [10, 20, 40]

    for attempt in range(len(retry_delays) + 1):

        try:

            wait_before_request()

            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=text,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY"
                )
            )

            return response.embeddings[0].values

        except Exception as error:

            error_code = get_error_code(error)

            if error_code == 429:

                raise Exception(
                    "Embedding API quota or rate limit reached."
                )

            if error_code in [500, 502, 503, 504]:

                if attempt < len(retry_delays):
                    time.sleep(retry_delays[attempt])
                    continue

            raise error


# --------------------------------------------------
# DOCUMENT EXTRACTION
# --------------------------------------------------

def extract_pdf_text(uploaded_file):

    reader = PdfReader(
        BytesIO(uploaded_file.getvalue())
    )

    pages = []

    for page in reader.pages:

        text = page.extract_text()

        if text:
            pages.append(text)

    return "\n".join(pages)


def extract_txt_text(uploaded_file):

    return uploaded_file.getvalue().decode(
        "utf-8",
        errors="ignore"
    )


def extract_document(uploaded_file):

    filename = uploaded_file.name.lower()

    if filename.endswith(".pdf"):
        return extract_pdf_text(uploaded_file)

    if filename.endswith(".txt"):
        return extract_txt_text(uploaded_file)

    return ""


# --------------------------------------------------
# TEXT CHUNKING
# --------------------------------------------------

def split_text(text, chunk_size=2000, overlap=150):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start = end - overlap

    return chunks


# --------------------------------------------------
# CHUNK SUMMARIES
# --------------------------------------------------

def generate_chunk_summaries(chunks):

    summaries = []

    for index, chunk in enumerate(
        chunks,
        start=1
    ):

        summary = local_chunk_summary(
            chunk,
            max_sentences=4
        )

        summaries.append({
            "chunk_number": index,
            "summary": summary
        })

    return summaries


# --------------------------------------------------
# DOCUMENT SUMMARY
# --------------------------------------------------

def generate_document_summary(
    filename,
    chunk_summaries
):

    summary_text = "\n\n".join(
        [
            f"Chunk {item['chunk_number']}:\n"
            f"{item['summary']}"
            for item in chunk_summaries
        ]
    )

    prompt = f"""
You are a document summarization assistant.

Create a detailed overall summary of this document.

Document name: {filename}

Use the following chunk summaries:

{summary_text}

Instructions:

1. Cover important information from all chunks.
2. Organize the summary using suitable headings.
3. Explain important concepts clearly.
4. Use simple English.
5. Avoid unnecessary repetition.
6. Do not add information that is not present.
"""

    return generate_response(prompt)


# --------------------------------------------------
# OVERALL SUMMARY
# --------------------------------------------------

def generate_overall_summary(document_summaries):

    content = ""

    for filename, summary in document_summaries.items():

        content += (
            f"\n\nDOCUMENT: {filename}\n"
            f"SUMMARY:\n{summary}\n"
        )

    prompt = f"""
You are an AI document assistant.

Create one overall summary covering all uploaded documents.

DOCUMENT INFORMATION:

{content}

Instructions:

1. Include important information from every document.
2. Explain the main topics.
3. Use clear headings.
4. Use simple English.
5. Avoid repetition.
6. Do not ignore any document.
"""

    return generate_response(prompt)


# --------------------------------------------------
# CHROMADB CONFIGURATION
# --------------------------------------------------

@st.cache_resource
def get_chroma_client():

    return chromadb.Client()


chroma_client = get_chroma_client()


# --------------------------------------------------
# BATCH DOCUMENT INDEXING
# --------------------------------------------------

def index_documents(all_chunks, collection_name):

    try:

        try:

            chroma_client.delete_collection(
                name=collection_name
            )

        except Exception:
            pass

        collection = chroma_client.create_collection(
            name=collection_name
        )

        batch_size = 10

        total = len(all_chunks)

        progress = st.progress(0)

        status = st.empty()

        for start in range(0, total, batch_size):

            batch = all_chunks[
                start:start + batch_size
            ]

            batch_number = (
                start // batch_size + 1
            )

            total_batches = (
                total + batch_size - 1
            ) // batch_size

            status.write(
                f"Creating embeddings: batch "
                f"{batch_number} of {total_batches}"
            )

            texts = [
                item["text"]
                for item in batch
            ]

            embeddings = generate_embedding(texts)

            collection.add(
                ids=[
                    str(uuid.uuid4())
                    for item in batch
                ],
                documents=texts,
                embeddings=embeddings,
                metadatas=[
                    {
                        "filename": item["filename"],
                        "chunk_number": item["chunk_number"]
                    }
                    for item in batch
                ]
            )

            progress.progress(
                min(
                    (start + len(batch)) / total,
                    1.0
                )
            )

        status.success(
            "All documents indexed successfully."
        )

        return collection

    except Exception:
        raise


# --------------------------------------------------
# PROCESS DOCUMENTS
# --------------------------------------------------

def process_documents(documents):

    document_summaries = {}

    chunk_summaries = {}

    all_chunks = []

    total_documents = len(documents)

    for doc_index, document in enumerate(
        documents,
        start=1
    ):

        filename = document["filename"]

        text = document["text"]

        st.write(
            f"Processing document {doc_index} "
            f"of {total_documents}: {filename}"
        )

        chunks = split_text(text)

        if not chunks:
            continue

        st.info(
            f"Generating chunk summaries for {filename}..."
        )

        summaries = generate_chunk_summaries(chunks)

        chunk_summaries[filename] = summaries

        for index, chunk in enumerate(
            chunks,
            start=1
        ):

            all_chunks.append({
                "filename": filename,
                "chunk_number": index,
                "text": chunk
            })

        st.success(
            f"Chunk summaries completed for {filename}."
        )

        st.info(
            f"Generating document summary for {filename}..."
        )

        document_summary = generate_document_summary(
            filename,
            summaries
        )

        document_summaries[filename] = document_summary

    if not document_summaries:

        raise Exception(
            "No readable text was found in uploaded documents."
        )

    st.info("Generating overall summary...")

    overall_summary = generate_overall_summary(
        document_summaries
    )

    return (
        overall_summary,
        document_summaries,
        chunk_summaries,
        all_chunks
    )


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "overall_summary": "",
    "document_summaries": {},
    "chunk_summaries": {},
    "all_chunks": [],
    "collection": None,
    "collection_name": "",
    "conversation_history": [],
    "document_hash": "",
    "show_history": False,
    "latest_answer": "",
    "latest_question": "",
    "selected_conversation": None
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# DOCUMENT UPLOAD
# --------------------------------------------------

st.header("Upload Documents")

uploaded_files = st.file_uploader(
    "Choose PDF or TXT documents",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

typed_text = st.text_area(
    "Or enter your own text",
    height=150,
    placeholder="Enter or paste your text here..."
)


# --------------------------------------------------
# GENERATE SUMMARY
# --------------------------------------------------

if st.button(
    "Generate Summary",
    type="primary"
):

    documents = []

    if uploaded_files:

        for uploaded_file in uploaded_files:

            try:

                extracted_text = extract_document(
                    uploaded_file
                )

                if extracted_text.strip():

                    documents.append({
                        "filename": uploaded_file.name,
                        "text": extracted_text
                    })

                else:

                    st.warning(
                        f"No readable text found in "
                        f"{uploaded_file.name}."
                    )

            except Exception as error:

                st.error(
                    f"Error reading {uploaded_file.name}: {error}"
                )

    if typed_text.strip():

        documents.append({
            "filename": "Entered Text",
            "text": typed_text
        })

    if not documents:

        st.error(
            "Please upload a document or enter some text."
        )

    else:

        combined_text = "\n".join(
            [
                document["filename"] + document["text"]
                for document in documents
            ]
        )

        current_hash = hashlib.sha256(
            combined_text.encode("utf-8")
        ).hexdigest()

        try:

            with st.spinner(
                "Generating summaries for all documents..."
            ):

                (
                    overall_summary,
                    document_summaries,
                    chunk_summaries,
                    all_chunks
                ) = process_documents(documents)

            collection_name = (
                "documents_" + uuid.uuid4().hex[:16]
            )

            st.info(
                "Creating document embeddings and indexing..."
            )

            with st.spinner(
                "Indexing uploaded documents..."
            ):

                collection = index_documents(
                    all_chunks,
                    collection_name
                )

            st.session_state.overall_summary = overall_summary

            st.session_state.document_summaries = (
                document_summaries
            )

            st.session_state.chunk_summaries = (
                chunk_summaries
            )

            st.session_state.all_chunks = all_chunks

            st.session_state.document_hash = current_hash

            st.session_state.collection = collection

            st.session_state.collection_name = collection_name

            st.session_state.conversation_history = []

            st.session_state.show_history = False

            st.session_state.latest_answer = ""

            st.session_state.latest_question = ""

            st.session_state.selected_conversation = None

            st.success(
                "All documents processed successfully."
            )

        except Exception as error:

            st.error(
                f"Something went wrong: {error}"
            )


# --------------------------------------------------
# DISPLAY SUMMARIES
# --------------------------------------------------

if st.session_state.overall_summary:

    st.header("Document Summaries")

    tab1, tab2, tab3 = st.tabs([
        "Overall Summary",
        "Document Summary",
        "Chunk Summary"
    ])

    with tab1:

        st.subheader("Overall Summary")

        st.markdown(
            st.session_state.overall_summary
        )

    with tab2:

        st.subheader("Individual Document Summaries")

        for filename, summary in (
            st.session_state.document_summaries.items()
        ):

            with st.expander(filename):

                st.markdown(summary)

    with tab3:

        st.subheader("Chunk Summaries")

        for filename, summaries in (
            st.session_state.chunk_summaries.items()
        ):

            st.markdown(f"### {filename}")

            for item in summaries:

                with st.expander(
                    f"Chunk {item['chunk_number']}"
                ):

                    st.write(item["summary"])


# --------------------------------------------------
# QUESTION ANSWERING
# --------------------------------------------------

st.divider()

st.header("Ask Questions About Your Documents")

question = st.text_input(
    "Enter your question",
    placeholder="Ask something about your uploaded documents...",
    key="question_input"
)

if st.button("Ask Question"):

    if not question.strip():

        st.warning("Please enter a question.")

    elif st.session_state.collection is None:

        st.warning(
            "Please process your documents first."
        )

    else:

        try:

            with st.spinner(
                "Searching uploaded documents..."
            ):

                query_embedding = generate_query_embedding(
                    question
                )

                results = st.session_state.collection.query(
                    query_embeddings=[query_embedding],
                    n_results=min(
                        5,
                        st.session_state.collection.count()
                    ),
                    include=[
                        "documents",
                        "metadatas"
                    ]
                )

                retrieved_documents = results["documents"][0]

                retrieved_metadatas = results["metadatas"][0]

                context_parts = []

                sources = []

                for document, metadata in zip(
                    retrieved_documents,
                    retrieved_metadatas
                ):

                    context_parts.append(
                        f"""
Document: {metadata['filename']}
Chunk: {metadata['chunk_number']}

Content:
{document}
"""
                    )

                    source = (
                        f"{metadata['filename']} "
                        f"(Chunk {metadata['chunk_number']})"
                    )

                    if source not in sources:
                        sources.append(source)

                context = "\n\n".join(context_parts)

            prompt = f"""
You are an AI document assistant.

Answer the question using the supplied document content.

If the answer is not available in the documents,
say that the information was not found.

Use simple English.

DOCUMENT CONTENT:

{context}

QUESTION:

{question}

Mention the relevant document names in your answer.
"""

            with st.spinner("Generating answer..."):

                answer = generate_response(prompt)

            st.session_state.latest_question = question

            st.session_state.latest_answer = answer

            st.session_state.selected_conversation = None

            st.session_state.conversation_history.append({
                "question": question,
                "answer": answer,
                "sources": sources
            })

        except Exception as error:

            st.error(
                f"Unable to answer the question: {error}"
            )


# --------------------------------------------------
# DISPLAY LATEST ANSWER
# --------------------------------------------------

if st.session_state.latest_answer:

    st.subheader("Answer")

    st.markdown(
        f"**Question:** {st.session_state.latest_question}"
    )

    st.write(
        st.session_state.latest_answer
    )


# --------------------------------------------------
# CONVERSATION HISTORY
# --------------------------------------------------

st.divider()

if st.button(
    "Hide History"
    if st.session_state.show_history
    else "Show History"
):

    st.session_state.show_history = (
        not st.session_state.show_history
    )


if st.session_state.show_history:

    if st.session_state.conversation_history:

        for index, conversation in enumerate(
            st.session_state.conversation_history
        ):

            if st.button(
                conversation["question"],
                key=f"conversation_{index}",
                use_container_width=True
            ):

                st.session_state.selected_conversation = index

                st.session_state.latest_question = (
                    conversation["question"]
                )

                st.session_state.latest_answer = (
                    conversation["answer"]
                )

                st.rerun()

        selected = st.session_state.selected_conversation

        if selected is not None:

            if selected < len(
                st.session_state.conversation_history
            ):

                conversation = (
                    st.session_state.conversation_history[selected]
                )

                st.markdown("**Answer:**")

                st.write(
                    conversation["answer"]
                )

                if conversation.get("sources"):

                    st.markdown("**Source Documents:**")

                    for source in conversation["sources"]:

                        st.write(f"- {source}")

        st.divider()

        if st.button("Clear History"):

            st.session_state.conversation_history = []

            st.session_state.latest_question = ""

            st.session_state.latest_answer = ""

            st.session_state.selected_conversation = None

            st.rerun()

    else:

        st.info("No history available yet.")