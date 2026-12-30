
import streamlit as st
import chromadb
import hashlib
import time
import re

from collections import Counter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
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
    "Upload documents or enter text, generate summaries, "
    "and ask questions about your content."
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

GEMINI_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CHUNK_SIZE = 2000
CHUNK_OVERLAP = 150
TOP_K = 5


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "collection": None,
    "collection_name": None,
    "processed_input_type": None,
    "overall_summary": "",
    "document_summaries": [],
    "chunk_summaries": [],
    "conversation_history": [],
    "last_gemini_request": 0
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# LOAD SENTENCE TRANSFORMER
# --------------------------------------------------

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer(EMBEDDING_MODEL)


# --------------------------------------------------
# LOAD GEMINI CLIENT
# --------------------------------------------------

@st.cache_resource
def load_gemini_client():

    api_key = st.secrets["GEMINI_API_KEY"]

    return genai.Client(api_key=api_key)


# --------------------------------------------------
# LOAD CHROMADB
# --------------------------------------------------

@st.cache_resource
def load_chroma_client():

    return chromadb.Client()


# --------------------------------------------------
# CREATE EMBEDDINGS
# --------------------------------------------------

def generate_embeddings(texts):

    model = load_embedding_model()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings.tolist()


def generate_query_embedding(question):

    model = load_embedding_model()

    embedding = model.encode(
        question,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embedding.tolist()


# --------------------------------------------------
# GEMINI RESPONSE FUNCTION WITH RETRIES
# --------------------------------------------------

def generate_gemini_response(prompt):

    client = load_gemini_client()

    max_attempts = 3

    retry_delays = [5, 15]

    for attempt in range(max_attempts):

        try:

            elapsed = (
                time.time()
                - st.session_state.last_gemini_request
            )

            if elapsed < 5:
                time.sleep(5 - elapsed)

            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2
                )
            )

            st.session_state.last_gemini_request = time.time()

            if response.text:
                return response.text.strip()

            return (
                "Gemini returned an empty response. "
                "Please try again."
            )

        except Exception as e:

            error_message = str(e)

            print(
                f"Gemini attempt {attempt + 1} failed: "
                f"{error_message}"
            )

            # --------------------------------------
            # RATE LIMIT ERROR
            # --------------------------------------

            if (
                "429" in error_message
                or "RESOURCE_EXHAUSTED" in error_message
            ):

                return (
                    "Gemini API rate limit reached. "
                    "Please wait for your quota to become available."
                )

            # --------------------------------------
            # TEMPORARY SERVER ERRORS
            # --------------------------------------

            temporary_error = any(
                code in error_message
                for code in ["500", "502", "503", "504"]
            ) or any(
                word in error_message.upper()
                for word in [
                    "UNAVAILABLE",
                    "INTERNAL",
                    "DEADLINE_EXCEEDED"
                ]
            )

            if temporary_error:

                if attempt < max_attempts - 1:

                    wait_time = retry_delays[attempt]

                    st.warning(
                        f"Gemini is temporarily unavailable. "
                        f"Retrying in {wait_time} seconds..."
                    )

                    time.sleep(wait_time)

                    continue

                return (
                    "Gemini is still temporarily unavailable "
                    "after 3 attempts. Please try again later."
                )

            return f"Something went wrong: {error_message}"

    return "Gemini could not generate a response."


# --------------------------------------------------
# EXTRACT DOCUMENT TEXT
# --------------------------------------------------

def extract_document(uploaded_file):

    filename = uploaded_file.name.lower()

    if filename.endswith(".pdf"):

        reader = PdfReader(uploaded_file)

        extracted_text = ""

        for page in reader.pages:

            page_text = page.extract_text()

            if page_text:
                extracted_text += page_text + "\n"

        return extracted_text

    elif filename.endswith(".txt"):

        return uploaded_file.read().decode(
            "utf-8",
            errors="ignore"
        )

    return ""


# --------------------------------------------------
# SPLIT TEXT INTO CHUNKS
# --------------------------------------------------

def split_into_chunks(text):

    text = re.sub(r"\s+", " ", text).strip()

    chunks = []

    start = 0

    while start < len(text):

        end = start + CHUNK_SIZE

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - CHUNK_OVERLAP

    return chunks


# --------------------------------------------------
# LOCAL CHUNK SUMMARY
# --------------------------------------------------

def local_chunk_summary(text, max_sentences=4):

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text
    )

    sentences = [
        sentence.strip()
        for sentence in sentences
        if len(sentence.strip()) > 20
    ]

    if not sentences:
        return text[:500]

    words = re.findall(
        r"\b[a-zA-Z]{3,}\b",
        text.lower()
    )

    stop_words = {
        "the", "and", "for", "that", "this",
        "with", "from", "are", "was", "were",
        "have", "has", "had", "will", "would",
        "could", "should", "about", "into",
        "their", "there", "they", "them",
        "which", "when", "where", "what",
        "while", "also", "than", "then",
        "been", "being", "because", "these",
        "those", "such", "some", "more",
        "most", "other", "only", "each"
    }

    words = [
        word for word in words
        if word not in stop_words
    ]

    word_frequency = Counter(words)

    sentence_scores = []

    for index, sentence in enumerate(sentences):

        sentence_words = re.findall(
            r"\b[a-zA-Z]{3,}\b",
            sentence.lower()
        )

        score = sum(
            word_frequency.get(word, 0)
            for word in sentence_words
        )

        sentence_scores.append(
            (index, score, sentence)
        )

    selected = sorted(
        sentence_scores,
        key=lambda item: item[1],
        reverse=True
    )[:max_sentences]

    selected = sorted(
        selected,
        key=lambda item: item[0]
    )

    return " ".join(
        item[2] for item in selected
    )


# --------------------------------------------------
# GENERATE CHUNK SUMMARIES
# --------------------------------------------------

def generate_chunk_summaries(chunks, filename):

    summaries = []

    for index, chunk in enumerate(chunks):

        summary = local_chunk_summary(chunk)

        summaries.append({
            "filename": filename,
            "chunk_number": index + 1,
            "summary": summary
        })

    return summaries


# --------------------------------------------------
# GENERATE INDIVIDUAL SUMMARY
# --------------------------------------------------

def generate_document_summary(filename, chunk_summaries):

    combined_summary = "\n".join(
        item["summary"]
        for item in chunk_summaries
    )

    prompt = f"""
You are an expert summarizer.

Summarize the following content in simple and clear English.

Content name: {filename}

Content:

{combined_summary}

Instructions:

1. Explain the main topic.
2. Include important points.
3. Include important facts and concepts.
4. Avoid unnecessary repetition.
5. Use headings and bullet points where useful.
6. Do not add information that is not present in the content.
"""

    return generate_gemini_response(prompt)


# --------------------------------------------------
# GENERATE OVERALL SUMMARY
# --------------------------------------------------

def generate_overall_summary(document_summaries):

    combined_summaries = "\n\n".join(
        f"Content: {item['filename']}\n"
        f"Summary: {item['summary']}"
        for item in document_summaries
    )

    prompt = f"""
You are an expert summarizer.

Create one overall summary using the content below.

Content:

{combined_summaries}

Instructions:

1. Explain the overall topic.
2. Include the most important points.
3. Combine related ideas.
4. Avoid repeating the same information.
5. Use simple and clear English.
6. Use headings and bullet points.
7. Do not add information that is not present in the content.
"""

    return generate_gemini_response(prompt)


# --------------------------------------------------
# PROCESS SELECTED INPUT
# --------------------------------------------------

def process_documents(documents):

    all_chunks = []
    all_document_summaries = []
    all_chunk_summaries = []

    total_documents = len(documents)

    progress_bar = st.progress(0)
    status_text = st.empty()

    for document_index, document in enumerate(documents):

        filename = document["filename"]
        text_content = document["text"]

        status_text.write(
            f"Processing {document_index + 1} "
            f"of {total_documents}: {filename}"
        )

        chunks = split_into_chunks(text_content)

        if not chunks:
            continue

        chunk_summaries = generate_chunk_summaries(
            chunks,
            filename
        )

        all_chunk_summaries.extend(chunk_summaries)

        document_summary = generate_document_summary(
            filename,
            chunk_summaries
        )

        if (
            document_summary.startswith("Gemini API rate limit")
            or document_summary.startswith("Gemini is still temporarily")
            or document_summary.startswith("Something went wrong:")
        ):

            status_text.empty()
            progress_bar.empty()

            st.error(document_summary)

            return None

        all_document_summaries.append({
            "filename": filename,
            "summary": document_summary
        })

        for chunk_index, chunk in enumerate(chunks):

            all_chunks.append({
                "filename": filename,
                "chunk_number": chunk_index + 1,
                "text": chunk
            })

        progress_bar.progress(
            (document_index + 1) / total_documents
        )

    if not all_chunks:

        status_text.empty()
        progress_bar.empty()

        st.error(
            "No readable text was found in the selected input."
        )

        return None

    status_text.write("Generating overall summary...")

    overall_summary = generate_overall_summary(
        all_document_summaries
    )

    if (
        overall_summary.startswith("Gemini API rate limit")
        or overall_summary.startswith("Gemini is still temporarily")
        or overall_summary.startswith("Something went wrong:")
    ):

        status_text.empty()
        progress_bar.empty()

        st.error(overall_summary)

        return None

    status_text.write("Creating embeddings...")

    chunk_texts = [
        item["text"]
        for item in all_chunks
    ]

    embeddings = generate_embeddings(chunk_texts)

    status_text.write("Creating searchable index...")

    chroma_client = load_chroma_client()

    new_collection_name = "documents_" + hashlib.md5(
        (
            str(time.time())
            + str(len(all_chunks))
            + chunk_texts[0][:100]
        ).encode("utf-8")
    ).hexdigest()

    new_collection = chroma_client.create_collection(
        name=new_collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    try:

        batch_size = 32

        for start in range(0, len(all_chunks), batch_size):

            end = start + batch_size

            batch_chunks = all_chunks[start:end]
            batch_embeddings = embeddings[start:end]

            new_collection.add(
                ids=[
                    f"chunk_{i}"
                    for i in range(
                        start,
                        min(end, len(all_chunks))
                    )
                ],
                documents=[
                    item["text"]
                    for item in batch_chunks
                ],
                embeddings=batch_embeddings,
                metadatas=[
                    {
                        "filename": item["filename"],
                        "chunk_number": item["chunk_number"]
                    }
                    for item in batch_chunks
                ]
            )

    except Exception as e:

        chroma_client.delete_collection(
            name=new_collection_name
        )

        status_text.empty()
        progress_bar.empty()

        st.error(f"Indexing failed: {e}")

        return None

    # Replace old collection after successful indexing.

    old_collection_name = st.session_state.collection_name

    st.session_state.collection = new_collection
    st.session_state.collection_name = new_collection_name

    if old_collection_name:

        try:

            chroma_client.delete_collection(
                name=old_collection_name
            )

        except Exception:

            pass

    # Save new summaries.

    st.session_state.overall_summary = overall_summary

    st.session_state.document_summaries = (
        all_document_summaries
    )

    st.session_state.chunk_summaries = (
        all_chunk_summaries
    )

    # Clear previous conversation.

    st.session_state.conversation_history = []

    status_text.write("Processing completed successfully!")

    progress_bar.progress(1.0)

    time.sleep(1)

    status_text.empty()
    progress_bar.empty()

    return True


# --------------------------------------------------
# RETRIEVE RELEVANT CHUNKS
# --------------------------------------------------

def retrieve_relevant_chunks(question):

    collection = st.session_state.collection

    query_embedding = generate_query_embedding(question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(
            TOP_K,
            collection.count()
        )
    )

    retrieved_chunks = []

    if results["documents"]:

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]

        for document, metadata in zip(
            documents,
            metadatas
        ):

            retrieved_chunks.append({
                "text": document,
                "filename": metadata["filename"],
                "chunk_number": metadata["chunk_number"]
            })

    return retrieved_chunks


# --------------------------------------------------
# ANSWER USER QUESTION
# --------------------------------------------------

def answer_question(question):

    relevant_chunks = retrieve_relevant_chunks(question)

    if not relevant_chunks:

        return (
            "I could not find relevant information "
            "in the selected content."
        ), []

    context = ""

    for index, chunk in enumerate(relevant_chunks):

        context += f"""
Source {index + 1}

Document: {chunk['filename']}

Chunk: {chunk['chunk_number']}

Content:

{chunk['text']}

"""

    previous_conversation = ""

    recent_messages = (
        st.session_state.conversation_history[-6:]
    )

    for message in recent_messages:

        previous_conversation += (
            f"{message['role'].capitalize()}: "
            f"{message['content']}\n"
        )

    prompt = f"""
You are an AI assistant that answers questions using
the provided document or text.

Use the information below to answer the user's question.

CONTENT:

{context}

PREVIOUS CONVERSATION:

{previous_conversation}

CURRENT QUESTION:

{question}

INSTRUCTIONS:

1. Answer the current question first.
2. Use simple and understandable English.
3. Give a detailed answer when necessary.
4. Use the provided content as the main source.
5. Do not invent facts.
6. If the answer is not available in the content,
   clearly say so.
7. Consider previous conversation only when it helps
   understand the current question.
"""

    answer = generate_gemini_response(prompt)

    return answer, relevant_chunks


# --------------------------------------------------
# INPUT TYPE SELECTION
# --------------------------------------------------

st.header("Choose Your Input")

input_type = st.radio(
    "Select what you want to process:",
    ["Document", "Text"],
    horizontal=True,
    key="input_type"
)


# --------------------------------------------------
# DOCUMENT INPUT
# --------------------------------------------------

uploaded_files = []
typed_text = ""

if input_type == "Document":

    st.subheader("Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

elif input_type == "Text":

    st.subheader("Enter Your Text")

    typed_text = st.text_area(
        "Enter or paste your text here",
        height=250,
        placeholder="Paste your text here..."
    )


# --------------------------------------------------
# GENERATE SUMMARY BUTTON
# --------------------------------------------------

if st.button(
    "Generate Summary",
    type="primary",
    use_container_width=True
):

    documents = []

    if input_type == "Document":

        if not uploaded_files:

            st.error(
                "Please upload at least one PDF or TXT file."
            )

        else:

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
                            f"{uploaded_file.name}"
                        )

                except Exception as e:

                    st.error(
                        f"Could not read {uploaded_file.name}: {e}"
                    )

    elif input_type == "Text":

        if typed_text.strip():

            documents.append({
                "filename": "Entered Text",
                "text": typed_text.strip()
            })

        else:

            st.error("Please enter some text first.")

    if documents:

        with st.spinner("Processing your selected input..."):

            result = process_documents(documents)

        if result:

            st.session_state.processed_input_type = input_type

            st.success("Summary generated successfully!")

            st.rerun()


# --------------------------------------------------
# CHECK CURRENT PROCESSED INPUT
# --------------------------------------------------

has_current_content = (
    st.session_state.collection is not None
    and st.session_state.processed_input_type == input_type
)


# --------------------------------------------------
# DISPLAY SUMMARIES
# --------------------------------------------------

if has_current_content:

    st.divider()

    st.header("Generated Summaries")

    tab1, tab2, tab3 = st.tabs([
        "Overall Summary",
        "Document Summary" if input_type == "Document"
        else "Text Summary",
        "Chunk Summary"
    ])

    # ----------------------------------------------
    # OVERALL SUMMARY
    # ----------------------------------------------

    with tab1:

        st.subheader("Overall Summary")

        st.markdown(
            st.session_state.overall_summary
        )

    # ----------------------------------------------
    # DOCUMENT / TEXT SUMMARY
    # ----------------------------------------------

    with tab2:

        if input_type == "Document":

            st.subheader("Document Summary")

        else:

            st.subheader("Text Summary")

        for index, item in enumerate(
            st.session_state.document_summaries
        ):

            with st.expander(
                item["filename"],
                expanded=True
            ):

                st.markdown(item["summary"])

    # ----------------------------------------------
    # CHUNK SUMMARY
    # ----------------------------------------------

    with tab3:

        st.subheader("Chunk Summaries")

        for item in st.session_state.chunk_summaries:

            with st.expander(
                f"{item['filename']} - "
                f"Chunk {item['chunk_number']}"
            ):

                st.write(item["summary"])

    # --------------------------------------------------
    # ASK QUESTIONS
    # --------------------------------------------------

    st.divider()

    if input_type == "Document":

        st.header("Ask Questions About Your Documents")

    else:

        st.header("Ask Questions About Your Text")

    st.write(
        "Ask questions based on the content you have processed."
    )

    with st.form(
        key="question_form",
        clear_on_submit=True
    ):

        question = st.text_input(
            "Enter your question",
            placeholder="Ask something about your content..."
        )

        ask_button = st.form_submit_button(
            "Ask Question",
            type="primary"
        )

    if ask_button:

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            with st.spinner("Finding the answer..."):

                answer, sources = answer_question(
                    question.strip()
                )

            st.session_state.conversation_history.append({
                "role": "user",
                "content": question.strip()
            })

            st.session_state.conversation_history.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

            st.rerun()

    # --------------------------------------------------
    # CONVERSATION HISTORY
    # --------------------------------------------------

    st.divider()

    st.header("Conversation History")

    if st.session_state.conversation_history:

        for message in st.session_state.conversation_history:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

                if (
                    message["role"] == "assistant"
                    and message.get("sources")
                ):

                    with st.expander("View Sources"):

                        for source in message["sources"]:

                            st.write(
                                f"**Document:** "
                                f"{source['filename']}"
                            )

                            st.write(
                                f"**Chunk:** "
                                f"{source['chunk_number']}"
                            )

                            st.write(source["text"])

                            st.divider()

        if st.button(
            "Clear Conversation",
            use_container_width=True
        ):

            st.session_state.conversation_history = []

            st.rerun()

    else:

        st.info(
            "Your conversation history will appear here "
            "after you ask a question."
        )


# --------------------------------------------------
# MESSAGE WHEN SWITCHING INPUT TYPE
# --------------------------------------------------

elif st.session_state.collection is not None:

    st.info(
        f"You have selected **{input_type}**, but this input "
        "type has not been processed yet. "
        "Generate a summary to continue."
    )
