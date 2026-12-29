
import streamlit as st
from pypdf import PdfReader
from google import genai
from io import BytesIO

st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📄"
)

st.title("AI Document Assistant")
st.write("Upload a PDF or TXT document to get started.")


# Connect to Gemini
client = genai.Client(
    api_key=st.secrets["GEMINI_API_KEY"]
)


# Function to split text into chunks
def split_into_chunks(text, chunk_size=1000, overlap=150):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# Upload document
uploaded_file = st.file_uploader(
    "Upload your document",
    type=["pdf", "txt"]
)


if uploaded_file is not None:

    st.success("Document uploaded successfully!")

    # Extract text from PDF
    if uploaded_file.name.endswith(".pdf"):

        pdf_reader = PdfReader(BytesIO(uploaded_file.getvalue()))

        document_text = ""

        for page in pdf_reader.pages:
            document_text += page.extract_text() or ""

    # Extract text from TXT
    else:

        document_text = uploaded_file.getvalue().decode(
            "utf-8",
            errors="replace"
        )

    if document_text.strip():

        st.subheader("Extracted Document Text")

        st.text_area(
            "Document Content",
            document_text,
            height=250
        )

        st.info(
            f"Total characters extracted: {len(document_text)}"
        )

        # Split document into chunks
        chunks = split_into_chunks(document_text)

        st.subheader("Document Chunks")

        st.success(
            f"Document divided into {len(chunks)} chunks."
        )

        for i, chunk in enumerate(chunks):

            with st.expander(f"Chunk {i + 1}"):

                st.write(chunk)

        # Document summarization
        st.divider()

        st.subheader("Document Summary")

        if st.button("Generate Document Summary"):

            with st.spinner("Generating summary..."):

                try:

                    summary_placeholder = st.empty()

                    summary = ""

                    for response in client.models.generate_content_stream(
                        model="gemini-3.8-flash",
                        contents=(
                            "Summarize the following document in simple "
                            "and clear language. Include the main ideas, "
                            "important points and key information. "
                            "Use headings and bullet points where useful.\n\n"
                            + document_text
                        )
                    ):

                        if response.text:

                            summary += response.text

                            summary_placeholder.markdown(summary)

                    if not summary:
                        st.warning("No summary was generated.")

                except Exception as e:

                    st.error(f"Something went wrong: {e}")

    else:

        st.warning("No readable text found in this document.")
