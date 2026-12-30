# AI Document Assistant

An AI-powered application that allows users to upload PDF/TXT documents or enter their own text, generate summaries, and ask questions based on the provided content.

## Project Overview

The AI Document Assistant uses Natural Language Processing (NLP), Sentence Transformers, ChromaDB, and Google Gemini API to provide intelligent document summarization and question answering.

Users can interact with their documents through a conversational interface and receive answers based on relevant document content.

## Features

- Upload PDF and TXT documents.
- Enter text manually.
- Generate overall summaries.
- Generate document and text summaries.
- Generate chunk-wise summaries.
- Ask questions based on uploaded content.
- Retrieve relevant information using semantic search.
- Maintain conversation history.
- Support follow-up questions.

## Technologies Used

- **Python** – Backend programming language.
- **Streamlit** – User interface.
- **Google Gemini API** – Summary generation and question answering.
- **Sentence Transformers** – Text embedding generation.
- **all-MiniLM-L6-v2** – Pre-trained embedding model.
- **ChromaDB** – Vector database for storing and retrieving embeddings.
- **PyPDF** – PDF text extraction.

## System Architecture

1. User uploads a PDF/TXT document or enters text manually.
2. The application extracts and processes the text.
3. The text is divided into smaller chunks.
4. Sentence Transformers generates numerical embeddings for the chunks.
5. ChromaDB stores the embeddings.
6. When a user asks a question, the question is converted into an embedding.
7. ChromaDB retrieves the most relevant document chunks.
8. Google Gemini API uses the retrieved content to generate an answer.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Renuka9844/ai-summarizer.git
```

### 2. Navigate to the Project Folder

```bash
cd ai-summarizer
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API Key

Create a file named `secrets.toml` inside the `.streamlit` folder.

Add:

```toml
GEMINI_API_KEY = "your_api_key_here"
```

Replace `your_api_key_here` with your Gemini API key.

**Note:** Never upload your API key or `secrets.toml` file to GitHub.

### 5. Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## Project Structure

```text
ai-summarizer/
│
├── app.py
├── requirements.txt
├── .gitignore
│
└── .streamlit/
    └── secrets.toml
```

## Future Enhancements

- Improve response generation and retrieval accuracy.
- Optimize application performance.
- Add support for additional document formats.
- Improve conversation management.
- Enhance deployment and scalability.

## Author

**Renuka M**

GitHub: [Renuka9844](https://github.com/Renuka9844)

---

*AI Document Assistant – Making document understanding easier with Artificial Intelligence.*
