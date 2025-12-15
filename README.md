# Rag-based document chatbot

A Conversational AI application that allows users to chat with their PDF documents. Built using **Streamlit**, **LangChain**, and **ChromaDB**.

## Features

- **Document Loading**: Upload PDF, TXT, or DOCX files.
- **RAG Pipeline**: Retrieves relevant context from the document using Vector Search.
- **Intelligent Answers**: Uses LLMs (Llama-3) to answer questions based _only_ on the document.
- **Chat History**: Remembers previous questions for a conversational flow.
- **Source Citations**: Shows exactly which part of the document was used to answer.

## Tech Stack

- **Frontend**: Streamlit
- **Framework**: LangChain (v0.3)
- **Vector Database**: ChromaDB
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **LLM**: Groq API (Llama-3)

## Architecture

The application follows a standard **Retrieval-Augmented Generation (RAG)** pipeline.

### The Pipeline Step-by-Step

- **1. Document Loading**

  - The app uses `PyPDFLoader`, `Docx2txtLoader`, and `TextLoader` to ingest documents.
  - Files are temporarily saved to disk to ensure compatibility with standard LangChain loaders.

- **2. Text Splitting (Chunking)**

  - Large documents are split into smaller chunks (1000 characters with 200 overlap).
  - This ensures the LLM receives context without exceeding its token limit.

- **3. Vector Embeddings**

  - Text chunks are converted into dense vector representations using the `sentence-transformers/all-MiniLM-L6-v2` model.
  - These vectors capture the semantic meaning of the text.

- **4. Vector Store**

  - **ChromaDB** is used as the vector database to store and index these embeddings.
  - It enables fast similarity search to find the most relevant document sections for a user's query.

- **5. Retrieval-Augmented Generation (RAG)**
  - **Retrieval**: When a user asks a question, the system searches ChromaDB for the top 5 most similar text chunks.
  - **Augmentation**: The retrieved chunks are combined with the user's question and a custom prompt ("Answer ONLY based on context").
  - **Generation**: The LLM ( Llama-3) generates a final, fact-based answer.

## Installation

1.  **Clone the repository**

    ```bash
    git clone [https://github.com/Chaitracodex/rag-document-chatbot.git](https://github.com/Chaitracodex/rag-document-chatbot.git)
    cd rag-document-chatbot
    ```

2.  **Create a Virtual Environment (Optional but Recommended)**

    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows use: venv\Scripts\activate
    ```

3.  **Install Dependencies**

    ```bash
    pip install -r requirements.txt
    ```

4.  **Set up Environment Variables**
    Create a `.env` file in the root directory:
    ```env
    GROQ_API_KEY=your_groq_api_key_here
    ```

## Usage

Run the Streamlit app:

```bash
streamlit run app.py
```
