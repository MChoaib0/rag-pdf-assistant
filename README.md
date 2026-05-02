# RAG-Powered PDF Assistant

This project is a small Retrieval-Augmented Generation (RAG) application that answers questions from a PDF document.

The system loads a PDF, splits it into chunks, creates vector embeddings using `sentence-transformers`, stores them in a FAISS vector database, retrieves the most relevant chunks for a user question, and sends the retrieved context to an Ollama language model to generate an answer.

## Features

- Load and split PDF documents
- Create embeddings using `sentence-transformers`
- Store and search vectors using FAISS
- Retrieve top-k relevant chunks
- Generate answers using Ollama
- Command-line interface
- Gradio web interface
- Saves FAISS index locally to avoid rebuilding embeddings every run

## Project Structure

```text
.
├── data/
│   └── Deep_Learning.pdf
├── loader.py
├── vector_store.py
├── retriever.py
├── generator.py
├── main.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore