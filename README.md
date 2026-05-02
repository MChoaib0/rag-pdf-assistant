# RAG-Powered PDF Assistant

A small Retrieval-Augmented Generation (RAG) app that answers questions from a PDF document.

The app loads a PDF, splits it into chunks, creates embeddings with `sentence-transformers`, stores them in FAISS, retrieves relevant chunks, and uses Ollama to generate an answer.

## Features

- PDF loading and splitting
- Embeddings with `sentence-transformers`
- FAISS vector search
- Ollama answer generation
- CLI app
- Gradio web app
- Saved FAISS index for faster reruns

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
└── README.md
```

## Setup

Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Install Ollama and pull the model:

```bash
ollama pull llama3.2:1b
```

## Run the CLI App

```bash
python main.py
```

Type your question in the terminal. Type `exit` or `quit` to stop.

## Run the Gradio App

```bash
python app.py
```

Open the local Gradio link shown in the terminal.

## Notes

- Put your PDF at:

```text
data/*.pdf
```

- The first run creates a FAISS index.
- Later runs load the saved `faiss_index/`.
- If you change the PDF, delete `faiss_index/` and run again.

## Example Questions

- What is a neural network?
- What is supervised learning?
- What is the chain rule used for?

## Tech Stack

Python, LangChain, Sentence Transformers, FAISS, Ollama, Gradio.