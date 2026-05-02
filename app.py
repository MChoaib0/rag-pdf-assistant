
import gradio as gr

from loader import load_and_split
from vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store,
    vector_store_exists,
)
from retriever import create_retriever, retrieve_documents
from generator import generate_answer


PDF_PATH = "data/Deep_Learning.pdf"


def setup_rag_pipeline():
    """
    Load existing FAISS index or create one if it does not exist.
    """

    if vector_store_exists():
        vectorstore = load_vector_store()
    else:
        docs = load_and_split(PDF_PATH)
        vectorstore = create_vector_store(docs)
        save_vector_store(vectorstore)

    retriever = create_retriever(vectorstore, k=5)

    return retriever


retriever = setup_rag_pipeline()


def answer_question(question):
    """
    Gradio function that receives a user question and returns an answer.
    """

    question = question.strip()

    if not question:
        return "Please enter a question."

    if len(question.split()) < 3:
        question = f"Explain this concept from the document: {question}"

    retrieved_docs = retrieve_documents(retriever, question)

    answer = generate_answer(question, retrieved_docs)

    sources = []
    for i, doc in enumerate(retrieved_docs, start=1):
        page = doc.metadata.get("page_label", doc.metadata.get("page", "unknown"))
        source = doc.metadata.get("source", "unknown")
        sources.append(f"Source {i}: {source}, page {page}")

    source_text = "\n".join(sources)

    return f"{answer}\n\n---\nSources:\n{source_text}"


demo = gr.Interface(
    fn=answer_question,
    inputs=gr.Textbox(
        lines=3,
        placeholder="Ask a question about the PDF..."
    ),
    outputs=gr.Textbox(
        lines=12,
        label="Answer"
    ),
    title="RAG-Powered PDF Assistant",
    description="Ask questions about the Deep Learning PDF. The assistant retrieves relevant chunks and answers using Ollama."
)


if __name__ == "__main__":
    demo.launch()